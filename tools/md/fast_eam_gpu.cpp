// CUDA driver API only. The .cu file also defines the host/device parameter ABI.
#include <cuda.h>
#include <nvrtc.h>
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "fast_eam_gpu.cu"

namespace {
thread_local std::string message;

void check(CUresult status) {
    if (status == CUDA_SUCCESS) return;
    const char *why = nullptr;
    cuGetErrorString(status, &why);
    throw std::runtime_error("CUDA " + std::to_string(status) + ": " + (why ? why : "unknown error"));
}
void check(nvrtcResult status) {
    if (status != NVRTC_SUCCESS) throw std::runtime_error(nvrtcGetErrorString(status));
}
template<class F> int invoke(F f) {
    try { return f(); }
    catch (const std::exception &e) { message = e.what(); return -1; }
}
struct Context {
    explicit Context(CUcontext ctx) { check(cuCtxPushCurrent(ctx)); }
    ~Context() { CUcontext old; cuCtxPopCurrent(&old); }
};
struct Compiler {
    nvrtcProgram program = nullptr;
    ~Compiler() { if (program) nvrtcDestroyProgram(&program); }

    void load(CUmodule &module, CUdevice device, const char *source, int lanes, int species) {
        int major, minor;
        check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
        check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
        std::string arch = "--gpu-architecture=sm_" + std::to_string(major) + std::to_string(minor);
        std::string width = "-DLANES=" + std::to_string(lanes);
        std::string count = "-DN_SPECIES=" + std::to_string(species);
        const char *options[] = {arch.c_str(), "--std=c++17", width.c_str(), count.c_str()};
        check(nvrtcCreateProgram(&program, source, "fast_eam_gpu.cu", 0, nullptr, nullptr));
        size_t size;
        if (nvrtcCompileProgram(program, 4, options) != NVRTC_SUCCESS) {
            check(nvrtcGetProgramLogSize(program, &size));
            std::vector<char> log(size);
            check(nvrtcGetProgramLog(program, log.data()));
            throw std::runtime_error("NVRTC compilation failed: " + std::string(log.data()));
        }
        check(nvrtcGetCUBINSize(program, &size));
        std::vector<char> image(size);
        check(nvrtcGetCUBIN(program, image.data()));
        check(cuModuleLoadData(&module, image.data()));
    }
};

template<class T> CUdeviceptr ptr(T *p) { return reinterpret_cast<CUdeviceptr>(p); }
template<class T> void upload(T *dst, const T *src, size_t count) {
    check(cuMemcpyHtoD(ptr(dst), src, count*sizeof(T)));
}
template<class T> void download(T *dst, const T *src, size_t count) {
    check(cuMemcpyDtoH(dst, ptr(src), count*sizeof(T)));
}
int blocks(int n, int threads) { return (n-1)/threads+1; }

struct Engine {
    System s{};
    CUdevice device{};
    CUcontext context = nullptr;
    CUmodule module = nullptr;
    CUstream stream = nullptr;
    CUgraphExec graph = nullptr;
    Schedule *parameters = nullptr;
    std::vector<CUdeviceptr> allocations;
    std::vector<Thermo> totals;
    std::vector<double> masses;
    int lanes;
    long long steps = 0;
    bool ready = false;

    ~Engine() {
        if (!context) return;
        if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
            if (stream) cuStreamSynchronize(stream);
            if (graph) cuGraphExecDestroy(graph);
            if (parameters) cuMemFreeHost(parameters);
            for (auto p : allocations) cuMemFree(p);
            if (module) cuModuleUnload(module);
            if (stream) cuStreamDestroy(stream);
            CUcontext old;
            cuCtxPopCurrent(&old);
        }
        cuDevicePrimaryCtxRelease(device);
    }

    template<class T> void allocate(T *&field, size_t count) {
        CUdeviceptr p;
        check(cuMemAlloc(&p, count*sizeof(T)));
        allocations.push_back(p);
        field = reinterpret_cast<T *>(p);
    }
    void packed(float4 *&field, size_t count, const float *values = nullptr) {
        float *buf;
        allocate(buf, 4*count);
        if (values) upload(buf, values, 4*count);
        field = reinterpret_cast<float4 *>(buf);
    }
    void launch(const char *name, int x, int y, int threads, int init = 0) {
        CUfunction f;
        check(cuModuleGetFunction(&f, module, name));
        void *args[] = {&s, &init};
        check(cuLaunchKernel(f, x, y, 1, threads, 1, 1, 0, stream, args, nullptr));
    }
    void sequence(int init) {
        int b = s.batches, n = s.n;
        launch("prepare", blocks(b,32), 1, 32, init);
        launch("drift", blocks(n,128), b, 128, init);
        launch("clear_bins", blocks(s.capacity,128), b, 128);
        launch("fill_bins", blocks(n,128), b, 128);
        launch("order_bins", std::min(s.capacity, std::max(8, 1024/b)), b, BIN_CAPACITY);
        launch("build_list", blocks(n,4), b, 128);
        launch("density", blocks(n,128/lanes), b, 128);
        launch("forces", blocks(n,128/lanes), b, 128);
        launch("finish", b, 1, 256, init);
    }
    void setup(int ordinal, const char *source, const float *rho, const float *embed, const float *pair) {
        check(cuInit(0));
        check(cuDeviceGet(&device, ordinal));
        check(cuDevicePrimaryCtxRetain(&context, device));
        Context guard(context);
        size_t species = masses.size();
        Compiler{}.load(module, device, source, lanes, species);
        check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        size_t b = s.batches, size = b*s.n, cells = b*s.capacity;
        totals.resize(b);
        allocate(s.q, 3*size);
        allocate(s.v, 3*size);
        allocate(s.box, 3*b);
        allocate(s.reference, 3*size);
        allocate(s.force, 3*size);
        allocate(s.ext_force, 3*size);
        check(cuMemsetD8(ptr(s.ext_force), 0, 3*size*sizeof(double)));
        allocate(s.energy, size);
        allocate(s.virial, 3*size);
        packed(s.x, size);
        packed(s.xfp, size);
        packed(s.rho_table, species*s.nr, rho);
        packed(s.embed_table, species*s.ne, embed);
        packed(s.pair_table, species*species*s.nr, pair);
        if (species > 1) {
            allocate(s.types, size);
            std::vector<double> table = masses;
            for (double m : masses) table.push_back(1./m);
            allocate(s.masses, table.size());
            upload(s.masses, table.data(), table.size());
        }
        allocate(s.error, 1);
        allocate(s.counts, cells);
        allocate(s.bins, cells*BIN_CAPACITY);
        size_t tile = 32/lanes;
        allocate(s.neighbors, ((size+tile-1)/tile)*tile*MAX_NEIGH);
        allocate(s.degree, size);
        allocate(s.cells, b);
        allocate(s.thermo, b);
        allocate(s.schedule, 1);
        check(cuMemAllocHost(reinterpret_cast<void **>(&parameters), sizeof(Schedule)));
        check(cuStreamSynchronize(nullptr)); // complete pageable uploads before nonblocking work
        check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        CUgraph captured = nullptr;
        try { sequence(0); }
        catch (...) {
            cuStreamEndCapture(stream, &captured);
            if (captured) cuGraphDestroy(captured);
            throw;
        }
        check(cuStreamEndCapture(stream, &captured));
#if CUDA_VERSION >= 12000
        CUresult status = cuGraphInstantiate(&graph, captured, 0);
#else
        CUresult status = cuGraphInstantiate(&graph, captured, nullptr, nullptr, 0);
#endif
        cuGraphDestroy(captured);
        check(status);
    }
    void require_state() {
        if (!ready) throw std::runtime_error("call set_state before advancing or reading the engine");
    }
    int complete() {
        check(cuStreamSynchronize(stream));
        int code;
        download(&code, s.error, 1);
        ready = code == 0;
        return code;
    }
    void read_totals() { download(totals.data(), s.thermo, s.batches); }
};
} // namespace

// Return 0 on success, positive sticky device error code, or -1 with host diagnostic.
// All host arrays are contiguous, atom-major within each replica. One caller per handle.
extern "C" const char *eam_gpu_last_error() { return message.c_str(); }

extern "C" int eam_gpu_create(Engine **out, const char *source, int device, int batches, int n,
                              int lanes, int remove_com, int species, U64 seed, const double *masses, double cutoff,
                              double skin, double dr, double drho, int nr, int ne,
                              const float *rho, const float *embed, const float *pair) {
    return invoke([&] {
        auto e = std::make_unique<Engine>();
        if (batches < 1 || batches > 65535 || n < 2 || (long long)batches*n > 60000000 ||
            (lanes != 4 && lanes != 8 && lanes != 16 && lanes != 32))
            throw std::invalid_argument("invalid batch, atom count or lane width");
        auto &s = e->s;
        s.n = n;
        s.batches = batches;
        s.capacity = std::max(8, n/8);
        s.dof = 3*n - (remove_com ? 3 : 0);
        s.seed = seed;
        if (species < 1 || species > 256 || !masses)
            throw std::invalid_argument("invalid species count or mass table");
        e->masses.assign(masses, masses+species);
        s.mass = masses[0];
        s.cutoff = cutoff;
        s.radius = cutoff+skin;
        s.invr = 1./dr;
        s.invrho = 1./drho;
        s.nr = nr;
        s.ne = ne;
        e->lanes = lanes;
        e->setup(device, source, rho, embed, pair);
        *out = e.release();
        return 0;
    });
}

// Only the eager initialization kernel reads this seed. Graph replays use each cell's RNG.
extern "C" void eam_gpu_restart_seed(Engine *e, U64 seed) { e->s.seed = seed; }
extern "C" long long eam_gpu_elapsed_steps(const Engine *e) { return e->steps; }

extern "C" int eam_gpu_set_state(Engine *e, const double *q, const double *v, const double *box,
                                 const unsigned char *types) {
    return invoke([&] {
        Context guard(e->context);
        auto &s = e->s;
        e->ready = false;
        e->steps = 0;
        int count = 3*s.n*s.batches;
        if (s.types) {
            if (!types || *std::max_element(types, types+count/3) >= e->masses.size())
                throw std::invalid_argument("missing or invalid atom types");
            upload(s.types, types, count/3);
        }
        upload(s.q, q, count);
        if (s.dof == 3*s.n-3) {
            std::vector<double> centered(v,v+count);
            for (int b=0; b<s.batches; ++b) {
                double total = s.n;
                if (s.types) {
                    total = 0.;
                    for (int i=0; i<s.n; ++i) total += e->masses[types[b*s.n+i]];
                }
                for (int a=0; a<3; ++a) {
                    double *p = centered.data()+3*b*s.n+a;
                    double sum = 0.;
                    if (s.types) {
                        for (int i=0; i<s.n; ++i) sum += e->masses[types[b*s.n+i]]*p[3*i];
                    } else {
                        for (int i=0; i<s.n; ++i) sum += p[3*i];
                    }
                    double mean = sum/total;
                    for (int i=0; i<s.n; ++i) p[3*i] -= mean;
                }
            }
            upload(s.v, centered.data(), count);
        } else upload(s.v, v, count);
        upload(s.box, box, 3*s.batches);
        check(cuMemsetD32(ptr(s.error), 0, 1));
        check(cuStreamSynchronize(nullptr));
        e->sequence(1);
        return e->complete();
    });
}

static int advance(Engine *e, int n_steps, const Schedule *schedule, const double *guide_force) {
    return invoke([&] {
        e->require_state();
        Context guard(e->context);
        Schedule p = *schedule;
        if (n_steps < 1 || p.mode < 0 || p.mode > 3 || !(p.dt > 0) || p.duration <= 0 ||
            p.offset < 0 || !(p.tau_t > 0 && p.tau_p > 0 && p.beta > 0) ||
            (p.mode && !(p.start > 0 && p.end > 0)))
            throw std::invalid_argument("invalid step count, mode, timestep, ramp or bath parameters");
        p.offset -= e->steps;
        p.guided = guide_force != nullptr;
        e->ready = false;
        if (p.guided) {
            upload(e->s.ext_force, guide_force, 3*e->s.n*e->s.batches);
            check(cuStreamSynchronize(nullptr)); // pageable host upload before nonblocking replay
        }
        *e->parameters = p;
        check(cuMemcpyHtoDAsync(ptr(e->s.schedule), e->parameters, sizeof(p), e->stream));
        for (int i=0; i<n_steps; ++i) check(cuGraphLaunch(e->graph, e->stream));
        e->steps += n_steps;
        return e->complete();
    });
}

extern "C" int eam_gpu_step_block(Engine *e, int n_steps, const Schedule *schedule) {
    return advance(e, n_steps, schedule, nullptr);
}
extern "C" int eam_gpu_step_guided(Engine *e, int n_steps, const Schedule *schedule, const double *guide_force) {
    return advance(e, n_steps, schedule, guide_force);
}

// Initialization and every step leave forces and observables current.
extern "C" int eam_gpu_eval_forces(Engine *e, double *f, double *pe, double *virial,
                                  double *atom_pe, double *atom_virial) {
    return invoke([&] {
        e->require_state();
        Context guard(e->context);
        auto &s = e->s;
        int size = s.n*s.batches;
        download(f, s.force, 3*size);
        if (atom_pe) download(atom_pe, s.energy, size);
        if (atom_virial) download(atom_virial, s.virial, 3*size);
        e->read_totals();
        for (int b=0; b<s.batches; ++b) {
            pe[b] = e->totals[b].pe;
            std::copy_n(e->totals[b].virial, 3, virial+3*b);
        }
        return 0;
    });
}
extern "C" int eam_gpu_get_state(Engine *e, double *q, double *v, double *box, double *pe,
                                double *ke, double *temp, double *pressure, long long *rebuilds) {
    return invoke([&] {
        e->require_state();
        Context guard(e->context);
        auto &s = e->s;
        download(q, s.q, 3*s.n*s.batches);
        download(v, s.v, 3*s.n*s.batches);
        download(box, s.box, 3*s.batches);
        e->read_totals();
        for (int b=0; b<s.batches; ++b) {
            const Thermo &t = e->totals[b];
            pe[b] = t.pe;
            ke[b] = t.ke;
            temp[b] = t.temp;
            std::copy_n(t.pressure, 3, pressure+3*b);
            rebuilds[b] = t.rebuilds;
        }
        return 0;
    });
}
extern "C" void eam_gpu_destroy(Engine *e) { delete e; }
