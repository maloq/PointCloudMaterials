// GPL-2.0-or-later. The .cu file also defines the host/device parameter ABI.
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <cuda.h>
#include <nvrtc.h>
#include <algorithm>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "fast_tersoff_gpu.cu"

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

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

    void load(CUmodule &module, CUdevice device, const char *source) {
        int major, minor;
        check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
        check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
        int count;
        check(nvrtcGetNumSupportedArchs(&count));
        std::vector<int> supported(count);
        check(nvrtcGetSupportedArchs(supported.data()));
        int capability = 10*major+minor, arch = 0;
        for (int sm : supported) if (sm <= capability && sm > arch) arch = sm;
        if (arch < 60) throw std::runtime_error("Need NVRTC support for this GPU and sm_60 or higher");
        // Older NVRTC can still emit PTX for a newer GPU.
        bool native = arch == capability;
        std::string target = std::string("--gpu-architecture=") +
                             (native ? "sm_" : "compute_") + std::to_string(arch);
        // Reuse compiled images across independent engines and contexts.
        // CUmodule handles themselves belong to their CUDA context.
        static std::mutex lock;
        static std::map<std::string, std::vector<char>> images;
        std::string key = target + source;
        std::unique_lock<std::mutex> guard(lock);
        auto hit = images.find(key);
        if (hit != images.end()) {
            const char *data = hit->second.data();
            guard.unlock();
            check(cuModuleLoadData(&module, data));
            return;
        }
        const char *options[] = {target.c_str(), "--std=c++17"};
        check(nvrtcCreateProgram(&program, source, "fast_tersoff_gpu.cu", 0, nullptr, nullptr));
        size_t size;
        if (nvrtcCompileProgram(program, 2, options) != NVRTC_SUCCESS) {
            check(nvrtcGetProgramLogSize(program, &size));
            std::vector<char> log(size);
            check(nvrtcGetProgramLog(program, log.data()));
            throw std::runtime_error("NVRTC compilation failed: " + std::string(log.data()));
        }
        check(native ? nvrtcGetCUBINSize(program, &size) : nvrtcGetPTXSize(program, &size));
        std::vector<char> image(size);
        check(native ? nvrtcGetCUBIN(program, image.data()) : nvrtcGetPTX(program, image.data()));
        const char *data = images.emplace(key, std::move(image)).first->second.data();
        guard.unlock();
        check(cuModuleLoadData(&module, data));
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
    CUgraphExec graph = nullptr, nve_inner = nullptr;
    Schedule *parameters = nullptr;
    std::vector<CUdeviceptr> allocations;
    std::vector<Thermo> totals;
    long long steps = 0, ticks = 0;
    bool ready = false;

    ~Engine() {
        if (!context) return;
        if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
            if (stream) cuStreamSynchronize(stream);
            if (graph) cuGraphExecDestroy(graph);
            if (nve_inner) cuGraphExecDestroy(nve_inner);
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
    void launch(const char *name, int x, int y, int threads, int init = 0) {
        CUfunction f;
        check(cuModuleGetFunction(&f, module, name));
        void *args[] = {&s, &init};
        check(cuLaunchKernel(f, x, y, 1, threads, 1, 1, 0, stream, args, nullptr));
    }
    void sequence(Phase phase) {
        int b = s.batches, n = s.n;
        launch("prepare", blocks(b,32), 1, 32, phase == INITIAL);
        launch("drift", blocks(n,128), b, 128, phase);
        launch("clear_bins", blocks(s.capacity,128), b, 128);
        launch("fill_bins", blocks(n,128), b, 128);
        launch("build_list", blocks(n,16), b, 128);
        launch("forces", blocks(n,8), b, 64);
        if (phase == INITIAL || phase == STEP) launch("finish", b, 1, 256, phase == INITIAL);
    }
    void setup(int ordinal, const char *source) {
        check(cuInit(0));
        check(cuDeviceGet(&device, ordinal));
        check(cuDevicePrimaryCtxRetain(&context, device));
        Context guard(context);
        Compiler{}.load(module, device, source);
        check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));
        size_t b = s.batches, size = b*s.n, cells = b*s.capacity;
        totals.resize(b);
        allocate(s.q, 3*size);
        allocate(s.v, 3*size);
        allocate(s.box, 3*b);
        allocate(s.reference, 3*size);
        allocate(s.force, 3*size);
        allocate(s.energy, size);
        allocate(s.virial, 6*size);
        allocate(s.error, 1);
        allocate(s.counts, cells);
        allocate(s.bins, cells*BIN_CAPACITY);
        size_t tile = 4;
        allocate(s.neighbors, ((size+tile-1)/tile)*tile*MAX_NEIGH);
        allocate(s.degree, size);
        allocate(s.cells, b);
        allocate(s.thermo, b);
        allocate(s.schedule, 1);
        check(cuMemAllocHost(reinterpret_cast<void **>(&parameters), sizeof(Schedule)));
        capture(graph, STEP);
        capture(nve_inner, NVE_INNER);
    }
    void capture(CUgraphExec &out, Phase phase) {
        check(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
        CUgraph captured = nullptr;
        try { sequence(phase); }
        catch (...) {
            cuStreamEndCapture(stream, &captured);
            if (captured) cuGraphDestroy(captured);
            throw;
        }
        check(cuStreamEndCapture(stream, &captured));
#if CUDA_VERSION >= 12000
        CUresult status = cuGraphInstantiate(&out, captured, 0);
#else
        CUresult status = cuGraphInstantiate(&out, captured, nullptr, nullptr, 0);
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
API const char *tersoff_gpu_last_error() { return message.c_str(); }

API int tersoff_gpu_create(Engine **out, const char *source, int device, int batches, int n,
                                   int remove_com, U64 seed, double cutoff, double skin) {
    return invoke([&] {
        auto e = std::make_unique<Engine>();
        if (batches < 1 || batches > 65535 || n < 2 || (long long)batches*n > 60000000)
            throw std::invalid_argument("invalid batch or atom count");
        auto &s = e->s;
        s.n = n;
        s.batches = batches;
        s.capacity = std::max(8, n/2);
        s.dof = 3*n - (remove_com ? 3 : 0);
        s.seed = seed;
        s.cutoff = cutoff;
        s.radius = cutoff+skin;
        e->setup(device, source);
        *out = e.release();
        return 0;
    });
}

API int tersoff_gpu_set_state(Engine *e, const double *q, const double *v, const double *box) {
    return invoke([&] {
        Context guard(e->context);
        auto &s = e->s;
        e->ready = false;
        e->steps = e->ticks = 0;
        int count = 3*s.n*s.batches;
        upload(s.q, q, count);
        upload(s.v, v, count);
        upload(s.box, box, 3*s.batches);
        check(cuMemsetD32(ptr(s.error), 0, 1));
        check(cuStreamSynchronize(nullptr));
        e->sequence(INITIAL);
        return e->complete();
    });
}

API int tersoff_gpu_step_block(Engine *e, int n_steps, int substeps, const Schedule *schedule) {
    return invoke([&] {
        e->require_state();
        Context guard(e->context);
        Schedule p = *schedule;
        if (n_steps < 1 || substeps < 1 || (p.mode && substeps != 1) ||
            p.mode < 0 || p.mode > 3 || !(p.dt > 0) || p.duration <= 0 ||
            p.offset < 0 || !(p.tau_t > 0 && p.tau_p > 0 && p.beta > 0) ||
            (p.mode && !(p.start > 0 && p.end > 0)))
            throw std::invalid_argument("invalid step count, mode, timestep, ramp or bath parameters");
        p.offset -= e->ticks;
        p.dt /= substeps;
        long long ticks = (long long)n_steps * substeps;
        e->ready = false;
        *e->parameters = p;
        check(cuMemcpyHtoDAsync(ptr(e->s.schedule), e->parameters, sizeof(p), e->stream));
        if (p.mode == 0 && ticks > 1) {
            // No intermediate thermodynamic reductions or host transfers.
            e->sequence(NVE_FIRST);
            for (long long i=1; i<ticks; ++i) check(cuGraphLaunch(e->nve_inner, e->stream));
            e->launch("finish", e->s.batches, 1, 256);
        } else {
            for (int i=0; i<n_steps; ++i) check(cuGraphLaunch(e->graph, e->stream));
        }
        e->ticks += ticks;
        e->steps += n_steps;
        return e->complete();
    });
}

// Initialization and every step leave forces and observables current.
API int tersoff_gpu_eval_forces(Engine *e, double *f, double *pe, double *virial) {
    return invoke([&] {
        e->require_state();
        Context guard(e->context);
        auto &s = e->s;
        int size = s.n*s.batches;
        download(f, s.force, 3*size);
        e->read_totals();
        for (int b=0; b<s.batches; ++b) {
            pe[b] = e->totals[b].pe;
            const double *w = e->totals[b].virial;
            double *v = virial+9*b;
            v[0] = w[0]; v[4] = w[1]; v[8] = w[2];
            v[1] = v[3] = w[3];
            v[2] = v[6] = w[4];
            v[5] = v[7] = w[5];
        }
        return 0;
    });
}
API int tersoff_gpu_get_state(Engine *e, double *q, double *v, double *box, double *pe,
                                double *ke, double *temp, double *pressure, long long *rebuilds, long long *step) {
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
            step[b] = e->steps;
        }
        return 0;
    });
}
API void tersoff_gpu_destroy(Engine *e) { delete e; }
