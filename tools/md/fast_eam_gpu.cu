// GPL-2.0-or-later. Shared POD layout for the driver and NVRTC.
constexpr int MAX_NEIGH = 320, BIN_CAPACITY = 256;
constexpr double ACCEL_CONV = 9648.533215665327, KB_EV = 8.617333262145179e-5;
constexpr double EV_A3_TO_BAR = 1602176.634;
using U64 = unsigned long long;
#ifndef __CUDACC_RTC__
struct float4;
#endif

struct Schedule {
    double dt, start, end, tau_t, pressure, tau_p, beta;
    long long offset, duration;
    int mode, guided;
};
struct Thermo {
    double pe, ke, temp, pressure[3], virial[3];
    long long rebuilds;
};
struct Cell {
    double old[3], scale[3], ratio[3], gap, guard;
    int dims[3], rebuild;
    long long step;
    U64 rng;
};
struct System {
    double *q, *v, *box, *reference, *force, *ext_force, *energy, *virial;
    float4 *x, *xfp, *rho_table, *embed_table, *pair_table;
    int *error, *counts, *bins, *degree;
    unsigned *neighbors;
    unsigned char *types;
    double *masses; // [mass, inverse mass], each in potential order
    Cell *cells;
    Thermo *thermo;
    Schedule *schedule;
    double mass, cutoff, radius;
    float invr, invrho;
    int nr, ne, n, capacity, dof, batches;
    U64 seed;
};

#ifdef __CUDACC_RTC__
constexpr unsigned FULL = 0xffffffffu;
constexpr int GROUP = LANES;
constexpr int PER_WARP = 32 / GROUP;
// Global atom indices are < 60M. Cache the neighbor species in the high
// bits on rebuild to avoid a second indirect load in both pair passes.
constexpr int ID_BITS = 26;
constexpr bool PACK_TYPES = N_SPECIES > 1 && N_SPECIES <= (1 << (32-ID_BITS));

__device__ inline int species(System s, int j) {
    if constexpr (N_SPECIES == 1) return 0;
    else return __ldg(s.types+j);
}

__device__ inline void fail(System s, int code) { atomicCAS(s.error, 0, code); }

__device__ inline double wrap(double x, double L) {
    if (x >= 0 && x < L) return x;
    x -= L * floor(x / L);
    return x >= L || x < 0 ? 0. : x;
}
__device__ inline double image(double x, double L) {
    return x > .5*L ? x-L : (x < -.5*L ? x+L : x);
}

// SplitMix64, one persistent counter per replica. Keep uniforms off both endpoints.
__device__ inline U64 mix(U64 z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
struct Random {
    U64 counter;
    __device__ double uniform() {
        return (double(mix(counter += 0x9e3779b97f4a7c15ULL) >> 12) + .5) * 0x1p-52;
    }
    __device__ double normal() {
        double r = sqrt(-2. * log(uniform()));
        return r * cos(6.283185307179586 * uniform());
    }
    // Marsaglia-Tsang gamma rejection, k >= 2 for N >= 2 with COM removed.
    __device__ double chi2(int k) {
        double d = .5*k - 1./3., c = 1./sqrt(9.*d);
        for (;;) {
            double x = normal(), a = 1. + c*x;
            if (a <= 0.) continue;
            double v = a*a*a, u = uniform(), xx = x*x;
            if (u < 1. - .0331*xx*xx || log(u) < .5*xx + d*(1.-v+log(v)))
                return 2.*d*v;
        }
    }
};

__device__ inline double target(const Schedule &p, long long step) {
    double f = fmin(1., double(step + p.offset) / double(p.duration));
    return p.start + (p.end - p.start)*f;
}

// Bernetti & Bussi, Eqs. 5 and 9b (Euler in log volume/height).
// The old force is used for the first half kick, as in their Euler scheme.
extern "C" __global__ void prepare(System s, int init) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= s.batches || *s.error) return;
    Cell &c = s.cells[b];
    double *L = s.box + 3*b;
    double mu = 1.;
    int mode = 0;
    if (init) {
        c = Cell{};
        c.rng = mix(mix(s.seed) + b);
        s.thermo[b] = Thermo{};
    } else {
        const Schedule &p = *s.schedule;
        mode = p.mode;
        ++c.step;
        if (mode >= 2) {
            const double *P = s.thermo[b].pressure;
            double Pint = mode == 2 ? (P[0]+P[1]+P[2])/3. : P[2];
            double mobility = p.beta * p.dt / p.tau_p / (mode == 2 ? 1. : 3.);
            double thermal = KB_EV * target(p,c.step) * EV_A3_TO_BAR / (L[0]*L[1]*L[2]);
            Random r{c.rng};
            double eps = mobility*(Pint-p.pressure) + sqrt(2.*mobility*thermal)*r.normal();
            c.rng = r.counter;
            mu = exp(mode == 2 ? eps/3. : eps);
        }
    }
    c.rebuild = init;
    double smallest = 1.e100;
    for (int a=0; a<3; ++a) {
        c.scale[a] = mode == 3 && a != 2 ? 1. : mu;
        L[a] *= c.scale[a];
        if (!isfinite(L[a]) || L[a] < 2.*s.radius) { fail(s,3); return; }
        c.ratio[a] = init ? 1. : L[a]/c.old[a];
        smallest = fmin(smallest,c.ratio[a]);
    }
    // Any excluded pair is still at least min(ratio)*radius - 2*max_disp apart.
    // Cover rounding of centered float positions, periodic subtraction and r².
    c.guard = fmax(.0002, 0x1p-20*fmax(L[0],fmax(L[1],L[2])));
    c.gap = smallest*s.radius - s.cutoff - c.guard;
}

// The external block force is only used in the two Verlet kicks.
__device__ inline double kick_force(System s, int k, bool guided) {
    double f = s.force[k];
    return guided ? f + s.ext_force[k] : f;
}

extern "C" __global__ void drift(System s, int init) {
    int b = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n || *s.error) return;
    int j = b*s.n+i;
    Cell &c = s.cells[b];
    double dt = init ? 0. : s.schedule->dt;
    bool guided = !init && s.schedule->guided;
    double kick = .5*dt*ACCEL_CONV;
    int type = species(s,j);
    if constexpr (N_SPECIES == 1) kick /= s.mass;
    else kick *= __ldg(s.masses+N_SPECIES+type);
    double d2 = 0.;
    float xyz[3];
    #pragma unroll
    for (int a=0; a<3; ++a) {
        int k = 3*j+a;
        double L = s.box[3*b+a], q = s.q[k], v = s.v[k];
        if (!init) {
            v = v/c.scale[a] + kick*kick_force(s,k,guided);
            q = q*c.scale[a] + dt*v;
            s.v[k] = v;
        }
        if (!isfinite(q) || !isfinite(v)) { fail(s,4); return; }
        q = wrap(q,L);
        s.q[k] = q;
        xyz[a] = float(q-.5*L);
        if (!init) {
            double d = image(q-s.reference[k]*c.ratio[a],L);
            d2 += d*d;
        }
    }
    // The unused fourth position component carries the tag into build_list
    // for free with its existing float4 load. xfp.w later holds F' instead.
    float tag = PACK_TYPES ? __uint_as_float(unsigned(type) << ID_BITS) : 0.f;
    s.x[j] = make_float4(xyz[0],xyz[1],xyz[2],tag);
    if (!init && (c.gap <= 0. || 4.*d2 >= c.gap*c.gap)) atomicExch(&c.rebuild,1);
}

extern "C" __global__ void clear_bins(System s) {
    int b = blockIdx.y, i = blockIdx.x*blockDim.x+threadIdx.x;
    Cell &c = s.cells[b];
    if (!c.rebuild || *s.error) return;
    if (i < s.capacity) s.counts[b*s.capacity+i] = 0;
    if (i) return;
    ++s.thermo[b].rebuilds;
    int *d = c.dims;
    for (int a=0; a<3; ++a) {
        c.old[a] = s.box[3*b+a];
        d[a] = int(fmin(double(s.capacity),floor(c.old[a]/s.radius)));
    }
    // Coarsen sparse grids without ever making bins narrower than the radius.
    while (double(d[0])*d[1]*d[2] > s.capacity) {
        int a = d[0] > d[1] ? 0 : 1;
        if (d[2] > d[a]) a = 2;
        d[a] = (d[a]+1)/2;
    }
}

__device__ inline int bin_coord(System s, int j, int a, const Cell &c) {
    return min(c.dims[a]-1, int(s.q[3*j+a]*c.dims[a]/c.old[a]));
}
__device__ inline int index3(int b, int cap, const int *d, int x, int y, int z) {
    return b*cap + (x*d[1]+y)*d[2]+z;
}
extern "C" __global__ void fill_bins(System s) {
    int b = blockIdx.y, i = blockIdx.x*blockDim.x+threadIdx.x;
    const Cell &c = s.cells[b];
    if (i >= s.n || !c.rebuild || *s.error) return;
    int j = b*s.n+i;
    int id = index3(b,s.capacity,c.dims,bin_coord(s,j,0,c),bin_coord(s,j,1,c),bin_coord(s,j,2,c));
    int slot = atomicAdd(s.counts+id,1);
    if (slot >= BIN_CAPACITY) { fail(s,1); return; }
    s.bins[id*BIN_CAPACITY+slot] = j;
    for (int a=0; a<3; ++a) s.reference[3*j+a] = s.q[3*j+a];
}

// Remove the scheduling dependence of atomic insertion before summing in float.
// One CTA sorts a bin, using only warp shuffles for bins of <= 32 atoms.
extern "C" __global__ void order_bins(System s) {
    int b = blockIdx.y, t = threadIdx.x;
    const Cell &c = s.cells[b];
    if (!c.rebuild || *s.error) return;
    int cells = c.dims[0]*c.dims[1]*c.dims[2];
    __shared__ int keys[BIN_CAPACITY];
    for (int i=blockIdx.x; i<cells; i+=gridDim.x) {
        int id = b*s.capacity+i, count = s.counts[id];
        if (count < 2) continue;
        int *bin = s.bins+id*BIN_CAPACITY;
        int key = t < count ? bin[t] : 0x7fffffff;
        for (int size=2; size/2<count; size*=2) {
            for (int d=size/2; d; d/=2) {
                int other;
                if (d < 32) {
                    other = __shfl_xor_sync(FULL,key,d);
                } else {
                    keys[t] = key;
                    __syncthreads();
                    other = keys[t^d];
                    __syncthreads();
                }
                key = ((t & size) != 0) == ((t & d) != 0) ? min(key,other) : max(key,other);
            }
        }
        if (t < count) bin[t] = key;
    }
}

__device__ inline float minimum(float x, float L) {
    return x > .5f*L ? x-L : (x < -.5f*L ? x+L : x);
}

// Tile the list by consumer warp. Each pass over a tile reads 32 consecutive IDs.
__device__ inline long long address(int i, int slot) {
    return (long long)(i/PER_WARP)*(MAX_NEIGH*PER_WARP) +
           (slot/GROUP)*32 + (i%PER_WARP)*GROUP + slot%GROUP;
}
__device__ inline int adjacent(int i, int offset, int n) {
    int x = i+offset;
    return x < 0 ? x+n : (x >= n ? x-n : x);
}
extern "C" __global__ void build_list(System s) {
    int b = blockIdx.y, i = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    const Cell &c = s.cells[b];
    if (i >= s.n || !c.rebuild) return;
    int lane = threadIdx.x%32, j = b*s.n+i;
    if (__any_sync(FULL,*s.error != 0)) return;
    const int *d = c.dims;
    int ix = bin_coord(s,j,0,c), iy = bin_coord(s,j,1,c), iz = bin_coord(s,j,2,c);
    float4 center = __ldg(s.x+j);
    float Lx = c.old[0], Ly = c.old[1], Lz = c.old[2];
    float radius = float(s.radius+c.guard);
    int n = 0;
    // With only two bins, offsets -1 and +1 denote the same image.
    for (int x=-1; x<min(2,d[0]-1); ++x)
    for (int y=-1; y<min(2,d[1]-1); ++y)
    for (int z=-1; z<min(2,d[2]-1); ++z) {
        int id = index3(b,s.capacity,d,adjacent(ix,x,d[0]),adjacent(iy,y,d[1]),adjacent(iz,z,d[2]));
        int count = s.counts[id];
        for (int t=0; t<count; t+=32) {
            int k = t+lane<count ? s.bins[id*BIN_CAPACITY+t+lane] : j;
            float4 pos = __ldg(s.x+k);
            float dx = minimum(pos.x-center.x,Lx), dy = minimum(pos.y-center.y,Ly);
            float dz = minimum(pos.z-center.z,Lz);
            float rr = dx*dx+dy*dy+dz*dz;
            unsigned mask = __ballot_sync(FULL,k != j && rr < radius*radius);
            int slot = n + __popc(mask & ((1u<<lane)-1));
            if ((mask >> lane & 1u) && slot < MAX_NEIGH) {
                unsigned entry = k;
                if constexpr (PACK_TYPES) entry |= __float_as_uint(pos.w);
                s.neighbors[address(j,slot)] = entry;
            }
            n += __popc(mask);
        }
    }
    if (!lane) {
        if (n > MAX_NEIGH) fail(s,2);
        s.degree[j] = min(n,MAX_NEIGH);
    }
}

struct Cubic {
    float4 c;
    float t;
    __device__ float value() const { return ((c.w*t+c.z)*t+c.y)*t+c.x; }
    __device__ float deriv(float inv) const { return ((3.f*c.w*t+2.f*c.z)*t+c.y)*inv; }
};
__device__ inline Cubic spline(const float4 *table, int n, float u) {
    int k = min(int(u),n-1);
    return {__ldg(table+k),fminf(u-k,1.f)};
}
template<class T>
__device__ inline T sum_group(T v, unsigned mask) {
    #pragma unroll
    for (int d=GROUP/2; d; d/=2) v += __shfl_down_sync(mask,v,d,GROUP);
    return v;
}

// The density pass reads x and writes a separate xfp array. No read-only cache
// line is modified by another warp during the same kernel.
template<bool forces>
__device__ inline void evaluate(System s) {
    int b = blockIdx.y, i = (blockIdx.x*blockDim.x+threadIdx.x)/GROUP;
    if (__any_sync(FULL,*s.error != 0) || i >= s.n) return;
    unsigned mask = (FULL >> (32-GROUP)) << ((threadIdx.x%32)/GROUP*GROUP);
    int lane = threadIdx.x%GROUP, j = b*s.n+i;
    const float4 *p = forces ? s.xfp : s.x;
    float4 x = __ldg(p+j);
    float Lx = s.box[3*b], Ly = s.box[3*b+1], Lz = s.box[3*b+2];
    float fx=0, fy=0, fz=0, rho=0;
    double e=0, xx=0, yy=0, zz=0;
    float rc2 = float(s.cutoff*s.cutoff);
    int ti = PACK_TYPES && !forces ? __float_as_uint(x.w) >> ID_BITS : species(s,j);
    const float4 *pair_row = s.pair_table + ti*N_SPECIES*s.nr;
    const float4 *rho_i = s.rho_table + ti*s.nr;
    for (int t=lane; t<s.degree[j]; t+=GROUP) {
        unsigned entry = __ldg(s.neighbors+address(j,t));
        int k = PACK_TYPES ? entry & ((1u<<ID_BITS)-1) : entry;
        int tj = PACK_TYPES ? entry >> ID_BITS : species(s,k);
        float4 y = __ldg(p+k);
        float dx = minimum(y.x-x.x,Lx), dy = minimum(y.y-x.y,Ly), dz = minimum(y.z-x.z,Lz);
        float r2 = dx*dx+dy*dy+dz*dz;
        if (r2 >= rc2) continue;
        if (!(r2 > 0.f)) { fail(s,5); continue; }
        float ir = rsqrtf(r2);
        // FMA residual correction reduces the rounding error in r2*rsqrtf(r2).
        float r = r2*ir;
        r = fmaf(.5f*ir,fmaf(-r,r,r2),r);
        float u = r*s.invr;
        Cubic a = spline(s.rho_table+tj*s.nr,s.nr,u);
        if constexpr (!forces) {
            rho += a.value();
        } else {
            Cubic z = spline(pair_row+tj*s.nr,s.nr,u);
            float phi = z.value()*ir;
            float embed;
            if constexpr (N_SPECIES == 1) {
                embed = (x.w+y.w)*a.deriv(s.invr);
            } else {
                // x.w = F'_i, y.w = F'_j. Each density comes from the opposite atom.
                Cubic back = spline(rho_i,s.nr,u);
                embed = x.w*a.deriv(s.invr) + y.w*back.deriv(s.invr);
            }
            // Displacement is x_j - x_i, hence the positive radial derivative.
            float gr = (embed + (z.deriv(s.invr)-phi)*ir)*ir;
            fx += gr*dx; fy += gr*dy; fz += gr*dz;
            e += .5*double(phi);
            double w = -.5*double(gr);
            xx += w*dx*dx; yy += w*dy*dy; zz += w*dz*dz;
        }
    }
    if constexpr (!forces) {
        rho = sum_group(rho,mask);
        if (lane) return;
        float u = rho*s.invrho;
        if (!(u >= 0.f && u <= s.ne)) { fail(s,6); return; }
        Cubic a = spline(s.embed_table+ti*s.ne,s.ne,u);
        x.w = a.deriv(s.invrho);
        s.xfp[j] = x;
        s.energy[j] = double(a.value());
    } else {
        fx = sum_group(fx,mask); fy = sum_group(fy,mask); fz = sum_group(fz,mask);
        e = sum_group(e,mask);
        xx = sum_group(xx,mask); yy = sum_group(yy,mask); zz = sum_group(zz,mask);
        if (lane) return;
        if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz) || !isfinite(e+xx+yy+zz))
            fail(s,7);
        s.force[3*j] = fx; s.force[3*j+1] = fy; s.force[3*j+2] = fz;
        s.energy[j] += e;
        s.virial[3*j] = xx; s.virial[3*j+1] = yy; s.virial[3*j+2] = zz;
    }
}
extern "C" __global__ void density(System s) { evaluate<false>(s); }
extern "C" __global__ void forces(System s) { evaluate<true>(s); }

__device__ inline double warp_sum(double v) {
    #pragma unroll
    for (int d=16; d; d/=2) v += __shfl_down_sync(FULL,v,d);
    return v;
}
// One 256-thread reduction per replica. Keep all seven sums in double.
extern "C" __global__ void finish(System s, int init) {
    int b = blockIdx.x, t = threadIdx.x;
    if (__syncthreads_or(*s.error != 0)) return;
    __shared__ double partial[7][8], scale;
    double value[7] = {};
    // Factor out the constant mass only for the single-element reduction.
    double common_mass = N_SPECIES == 1 ? s.mass : 1.;
    double half_dt = init ? 0. : .5*s.schedule->dt*ACCEL_CONV/common_mass;
    bool guided = !init && s.schedule->guided;
    for (int i=t; i<s.n; i+=256) {
        int j = b*s.n+i;
        double mass = 1., kick = half_dt;
        if constexpr (N_SPECIES > 1) {
            int type = species(s,j);
            mass = __ldg(s.masses+type);
            kick *= __ldg(s.masses+N_SPECIES+type);
        }
        value[0] += s.energy[j];
        #pragma unroll
        for (int a=0; a<3; ++a) {
            int k = 3*j+a;
            double v = s.v[k] + kick*kick_force(s,k,guided);
            s.v[k] = v;
            value[1+a] += s.virial[k];
            value[4+a] += mass*v*v;
        }
    }
    #pragma unroll
    for (int a=0; a<7; ++a) {
        double v = warp_sum(value[a]);
        if (t%32 == 0) partial[a][t/32] = v;
    }
    __syncthreads();
    if (t < 32) {
        #pragma unroll
        for (int a=0; a<7; ++a) value[a] = warp_sum(t < 8 ? partial[a][t] : 0.);
    }
    bool bath = !init && s.schedule->mode != 0;
    if (!t) {
        double ke = .5*common_mass/ACCEL_CONV*(value[4]+value[5]+value[6]);
        double alpha = 1.;
        if (bath) {
            if (!(ke > 0.) || !isfinite(ke)) {
                fail(s,8);
            } else {
                // Exact signed CSVR transition. The normal along v and the
                // chi-square in the orthogonal subspace are independent.
                Cell &c = s.cells[b];
                const Schedule &p = *s.schedule;
                Random r{c.rng};
                double loss = -expm1(-p.dt/p.tau_t);
                double h = .5*KB_EV*target(p,c.step)*loss/ke;
                double along = sqrt(1.-loss)+sqrt(h)*r.normal();
                alpha = copysign(sqrt(along*along+h*r.chi2(s.dof-1)),along);
                c.rng = r.counter;
            }
        }
        scale = alpha;
        Thermo &out = s.thermo[b];
        out.pe = value[0];
        out.ke = ke*alpha*alpha;
        out.temp = 2.*out.ke/(KB_EV*s.dof);
        const double *L = s.box+3*b;
        double conv = EV_A3_TO_BAR/(L[0]*L[1]*L[2]);
        for (int a=0; a<3; ++a) {
            out.virial[a] = value[1+a];
            double twice_k = common_mass/ACCEL_CONV*value[4+a]*alpha*alpha;
            out.pressure[a] = (twice_k+out.virial[a])*conv;
            if (!isfinite(out.pressure[a])) fail(s,8);
        }
        if (!isfinite(out.temp+out.pe)) fail(s,8);
    }
    if (bath) {
        __syncthreads();
        for (int i=t; i<3*s.n; i+=256) s.v[3*b*s.n+i] *= scale;
    }
}
#endif
