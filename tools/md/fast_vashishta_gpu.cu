// GPL-2.0-or-later. Shared POD layout for the driver and NVRTC.
constexpr int MAX_NEIGH = 320, BIN_CAPACITY = 256, MAX_SHORT = 32;
constexpr double ACCEL_CONV = 9648.533215665327, KB_EV = 8.617333262145179e-5;
constexpr double EV_A3_TO_BAR = 1602176.634;
using U64 = unsigned long long;
#ifndef __CUDACC_RTC__
struct double4;
#endif

struct Schedule {
    double dt, start, end, tau_t, pressure, tau_p, beta;
    long long offset, duration;
    int mode;
};
struct Thermo {
    double pe, ke, temp, pressure[3], virial[6];
    long long rebuilds;
};
struct Cell {
    double old[3], scale[3], ratio[3], gap;
    int dims[3], rebuild, multi;
    long long step;
    U64 rng;
};
struct System {
    double *q, *v, *box, *reference, *force, *energy, *virial;
    double4 *x, *pair_table;
    int *error, *counts, *bins, *degree, *short_degree;
    unsigned *neighbors, *short_ids;
    unsigned char *types;
    Cell *cells;
    Thermo *thermo;
    Schedule *schedule;
    double radius;
    int n, capacity, dof, batches;
    U64 seed;
};
// The header-free Windows driver path passes these same buffers via ctypes.
static_assert(sizeof(System)==192 && sizeof(Cell)==120 && sizeof(Thermo)==104 &&
              sizeof(Schedule)==80, "kernel argument ABI mismatch");

#ifdef __CUDACC_RTC__
constexpr unsigned FULL = 0xffffffffu;
constexpr int GROUP = LANES;
constexpr int PER_WARP = 32 / GROUP;
constexpr int ID_BITS = 26;

constexpr double RC = 6., R0 = 2.90;
__device__ inline int species(System s, int j) {
    return __ldg(s.types+j);
}
__device__ inline double mass_of(int t) { return t ? 15.9994 : 26.981539; }
__device__ inline double inv_mass(int t) { return t ? 1./15.9994 : 1./26.981539; }

__device__ inline int atom(unsigned entry) {
    return entry & ((1u << ID_BITS)-1);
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

// Bernetti & Bussi, Eq. 5 (Euler in log volume).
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
        if (mode == 2) {
            const double *P = s.thermo[b].pressure;
            double Pint = (P[0]+P[1]+P[2])/3.;
            double mobility = p.beta * p.dt / p.tau_p;
            double thermal = KB_EV * target(p,c.step) * EV_A3_TO_BAR / (L[0]*L[1]*L[2]);
            Random r{c.rng};
            double eps = mobility*(Pint-p.pressure) + sqrt(2.*mobility*thermal)*r.normal();
            c.rng = r.counter;
            mu = exp(eps/3.);
        }
    }
    c.rebuild = init || c.multi;
    bool was_multi = c.multi;
    c.multi = 0;
    double smallest = 1.e100;
    for (int a=0; a<3; ++a) {
        c.scale[a] = mu;
        L[a] *= c.scale[a];
        if (!isfinite(L[a]) || L[a] < 4.) { fail(s,3); return; }
        if (L[a] < 2.*RC) c.multi = c.rebuild = 1;
        c.ratio[a] = init ? 1. : L[a]/c.old[a];
        smallest = fmin(smallest,c.ratio[a]);
    }
    // Any excluded pair is still at least min(ratio)*radius - 2*max_disp apart.
    c.gap = was_multi ? 0. : smallest*s.radius - RC - 1.e-10;
}

extern "C" __global__ void drift(System s, int init) {
    int b = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n || *s.error) return;
    int j = b*s.n+i;
    Cell &c = s.cells[b];
    double dt = init ? 0. : s.schedule->dt;
    double kick = .5*dt*ACCEL_CONV*inv_mass(species(s,j));
    double d2 = 0.;
    double xyz[3];
    #pragma unroll
    for (int a=0; a<3; ++a) {
        int k = 3*j+a;
        double L = s.box[3*b+a], q = s.q[k], v = s.v[k];
        if (!init) {
            v = v/c.scale[a] + kick*s.force[k];
            q = q*c.scale[a] + dt*v;
            s.v[k] = v;
        }
        if (!isfinite(q) || !isfinite(v)) { fail(s,4); return; }
        q = wrap(q,L);
        s.q[k] = q;
        xyz[a] = q;
        if (!init && !c.multi && c.gap > 0.) {
            double d = image(q-s.reference[k]*c.ratio[a],L);
            d2 += d*d;
        }
    }
    s.x[j] = make_double4(xyz[0],xyz[1],xyz[2],0.);
    if (!init && (c.gap <= 0. || 4.*d2 >= c.gap*c.gap)) atomicExch(&c.rebuild,1);
}

extern "C" __global__ void clear_bins(System s) {
    int b = blockIdx.y, i = blockIdx.x*blockDim.x+threadIdx.x;
    Cell &c = s.cells[b];
    if (!c.rebuild || *s.error) return;
    if (!i) ++s.thermo[b].rebuilds;
    if (c.multi) {
        if (!i) for (int a=0; a<3; ++a) c.old[a] = s.box[3*b+a];
        return;
    }
    if (i < s.capacity) s.counts[b*s.capacity+i] = 0;
    if (i) return;
    int *d = c.dims;
    for (int a=0; a<3; ++a) {
        c.old[a] = s.box[3*b+a];
        d[a] = max(1,int(fmin(double(s.capacity),floor(c.old[a]/s.radius))));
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
    if (i >= s.n || !c.rebuild || c.multi || *s.error) return;
    int j = b*s.n+i;
    int id = index3(b,s.capacity,c.dims,bin_coord(s,j,0,c),bin_coord(s,j,1,c),bin_coord(s,j,2,c));
    int slot = atomicAdd(s.counts+id,1);
    if (slot >= BIN_CAPACITY) { fail(s,1); return; }
    s.bins[id*BIN_CAPACITY+slot] = j;
    for (int a=0; a<3; ++a) s.reference[3*j+a] = s.q[3*j+a];
}

// Remove the scheduling dependence of atomic insertion from the pair summation.
// One CTA sorts a bin, using only warp shuffles for bins of <= 32 atoms.
extern "C" __global__ void order_bins(System s) {
    int b = blockIdx.y, t = threadIdx.x;
    const Cell &c = s.cells[b];
    if (!c.rebuild || c.multi || __syncthreads_or(*s.error != 0)) return;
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

// Tile the list by consumer warp. Each pass over a tile reads 32 consecutive IDs.
__device__ inline long long address(int i, int slot) {
    return (long long)(i/PER_WARP)*(MAX_NEIGH*PER_WARP) +
           (slot/GROUP)*32 + (i%PER_WARP)*GROUP + slot%GROUP;
}
__device__ inline int adjacent(int i, int offset, int n) {
    int x = i+offset;
    return x < 0 ? x+n : (x >= n ? x-n : x);
}

// Bits 0..25 store the global index, bit 26 the type, and bits 27..31
// an extra periodic image for cells smaller than the cutoff diameter.
__device__ inline double3 displacement(double4 x, double4 y, const double *L, int code) {
    double3 d = make_double3(image(y.x-x.x,L[0]), image(y.y-x.y,L[1]), image(y.z-x.z,L[2]));
    if (code) {
        --code;
        d.x += (code%3-1)*L[0];
        d.y += (code/3%3-1)*L[1];
        d.z += (code/9-1)*L[2];
    }
    return d;
}
__device__ inline double dot3(double3 a, double3 b) {
    return a.x*b.x+a.y*b.y+a.z*b.z;
}
__device__ inline int append(System s, int j, int k, int code, int n, bool keep) {
    unsigned mask = __ballot_sync(FULL,keep);
    int slot = n + __popc(mask & ((1u<<(threadIdx.x%32))-1));
    if (keep && slot < MAX_NEIGH)
        s.neighbors[address(j,slot)] = unsigned(k) | (unsigned(species(s,k))<<26) | (unsigned(code)<<27);
    return n + __popc(mask);
}

extern "C" __global__ void build_list(System s) {
    int b = blockIdx.y, i = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    const Cell &c = s.cells[b];
    if (i >= s.n || !c.rebuild) return;
    if (__any_sync(FULL,*s.error != 0)) return;
    int lane = threadIdx.x%32, j = b*s.n+i, n = 0;
    double4 center = s.x[j];
    if (c.multi) {
        // With L >= 4 A only the nearest and its two adjacent images
        // per axis can contribute. Recompute image codes on every step.
        for (int t=0; t<s.n; t+=32) {
            int k = t+lane<s.n ? b*s.n+t+lane : j;
            double4 pos = s.x[k];
            for (int code=0; code<27; ++code) {
                int shift = code==13 ? 0 : code+1;
                double3 d = displacement(center,pos,c.old,shift);
                n = append(s,j,k,shift,n,t+lane<s.n && (k!=j || shift) && dot3(d,d)<RC*RC);
            }
        }
    } else {
        const int *d = c.dims;
        int ix = bin_coord(s,j,0,c), iy = bin_coord(s,j,1,c), iz = bin_coord(s,j,2,c);
        // Only visit distinct bins, including one- and two-bin dimensions.
        for (int x=-1; x<min(2,d[0]-1); ++x)
        for (int y=-1; y<min(2,d[1]-1); ++y)
        for (int z=-1; z<min(2,d[2]-1); ++z) {
            int id = index3(b,s.capacity,d,adjacent(ix,x,d[0]),adjacent(iy,y,d[1]),adjacent(iz,z,d[2]));
            int count = s.counts[id];
            for (int t=0; t<count; t+=32) {
                int k = t+lane<count ? s.bins[id*BIN_CAPACITY+t+lane] : j;
                double3 dr = displacement(center,s.x[k],c.old,0);
                n = append(s,j,k,0,n,k!=j && dot3(dr,dr)<s.radius*s.radius);
            }
        }
    }
    if (!lane) {
        if (n > MAX_NEIGH) fail(s,2);
        s.degree[j] = min(n,MAX_NEIGH);
    }
}

template<int width>
__device__ inline double sum_group(double v, unsigned mask) {
    #pragma unroll
    for (int d=width/2; d; d/=2) v += __shfl_down_sync(mask,v,d,width);
    return v;
}

// Symmetric dyadic contribution, packed xx yy zz xy xz yz.
struct Accum {
    double fx, fy, fz, energy, xx, yy, zz, xy, xz, yz;
    __device__ void add(double3 d, double3 g, double weight) {
        fx += g.x; fy += g.y; fz += g.z;
        xx -= weight*d.x*g.x; yy -= weight*d.y*g.y; zz -= weight*d.z*g.z;
        xy -= weight*d.x*g.y; xz -= weight*d.x*g.z; yz -= weight*d.y*g.z;
    }
    template<int width, bool angle>
    __device__ void store(System s, int j, unsigned mask) {
        fx = sum_group<width>(fx,mask);
        fy = sum_group<width>(fy,mask);
        fz = sum_group<width>(fz,mask);
        energy = sum_group<width>(energy,mask);
        xx = sum_group<width>(xx,mask);
        yy = sum_group<width>(yy,mask);
        zz = sum_group<width>(zz,mask);
        xy = sum_group<width>(xy,mask);
        xz = sum_group<width>(xz,mask);
        yz = sum_group<width>(yz,mask);
        if (threadIdx.x%width) return;
        if (!isfinite(fx+fy+fz+energy+xx+yy+zz+xy+xz+yz)) fail(s,7);
        double *f = s.force+3*j, *w = s.virial+6*j;
        if constexpr (angle) {
            atomicAdd(f,fx); atomicAdd(f+1,fy); atomicAdd(f+2,fz);
            s.energy[j] += energy;
            w[0]+=xx; w[1]+=yy; w[2]+=zz; w[3]+=xy; w[4]+=xz; w[5]+=yz;
        } else {
            f[0]=fx; f[1]=fy; f[2]=fz;
            s.energy[j] = energy;
            w[0]=xx; w[1]=yy; w[2]=zz; w[3]=xy; w[4]=xz; w[5]=yz;
        }
    }
};

extern "C" __global__ void pairs(System s) {
    int b = blockIdx.y, i = (blockIdx.x*blockDim.x+threadIdx.x)/GROUP;
    if (__any_sync(FULL,*s.error != 0) || i>=s.n) return;
    int j = b*s.n+i, lane = threadIdx.x%GROUP, ti = species(s,j);
    unsigned mask = (FULL >> (32-GROUP)) << ((threadIdx.x%32)/GROUP*GROUP);
    double4 x = s.x[j];
    int count = s.degree[j], nshort = 0;
    Accum total{};
    for (int base=0; base<count; base+=GROUP) {
        int t = base+lane;
        unsigned entry = t<count ? __ldg(s.neighbors+address(j,t)) : unsigned(j);
        int pair = ti + ((entry>>26)&1u);
        double3 d = displacement(x,s.x[atom(entry)],s.box+3*b,entry>>27);
        double rr = dot3(d,d);
        bool short_bond = t<count && pair==1 && rr<R0*R0;
        unsigned selected = __ballot_sync(mask, short_bond) & mask;
        if (short_bond) {
            int slot = nshort + __popc(selected & ((1u<<(threadIdx.x%32))-1));
            if (slot < MAX_SHORT) s.short_ids[j*MAX_SHORT+slot] = entry;
        }
        nshort += __popc(selected);
        if (t>=count || rr>=RC*RC) continue;
        if (!(rr>=1.)) { fail(s,5); continue; }
        // One FP64 reciprocal square root supplies both r and 1/r.
        double ir = rsqrt(rr), r = rr*ir;
        constexpr int inv = 4096, bins = 5*inv;
        double u = (r-1.)*inv;
        int idx = min(int(u),bins-1);
        double h = u-idx;
        double4 c = s.pair_table[pair*bins+idx];
        total.energy += .5*(((c.w*h+c.z)*h+c.y)*h+c.x);
        double g = ((3.*c.w*h+2.*c.z)*h+c.y)*(inv*ir);
        total.add(d,make_double3(g*d.x,g*d.y,g*d.z),.5);
    }
    if (!lane) {
        if (nshort>MAX_SHORT) fail(s,6);
        s.short_degree[j] = min(nshort,MAX_SHORT);
    }
    total.store<GROUP,false>(s,j,mask);
}

struct Bond {
    double3 d;
    double inv, radial, envelope;
    int neighbor;
};

// Eight lanes per center. Cache the radial factors once per bond. For an
// unordered pair (j,k), lane j differentiates only its own leg, lane k
// the other. The two half energies sum to V3. Scatter once per neighbor.
extern "C" __global__ void angles(System s) {
    constexpr int width = 8;
    __shared__ Bond cache[128/width][MAX_SHORT];
    int b = blockIdx.y, i = (blockIdx.x*blockDim.x+threadIdx.x)/width;
    if (__any_sync(FULL,*s.error != 0) || i>=s.n) return;
    int j = b*s.n+i, lane = threadIdx.x%width, count = s.short_degree[j];
    if (count < 2) return;
    unsigned mask = 255u << ((threadIdx.x%32)/width*width);
    Bond *bonds = cache[threadIdx.x/width];
    double4 x = s.x[j];
    for (int t=lane; t<count; t+=width) {
        unsigned entry = s.short_ids[j*MAX_SHORT+t];
        double3 d = displacement(x,s.x[atom(entry)],s.box+3*b,entry>>27);
        double r = sqrt(dot3(d,d));
        // sqrt can round up to R0. Below this gap exp(h) is already zero.
        double h = 1./fmin(r-R0,-1.e-8);
        bonds[t] = {d,1./r,h*h,exp(h),atom(entry)};
    }
    __syncwarp(mask);
    int ti = species(s,j);
    double B = ti ? 8.1149 : 12.4844, cos0 = ti ? -.33331 : 0.;
    Accum total{};
    for (int t=lane; t<count; t+=width) {
        Bond a = bonds[t];
        double3 g = {};
        for (int k=0; k<count; ++k) {
            if (k==t) continue;
            Bond other = bonds[k];
            double ir = a.inv*other.inv;
            double cos = dot3(a.d,other.d)*ir;
            double delta = cos-cos0;
            double inv = 1./(1.+10.*delta*delta);
            double pref = B*a.envelope*other.envelope*inv*delta;
            double e = pref*delta, angular = 2.*pref*inv;
            double along = -(e*a.radial + angular*cos*a.inv)*a.inv;
            double cross = angular*ir;
            g.x += along*a.d.x + cross*other.d.x;
            g.y += along*a.d.y + cross*other.d.y;
            g.z += along*a.d.z + cross*other.d.z;
            total.energy += .5*e;
        }
        double *f = s.force+3*a.neighbor;
        atomicAdd(f,-g.x); atomicAdd(f+1,-g.y); atomicAdd(f+2,-g.z);
        total.add(a.d,g,1.);
    }
    total.store<width,true>(s,j,mask);
}

__device__ inline double warp_sum(double v) {
    #pragma unroll
    for (int d=16; d; d/=2) v += __shfl_down_sync(FULL,v,d);
    return v;
}
// One 256-thread reduction per replica. Keep all ten sums in double.
extern "C" __global__ void finish(System s, int init) {
    int b = blockIdx.x, t = threadIdx.x;
    if (__syncthreads_or(*s.error != 0)) return;
    __shared__ double partial[10][8], scale;
    double value[10] = {};
    double half_dt = init ? 0. : .5*s.schedule->dt*ACCEL_CONV;
    for (int i=t; i<s.n; i+=256) {
        int j = b*s.n+i;
        int type = species(s,j);
        double mass = mass_of(type), kick = half_dt*inv_mass(type);
        value[0] += s.energy[j];
        #pragma unroll
        for (int a=0; a<3; ++a) {
            int k = 3*j+a;
            double v = s.v[k] + kick*s.force[k];
            s.v[k] = v;
            value[1+a] += s.virial[6*j+a];
            value[7+a] += s.virial[6*j+3+a];
            value[4+a] += mass*v*v;
        }
    }
    #pragma unroll
    for (int a=0; a<10; ++a) {
        double v = warp_sum(value[a]);
        if (t%32 == 0) partial[a][t/32] = v;
    }
    __syncthreads();
    if (t < 32) {
        #pragma unroll
        for (int a=0; a<10; ++a) value[a] = warp_sum(t < 8 ? partial[a][t] : 0.);
    }
    bool bath = !init && s.schedule->mode != 0;
    if (!t) {
        double ke = .5*(1./ACCEL_CONV)*(value[4]+value[5]+value[6]);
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
            out.virial[3+a] = value[7+a];
            double twice_k = (1./ACCEL_CONV)*value[4+a]*alpha*alpha;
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
