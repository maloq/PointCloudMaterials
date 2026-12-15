// GPL-2.0-or-later. Shared POD layout for the driver and NVRTC.
constexpr int MAX_NEIGH = 96, BIN_CAPACITY = 64, SHORT_MAX = 32;
constexpr double ACCEL_CONV = 9648.533215665327, KB_EV = 8.617333262145179e-5;
constexpr double EV_A3_TO_BAR = 1602176.634;
using U64 = unsigned long long;
enum Phase { STEP, INITIAL, NVE_FIRST, NVE_INNER };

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
    int dims[3], rebuild;
    long long step;
    U64 rng;
};
struct System {
    double *q, *v, *box, *reference, *force, *energy, *virial;
    int *error, *counts, *bins, *degree, *neighbors;
    Cell *cells;
    Thermo *thermo;
    Schedule *schedule;
    double cutoff, radius;
    int n, capacity, dof, batches;
    U64 seed;
};

#ifdef __CUDACC_RTC__
constexpr unsigned FULL = 0xffffffffu;
constexpr int GROUP = 8, THREADS = 64;
constexpr double MASS = 12.011;
// Named potential constants come from the Python parameter set at compilation.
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
        if (!isfinite(L[a]) || L[a] < 2.*s.cutoff) { fail(s,3); return; }
        c.ratio[a] = init ? 1. : L[a]/c.old[a];
        smallest = fmin(smallest,c.ratio[a]);
    }
    // Any excluded pair is still at least min(ratio)*radius - 2*max_disp apart.
    c.gap = smallest*s.radius - s.cutoff - 0x1p-46*fmax(L[0],fmax(L[1],L[2]));
}

extern "C" __global__ void drift(System s, int phase) {
    int b = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.n || *s.error) return;
    int j = b*s.n+i;
    Cell &c = s.cells[b];
    bool init = phase == INITIAL;
    double dt = init ? 0. : s.schedule->dt;
    // Inside an NVE block two adjacent half kicks share the same force.
    double kick = (phase == NVE_INNER ? 1. : .5)*dt*ACCEL_CONV/MASS;
    double d2 = 0.;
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
        s.force[k] = 0.;  // next kernel scatters bond gradients
        if (!init) {
            double d = image(q-s.reference[k]*c.ratio[a],L);
            d2 += d*d;
        }
    }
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
    if (i >= s.n || !c.rebuild || *s.error) return;
    int j = b*s.n+i;
    int id = index3(b,s.capacity,c.dims,bin_coord(s,j,0,c),bin_coord(s,j,1,c),bin_coord(s,j,2,c));
    int slot = atomicAdd(s.counts+id,1);
    if (slot >= BIN_CAPACITY) { fail(s,1); return; }
    s.bins[(long long)id*BIN_CAPACITY+slot] = j;
    for (int a=0; a<3; ++a) s.reference[3*j+a] = s.q[3*j+a];
}

// Eight adjacent lanes cooperate on a center. Interleave four lists per
// warp, including the tail of a partial batch.
__device__ inline long long address(int i, int t) {
    return (long long)(i/4)*(4*MAX_NEIGH) + 32*(t/GROUP) + GROUP*(i%4) + t%GROUP;
}
__device__ inline double3 displacement(System s, int i, int j, int b) {
    const double *x = s.q+3*i, *y = s.q+3*j, *L = s.box+3*b;
    return make_double3(image(y[0]-x[0], L[0]), image(y[1]-x[1], L[1]),
                        image(y[2]-x[2], L[2]));
}
__device__ inline double dot3(double3 x, double3 y) {
    return x.x*y.x+x.y*y.y+x.z*y.z;
}
__device__ inline int adjacent(int i, int offset, int n) {
    int x = i+offset;
    return x < 0 ? x+n : (x >= n ? x-n : x);
}
__device__ inline unsigned group_mask() {
    return 0xffu << (threadIdx.x & 24);
}

extern "C" __global__ void build_list(System s) {
    int b = blockIdx.y, local = (blockIdx.x*blockDim.x+threadIdx.x)/GROUP;
    const Cell &c = s.cells[b];
    if (local >= s.n || !c.rebuild) return;
    unsigned mask = group_mask();
    if (__any_sync(mask,*s.error != 0)) return;
    int lane = threadIdx.x%GROUP, i = b*s.n+local;
    const int *d = c.dims;
    int ix = bin_coord(s,i,0,c), iy = bin_coord(s,i,1,c), iz = bin_coord(s,i,2,c);
    int n = 0;
    // Visit each periodic bin once, even with one or two bins per axis.
    for (int x=-1; x<min(2,d[0]-1); ++x)
    for (int y=-1; y<min(2,d[1]-1); ++y)
    for (int z=-1; z<min(2,d[2]-1); ++z) {
        int id = index3(b,s.capacity,d,adjacent(ix,x,d[0]),adjacent(iy,y,d[1]),adjacent(iz,z,d[2]));
        int count = s.counts[id];
        for (int t=0; t<count; t+=GROUP) {
            int j = t+lane<count ? s.bins[(long long)id*BIN_CAPACITY+t+lane] : i;
            double3 v = displacement(s,i,j,b);
            bool keep = j != i && dot3(v,v) < s.radius*s.radius;
            unsigned hits = __ballot_sync(mask,keep) & mask;
            int slot = n + __popc(hits & ((1u<<(threadIdx.x%32))-1));
            if (keep && slot < MAX_NEIGH) s.neighbors[address(i,slot)] = j;
            n += __popc(hits);
        }
    }
    if (!lane) {
        if (n > MAX_NEIGH) fail(s,2);
        s.degree[i] = min(n,MAX_NEIGH);
    }
}

// Store only in-cutoff bonds in shared memory, no per-triplet allocations.
// In the k loop each group broadcasts one neighbor. Padding keeps the
// four centers in a warp from broadcasting through the same shared banks.
constexpr int STRIDE = SHORT_MAX + 1, SLOTS = (THREADS/GROUP)*STRIDE;
struct ShortList {
    int id[SLOTS];
    double x[SLOTS], y[SLOTS], z[SLOTS], r[SLOTS], fc[SLOTS], df[SLOTS];
    double weight[SLOTS], radial[SLOTS];
};
__device__ inline double group_sum(double v, unsigned mask) {
    #pragma unroll
    for (int d=GROUP/2; d; d/=2) v += __shfl_down_sync(mask,v,d,GROUP);
    return v;
}

extern "C" __global__ void forces(System s) {
    __shared__ ShortList short_nbr;
    ShortList &a = short_nbr;
    int b = blockIdx.y, local = (blockIdx.x*blockDim.x+threadIdx.x)/GROUP;
    if (local >= s.n) return;
    unsigned mask = group_mask();
    if (__any_sync(mask,*s.error != 0)) return;
    int lane = threadIdx.x%GROUP, i = b*s.n+local;
    int first = threadIdx.x/GROUP*STRIDE, end = first;
    constexpr double freq = 0.78539816339744830962/P_D;
    for (int t=0; t<s.degree[i]; t+=GROUP) {
        int j = t+lane<s.degree[i] ? s.neighbors[address(i,t+lane)] : i;
        double3 v = displacement(s,i,j,b);
        double rr = dot3(v,v);
        bool keep = j != i && rr < s.cutoff*s.cutoff;
        unsigned hits = __ballot_sync(mask,keep) & mask;
        int pos = end + __popc(hits & ((1u<<(threadIdx.x%32))-1));
        end += __popc(hits);
        if (end > first+SHORT_MAX) { if (!lane) fail(s,6); return; }
        if (!keep) continue;
        if (!(rr > 0.)) fail(s,5);
        double r = sqrt(rr), inv = 1./r, fc = 1., df = 0.;
        if (r > P_R-P_D) {
            double sn, cs;
            sincos(freq*(s.cutoff-r), &sn, &cs);
            fc = sn*sn;
            df = -2.*freq*sn*cs;
        }
        a.id[pos] = j;
        a.x[pos] = v.x*inv; a.y[pos] = v.y*inv; a.z[pos] = v.z*inv;
        a.r[pos] = r; a.fc[pos] = fc; a.df[pos] = df;
    }
    __syncwarp(mask);
    constexpr double cc = P_C*P_C, dd = P_DANG*P_DANG;
    double energy = 0.;
    for (int j=first+lane; j<end; j+=GROUP) {
        double x=a.x[j], y=a.y[j], z=a.z[j], r=a.r[j], zeta=0.;
        for (int k=first; k<end; ++k) {
            if (k == j) continue;
            double u = x*a.x[k]+y*a.y[k]+z*a.z[k]-P_H;
            zeta += a.fc[k]*(1. + (cc/dd)*(u*u)/(dd+u*u));
        }
        zeta *= P_GAMMA;
        double fr = P_A*exp(-P_L1*r), fa = -P_B*exp(-P_L2*r);
        double p = P_N == 1. ? zeta : pow(P_BETA*zeta,P_N);
        double bond = P_N == 1. ? 1./sqrt(1.+p) : pow(1.+p,-.5/P_N);
        double db = zeta > 0. ? -.5*bond*p/((1.+p)*zeta) : 0.;
        double pair = fr + bond*fa;
        energy += .5*a.fc[j]*pair;
        a.radial[j] = .5*(a.df[j]*pair - a.fc[j]*(P_L1*fr+P_L2*bond*fa));
        a.weight[j] = .5*a.fc[j]*fa*db*P_GAMMA;
    }
    __syncwarp(mask);

    // G_j = dE_i/dx_ij. For lambda3=0 the angle is symmetric, so combine
    // both ordered triplets (j,k) and (k,j) before scattering any forces.
    double gx=0., gy=0., gz=0., xx=0., yy=0., zz=0., xy=0., xz=0., yz=0.;
    for (int j=first+lane; j<end; j+=GROUP) {
        double x=a.x[j], y=a.y[j], z=a.z[j], r=a.r[j];
        double w=a.weight[j], fc=a.fc[j], df=a.df[j], dr=a.radial[j];
        double ax=0., ay=0., az=0.;
        for (int k=first; k<end; ++k) {
            if (j == k) continue;
            double cx=a.x[k], cy=a.y[k], cz=a.z[k], wk=a.weight[k];
            double cosine = x*cx+y*cy+z*cz, u=cosine-P_H, inv=1./(dd+u*u);
            double dg = (2.*cc)*u*inv*inv;
            dr += df*wk*(1.+(cc/dd)*u*u*inv);
            double dc = dg*(w*a.fc[k]+wk*fc);
            ax += dc*(cx-cosine*x);
            ay += dc*(cy-cosine*y);
            az += dc*(cz-cosine*z);
        }
        double ir = 1./r;
        double fx=dr*x+ax*ir, fy=dr*y+ay*ir, fz=dr*z+az*ir;
        double *dst = s.force+3*a.id[j];
        atomicAdd(dst,-fx); atomicAdd(dst+1,-fy); atomicAdd(dst+2,-fz);
        gx += fx; gy += fy; gz += fz;
        // W = -sum x_ij (outer) G_j. Symmetrize roundoff in the shear.
        xx -= r*x*fx; yy -= r*y*fy; zz -= r*z*fz;
        xy -= .5*r*(x*fy+y*fx); xz -= .5*r*(x*fz+z*fx); yz -= .5*r*(y*fz+z*fy);
    }
    gx=group_sum(gx,mask); gy=group_sum(gy,mask); gz=group_sum(gz,mask);
    energy=group_sum(energy,mask);
    xx=group_sum(xx,mask); yy=group_sum(yy,mask); zz=group_sum(zz,mask);
    xy=group_sum(xy,mask); xz=group_sum(xz,mask); yz=group_sum(yz,mask);
    if (lane) return;
    if (!isfinite(gx+gy+gz+energy+xx+yy+zz+xy+xz+yz)) fail(s,7);
    double *dst = s.force+3*i, *W = s.virial+6*i;
    atomicAdd(dst,gx); atomicAdd(dst+1,gy); atomicAdd(dst+2,gz);
    s.energy[i] = energy;
    W[0]=xx; W[1]=yy; W[2]=zz; W[3]=xy; W[4]=xz; W[5]=yz;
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
    double kick = init ? 0. : .5*s.schedule->dt*ACCEL_CONV/MASS;
    for (int i=t; i<s.n; i+=256) {
        int j = b*s.n+i;
        value[0] += s.energy[j];
        #pragma unroll
        for (int a=0; a<6; ++a) value[1+a] += s.virial[6*j+a];
        #pragma unroll
        for (int a=0; a<3; ++a) {
            int k = 3*j+a;
            double v = s.v[k] + kick*s.force[k];
            s.v[k] = v;
            value[7+a] += v*v;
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
        double ke = .5*MASS/ACCEL_CONV*(value[7]+value[8]+value[9]);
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
        for (int a=0; a<6; ++a) out.virial[a] = value[1+a];
        for (int a=0; a<3; ++a) {
            double twice_k = MASS/ACCEL_CONV*value[7+a]*alpha*alpha;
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
