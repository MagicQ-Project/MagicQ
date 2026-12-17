// Exact paired XOR FWHT. All accumulations are double precision.
// One block transforms a tile of one XOR row. For x != 0 the pivot
// is the highest set bit of x. Conjugate pairs differ on this bit.
// OMITTING the pivot in z gives the same Pauli weight for both parities.
// A separate histogram for each group of lanes reduces collisions for
// highly concentrated weights. The weight kernel uses shared memory.
// The optional support kernel uses striped global bins instead.
#define STRIPES ((LENGTH >= 512 && !SCALAR && (FINAL || TILES == 1)) ? 16 : 1)
using U = unsigned;
using Index = unsigned long long;

__device__ __forceinline__ double2 plus2(double2 a, double2 b) {
    return make_double2(a.x+b.x, a.y+b.y);
}
__device__ __forceinline__ double2 diff2(double2 a, double2 b) {
    return make_double2(a.x-b.x, a.y-b.y);
}

__device__ __forceinline__ double2 read_pair(const double2 *in, U d, U x, U y) {
    const U mask = x ? (1u << (31-__clz(x))) : d/2;
    const U a = (y & (mask-1)) | ((y & ~(mask-1)) << 1);
    const U b = a ^ (x ? x : mask);
#if MIXED
    if (x) return in[Index(a)*d+b];
    return make_double2(in[Index(a)*d+a].x, in[Index(b)*d+b].x);
#else
    const double2 l=in[a], r=in[b];
    if (x) return make_double2(l.x*r.x+l.y*r.y, l.y*r.x-l.x*r.y);
    return make_double2(l.x*l.x+l.y*l.y, r.x*r.x+r.y*r.y);
#endif
}

__device__ __forceinline__ void add_bin(double *bins, U w, double second, double fourth) {
    const U lane = threadIdx.x % STRIPES;
    atomicAdd(bins + w*STRIPES + lane, second);
    atomicAdd(bins + (BINS+w)*STRIPES + lane, fourth);
}
__device__ __forceinline__ void emit(double *bins, U x, U z, double2 pair) {
    if (x) {
        const U mask=1u << (31-__clz(x));
        const U w=1+__popc((x^mask)|z);
        const double a=4*pair.x*pair.x, b=4*pair.y*pair.y;
        add_bin(bins,w,a+b,a*a+b*b);
    } else {
        const double s=pair.x+pair.y, t=pair.x-pair.y;
        const U w=__popc(z);
        add_bin(bins,w,s*s,s*s*s*s);
        add_bin(bins,w+1,t*t,t*t*t*t);
    }
}

#if SUPPORT_STRIPES
// The compressed Walsh index skips the pivot of x. Both parities
// therefore feed one full support mask, except for the diagonal row.
__device__ __forceinline__ void emit_support(double *out, U x, U z, double2 pair) {
    const U stripe = (x ^ (x >> 6) ^ z) & (SUPPORT_STRIPES - 1);
    double *base = out + Index(stripe) * (2*D);
    if (x) {
        const U low = (1u << (31-__clz(x))) - 1u;
        const U mask = x | (z & low) | ((z & ~low) << 1);
        const double a = 4*pair.x*pair.x, b = 4*pair.y*pair.y;
        atomicAdd(base+mask, a+b);
        atomicAdd(base+D+mask, a*a+b*b);
    } else {
        // The missing bit is the most significant bit for x=0.
        const double a = pair.x+pair.y, b = pair.x-pair.y;
        const U mask = z+D/2;
        atomicAdd(base+z, a*a);
        atomicAdd(base+D+z, a*a*a*a);
        atomicAdd(base+mask, b*b);
        atomicAdd(base+D+mask, b*b*b*b);
    }
}
#endif

// Warp butterflies are register-only. Higher stages exchange pairs via
// shared memory. For long rows the second pass has STRIDE consecutive
// columns per tile, so reads and writes stay coalesced.
extern "C" __global__ void paired(const double2 *in, double2 *scratch,
                                  double *out, Index row_offset) {
    const U t=threadIdx.x;
    const U block=blockIdx.x;
    const U tile=block%TILES;
    const Index row=row_offset+block/TILES;
    const U x=row%D;
    __shared__ double2 v[LENGTH];
#if !SUPPORT_STRIPES
    __shared__ double hist[2*BINS*STRIPES];
    for (U i=t; i<2*BINS*STRIPES; i+=THREADS) hist[i]=0;
#endif
#if FINAL
    const U column=tile*STRIDE;
#endif
    // Walsh stages along distinct bits commute. Each lane owns up to
    // eight values, so high-bit butterflies need no shared-memory trips.
    constexpr U R = LENGTH < THREADS ? 1 : LENGTH / THREADS;
    double2 reg[R];
    if (t < LENGTH) {
        #pragma unroll
        for (U k=0; k<R; ++k) {
            U i=t+k*THREADS;
#if FINAL
            double2 a=scratch[Index(block/TILES)*(D/2)+(i/STRIDE)*TILE_SIZE+column+i%STRIDE];
#else
            const double2 *base=in+(row/D)*D*(MIXED ? D : 1);
            double2 a=read_pair(base,D,x,tile*LENGTH+i);
#endif
            constexpr U lanes = LENGTH < 32 ? LENGTH : 32;
            constexpr U active = 0xffffffffu >> (32-lanes);
            #pragma unroll
            for (U h=(FINAL ? STRIDE : 1); h<lanes; h*=2) {
                double2 other=make_double2(__shfl_xor_sync(active,a.x,h),
                                           __shfl_xor_sync(active,a.y,h));
                a=(i&h) ? diff2(other,a) : plus2(a,other);
            }
            reg[k]=a;
        }
        #pragma unroll
        for (U h=1; h<R; h*=2) {
            #pragma unroll
            for (U k=0; k<R; ++k) {
                if (k&h) continue;
                double2 a=reg[k], b=reg[k+h];
                reg[k]=plus2(a,b);
                reg[k+h]=diff2(a,b);
            }
        }
        #pragma unroll
        for (U k=0; k<R; ++k) v[t+k*THREADS]=reg[k];
    }
    __syncthreads();
    for (U h=(FINAL && STRIDE>32 ? STRIDE : 32); h<LENGTH && h<THREADS; h*=2) {
        for (U i=t; i<LENGTH/2; i+=THREADS) {
            U a=i+(i&~(h-1)), b=a+h;
            const double2 l=v[a], r=v[b];
            v[a]=plus2(l,r);
            v[b]=diff2(l,r);
        }
        __syncthreads();
    }
#if SUPPORT_STRIPES && (FINAL || TILES == 1)
    for (U i=t; i<LENGTH; i+=THREADS) {
#if FINAL
        const U z = (i/STRIDE)*TILE_SIZE + column + i%STRIDE;
#else
        const U z = i;
#endif
        emit_support(out,x,z,v[i]);
    }
#elif SCALAR && (FINAL || TILES == 1)
    // The scalar path never forms histograms. Pairwise register reduction
    // leaves a single partial sum per warp for the first warp to combine.
    __shared__ double sums[THREADS/32];
    double total=0;
    for (U i=t; i<LENGTH; i+=THREADS) {
        const double2 r=v[i];
        double a=x ? 2*r.x : r.x+r.y;
        double b=x ? 2*r.y : r.x-r.y;
        a*=a;
        b*=b;
        total+=a*a+b*b;
    }
    for (int h=16; h; h>>=1)
        total+=__shfl_down_sync(0xffffffff,total,h);
    if ((t&31)==0) sums[t/32]=total;
    __syncthreads();
    if (t<32) {
        total=t<THREADS/32 ? sums[t] : 0;
        for (int h=16; h; h>>=1)
            total+=__shfl_down_sync(0xffffffff,total,h);
        if (!t) out[block]=total;
    }
#else
    for (U i=t; i<LENGTH; i+=THREADS) {
#if FINAL
        const U z=(i/STRIDE)*TILE_SIZE+column+i%STRIDE;
        emit(hist,x,z,v[i]);
#elif TILES == 1
        emit(hist,x,i,v[i]);
#else
        scratch[Index(block)*LENGTH+i]=v[i];
#endif
    }
#if FINAL || TILES == 1
    __syncthreads();
    if (t<2*BINS) {
        double total=0;
        #pragma unroll
        for (U lane=0; lane<STRIPES; ++lane) total+=hist[t*STRIPES+lane];
        out[Index(block)*2*BINS+t]=total;
    }
#endif
#endif
}
