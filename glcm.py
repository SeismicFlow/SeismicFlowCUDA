# -*- coding: utf-8 -*-
"""
glcm.py
-------
GPU GLCM seismic texture attributes (dual-channel, RMS-weighted formulation of
Yenugu et al., 2010).

Key observation used by both kernels
------------------------------------
For a voxel (t, i, x) the co-occurrence matrix is the RMS-weighted sum of the
per-slice co-occurrence counts of the 2*V+1 time slices in its window:

        C[a,b] = sum_k  rms_k * n_k[a,b]

The quantisation and pair counts n_k of slice k depend only on (k, i, x), not on
the output time t.  Each slice is therefore shared by 2*V+1 output voxels of the
same trace.  Both kernels march down the trace and process every slice once.

glcm_linear  (contrast, dissimilarity, homogeneity) -- one thread per trace
    Linear statistics reduce per slice to two numbers, A_k = rms_k * S_k and
    B_k = rms_k * N_k, where S_k is the sum of the metric over the N_k pairs of
    the slice.  The thread quantises its (2R+1)^2 lateral patch once (values kept
    in registers), accumulates S_k exactly (integer-valued for contrast and
    dissimilarity), and keeps A_k, B_k of the last 2V+1 slices in a register
    ring.  The time slice and its lateral halo are staged in shared memory.

glcm_nonlinear  (energy, entropy) -- one warp per trace
    The full distribution is needed.  The upper triangle of the co-occurrence
    matrix (N(N+1)/2 bins) is held in shared memory as 32-bit integers in which
    each of the 2V+1 window slices owns a 10-bit integer count field.  Filling a
    slice is one native integer shared-memory atomicAdd per pair; moving the
    window down one sample clears one field and fills one new slice.  The
    reduction weights the integer counts by the slice RMS values.
"""

import math

import cupy as cp
import numpy as np
from cupy.cuda import cufft

VALID = ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'entropy']
_MAX_LAT_R = 4
_MAX_VERT_R = 1
_TX, _TY = 32, 8           # glcm_linear block: traces per block (crossline x inline)
_WARPS_NL = 4              # glcm_nonlinear: warps (traces) per block

# --------------------------------------------------------------------------
# Common device code
# --------------------------------------------------------------------------
_COMMON = r"""
#define EPS 1.0e-10f
__device__ __forceinline__ float quantf(float v, float inv, float Lf) {
    /* identical arithmetic to the CPU reference: clamp(v*inv, -L, L) + L + 0.5, truncated */
    float s = __fmul_rn(v, inv);
    s = fminf(fmaxf(s, -Lf), Lf);
    return truncf(__fadd_rn(__fadd_rn(s, Lf), 0.5f));
}
__device__ __forceinline__ float slice_rms(float rms2, int n) {
    return __fsqrt_rn(__fdiv_rn(rms2, __fadd_rn((float)n, EPS)));
}
__device__ __forceinline__ float quant_scale(float levels, float clip, float rms) {
    return __fdiv_rn(levels, __fadd_rn(__fmul_rn(clip, rms), EPS));
}
"""

# --------------------------------------------------------------------------
# Kernel 1: contrast / dissimilarity / homogeneity
# --------------------------------------------------------------------------
_KERNEL_LINEAR = _COMMON + r"""
#define TX 32
#define TY 8
#define P  (2*R+1)
#define SW (TX + 2*R)
#define SH (TY + 2*R)
#define WV (2*V+1)

/* accumulate the metric of one pair into S.  MF: 0 contrast, 1 dissimilarity, 2 homogeneity.
   Grey levels are small integers held in float, so for contrast and dissimilarity every product
   and partial sum is an exact integer (< 2^24): the FMA form is bit-identical to mul + add.
   For homogeneity, the approximate reciprocal refined by one Newton step was verified
   exhaustively to equal the IEEE quotient 1/(1+d^2) for every possible d. */
__device__ __forceinline__ float pair_acc(float S, float a, float b) {
    const float d = __fsub_rn(a, b);
#if MF == 0
    return __fmaf_rn(d, d, S);
#elif MF == 1
    return __fadd_rn(S, fabsf(d));
#else
    const float x = __fmaf_rn(d, d, 1.0f);                   /* exact */
    float r0; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(x));
    const float r = __fmaf_rn(r0, __fmaf_rn(-x, r0, 1.0f), r0);
    return __fadd_rn(S, r);
#endif
}

/* per-slice contribution (A = rms*S, B = rms*N) of one channel at (i, x).
   CHECK = false is the fast path for tiles whose patches all lie inside the volume. */
template <bool CHECK>
__device__ __forceinline__ void slice_contrib(const float (*s)[SW + 1], int ly, int lx,
        int i, int x, int ni, int nx, float Lf, float cs, float& A, float& B)
{
    const int ia = CHECK ? max(i - R, 0) : i - R, ib = CHECK ? min(i + R + 1, ni) : i + R + 1;
    const int xa = CHECK ? max(x - R, 0) : x - R, xb = CHECK ? min(x + R + 1, nx) : x + R + 1;
    const int np = CHECK ? (ib - ia) * (xb - xa) : P * P;
    A = 0.f; B = 0.f;

    /* RMS: independent sequential sums along each patch row, then the rows in order */
    float rowsum[P];
    #pragma unroll
    for (int r = 0; r < P; ++r) {
        rowsum[r] = 0.f;
        #pragma unroll
        for (int c = 0; c < P; ++c) {
            const int gi = i - R + r, gx = x - R + c;
            if (!CHECK || (gi >= ia && gi < ib && gx >= xa && gx < xb)) {
                const float v = s[ly + r][lx + c];
                rowsum[r] = __fmaf_rn(v, v, rowsum[r]);
            }
        }
    }
    float rms2 = 0.f;
    #pragma unroll
    for (int r = 0; r < P; ++r) {
        const int gi = i - R + r;
        if (!CHECK || (gi >= ia && gi < ib)) rms2 = __fadd_rn(rms2, rowsum[r]);
    }
    const float rms = slice_rms(rms2, np);
    if (!(rms > EPS)) return;
    const float inv = quant_scale(Lf, cs, rms);

    /* rows of quantised levels are produced just before first use (row r + O while row r is
       processed), so only O + 1 rows are live in registers at any time */
    float q[P][P];
    #pragma unroll
    for (int r = 0; r < O && r < P; ++r)
        #pragma unroll
        for (int c = 0; c < P; ++c) q[r][c] = quantf(s[ly + r][lx + c], inv, Lf);

    /* one accumulator per direction (0, 90, 45, 135 degrees), each in row-major element order,
       combined as ((S0 + S1) + S2) + S3: four independent dependency chains */
    float S0 = 0.f, S1 = 0.f, S2 = 0.f, S3 = 0.f; int N = 0;
    #pragma unroll
    for (int r = 0; r < P; ++r) {
        if (r + O < P) {
            #pragma unroll
            for (int c = 0; c < P; ++c) q[r + O][c] = quantf(s[ly + r + O][lx + c], inv, Lf);
        }
        #pragma unroll
        for (int c = 0; c < P; ++c) {
            const int gi = i - R + r, gx = x - R + c;
            if (CHECK && (gi < ia || gi >= ib || gx < xa || gx >= xb)) continue;
            if (r + O < P && (!CHECK || gi + O < ib))                                { S0 = pair_acc(S0, q[r][c], q[r+O][c]);   ++N; }
            if (c + O < P && (!CHECK || gx + O < xb))                                { S1 = pair_acc(S1, q[r][c], q[r][c+O]);   ++N; }
            if (r + O < P && c + O < P && (!CHECK || (gi + O < ib && gx + O < xb)))  { S2 = pair_acc(S2, q[r][c], q[r+O][c+O]); ++N; }
            if (r + O < P && c - O >= 0 && (!CHECK || (gi + O < ib && gx - O >= xa))){ S3 = pair_acc(S3, q[r][c], q[r+O][c-O]); ++N; }
        }
    }
    const float S = __fadd_rn(__fadd_rn(__fadd_rn(S0, S1), S2), S3);
    A = __fmul_rn(rms, S);
    B = __fmul_rn(rms, (float)N);
}

extern "C" __global__ void __launch_bounds__(TX*TY, 2)
glcm_linear(const float* __restrict__ amp, const float* __restrict__ hil, float* __restrict__ out,
            int nt, int ni, int nx, float Lf, float cs, int t_chunk)
{
    __shared__ float sa[SH][SW + 1];
    __shared__ float sh[SH][SW + 1];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x = blockIdx.x * TX + tx, i = blockIdx.y * TY + ty;
    const int ta = blockIdx.z * t_chunk, tb = min(ta + t_chunk, nt);
    const size_t plane = (size_t)ni * nx;
    const bool active = (x < nx) && (i < ni);
    /* block-uniform: every patch of the tile lies inside the volume */
    const int by = (int)blockIdx.y * TY, bx = (int)blockIdx.x * TX;
    const bool interior = (by - R >= 0) && (by + TY - 1 + R < ni) && (bx - R >= 0) && (bx + TX - 1 + R < nx);

    float Aa[WV], Ba[WV], Ah[WV], Bh[WV];
    #pragma unroll
    for (int w = 0; w < WV; ++w) { Aa[w] = Ba[w] = Ah[w] = Bh[w] = 0.f; }

    for (int k = max(ta - V, 0); k < min(tb + V, nt); ++k) {
        /* stage slice k of both channels (zero outside the volume; those samples are masked) */
        for (int idx = ty * TX + tx; idx < SW * SH; idx += TX * TY) {
            const int ly = idx / SW, lx = idx - ly * SW;
            const int gi = blockIdx.y * TY - R + ly, gx = blockIdx.x * TX - R + lx;
            float va = 0.f, vh = 0.f;
            if (gi >= 0 && gi < ni && gx >= 0 && gx < nx) {
                const size_t o = (size_t)k * plane + (size_t)gi * nx + gx;
                va = __ldg(amp + o); vh = __ldg(hil + o);
            }
            sa[ly][lx] = va; sh[ly][lx] = vh;
        }
        __syncthreads();

        #pragma unroll
        for (int w = 0; w < WV - 1; ++w) { Aa[w] = Aa[w+1]; Ba[w] = Ba[w+1]; Ah[w] = Ah[w+1]; Bh[w] = Bh[w+1]; }
        if (interior) {
            slice_contrib<false>(sa, ty, tx, i, x, ni, nx, Lf, cs, Aa[WV-1], Ba[WV-1]);
            slice_contrib<false>(sh, ty, tx, i, x, ni, nx, Lf, cs, Ah[WV-1], Bh[WV-1]);
        } else if (active) {
            slice_contrib<true>(sa, ty, tx, i, x, ni, nx, Lf, cs, Aa[WV-1], Ba[WV-1]);
            slice_contrib<true>(sh, ty, tx, i, x, ni, nx, Lf, cs, Ah[WV-1], Bh[WV-1]);
        }
        __syncthreads();

        /* output t = k - V once its window [t-V, t+V] (clipped to the volume) is complete */
        const int t = (k == nt - 1) ? -1 : k - V;      /* last slice handled below */
        #pragma unroll
        for (int pass = 0; pass <= V; ++pass) {
            /* at the last slice, flush the remaining V outputs whose windows are clipped */
            int tt;
            if (k < nt - 1) { if (pass > 0) break; tt = t; }
            else            { tt = nt - 1 - V + pass; }
            if (!active || tt < ta || tt >= tb || tt < 0) continue;
            float na = 0.f, da = 0.f, nh = 0.f, dh = 0.f;
            #pragma unroll
            for (int w = 0; w < WV; ++w) {
                const int kk = k - (WV - 1) + w;            /* slice held in ring slot w */
                if (kk < tt - V || kk > tt + V || kk < 0) continue;
                na = __fadd_rn(na, Aa[w]); da = __fadd_rn(da, Ba[w]);
                nh = __fadd_rn(nh, Ah[w]); dh = __fadd_rn(dh, Bh[w]);
            }
            const float ra = (da > 0.f) ? __fdiv_rn(na, da) : 0.f;
            const float rh = (dh > 0.f) ? __fdiv_rn(nh, dh) : 0.f;
            float res = __fadd_rn(ra, rh);
#if MF == 2
            if (!(da > 0.f) && !(dh > 0.f)) res = 1.0f;
#endif
            out[(size_t)tt * plane + (size_t)i * nx + x] = res;
        }
    }
}
"""

# --------------------------------------------------------------------------
# Kernel 2: energy / entropy
# --------------------------------------------------------------------------
_KERNEL_NONLINEAR = _COMMON + r"""
#define WARPS 4
#define FULL 0xffffffffu
#define NL (2*L+1)
#define TRI (NL*(NL+1)/2)
#define WV (2*V+1)
#define FB 10                      /* bits per slice count field */
#define FMASK ((1u << FB) - 1u)

#define P (2*R+1)
#define QP 96                      /* per-warp quantised-patch buffer, >= P*P */

/* exact uint -> float for n < 2^23 (two full-rate ALU ops instead of a quarter-rate I2F) */
__device__ __forceinline__ float u2f(unsigned n) {
    return __fsub_rn(__uint_as_float(0x4B000000u | n), 8388608.f);
}

/* Upper-triangle storage: bins [0, NL) hold the diagonal; the off-diagonal entry (a, b), a < b,
   lives at rowoff[a] + b with rowoff[a] = NL + a(2NL - a - 1)/2 - a - 1 (row-major triangle). */

/* RMS, quantisation and pair counting of the lateral patch of slice k, added to field f.
   RMS order: lane r accumulates row r of the patch (sequential FMA along crossline),
   then the row sums are added in row order. */
__device__ __forceinline__ float fill_slice(unsigned* bins, unsigned char* qp, const short* rowoff,
        const float* __restrict__ vol, int k, int i, int x, int ni, int nx, float Lf, float cs,
        int f, int lane)
{
    const int ia = max(i - R, 0), ib = min(i + R + 1, ni);
    const int xa = max(x - R, 0), xb = min(x + R + 1, nx);
    const int pw = xb - xa, ph = ib - ia, np = ph * pw;
    const float* s = vol + (size_t)k * ni * nx;

    float row = 0.f;
    if (lane < ph) {
        const float* rp = s + (size_t)(ia + lane) * nx + xa;
        for (int c = 0; c < pw; ++c) { const float v = __ldg(rp + c); row = __fmaf_rn(v, v, row); }
    }
    float rms2 = 0.f;
    for (int r = 0; r < ph; ++r) rms2 = __fadd_rn(rms2, __shfl_sync(FULL, row, r));
    const float rms = slice_rms(rms2, np);
    if (!(rms > EPS)) return 0.f;
    const float inv = quant_scale(Lf, cs, rms);

    const bool full = (pw == P);
    for (int e = lane; e < np; e += 32) {
        const int r = full ? e / P : e / pw, c = e - r * pw;
        qp[e] = (unsigned char)quantf(__ldg(s + (size_t)(ia + r) * nx + xa + c), inv, Lf);
    }
    __syncwarp();
    const unsigned one = 1u << (FB * f);
    for (int e = lane; e < np; e += 32) {
        const int r = full ? e / P : e / pw, c = e - r * pw;
        const int qi = qp[e];
        #define ADDQ(QJ) { const int qj = (QJ); const int a = min(qi, qj), b = max(qi, qj); \
            if (a == b) atomicAdd(&bins[a], 2u * one); else atomicAdd(&bins[rowoff[a] + b], one); }
        if (r + O < ph)               ADDQ(qp[e + O * pw])
        if (c + O < pw)               ADDQ(qp[e + O])
        if (r + O < ph && c + O < pw) ADDQ(qp[e + O * pw + O])
        if (r + O < ph && c - O >= 0) ADDQ(qp[e + O * pw - O])
        #undef ADDQ
    }
    __syncwarp();                     /* qp is reused by the next fill */
    return rms;
}

__device__ __forceinline__ void acc_bin(unsigned u, const float* w, float m, float& S, float& acc) {
    float c = 0.f;
    #pragma unroll
    for (int f = 0; f < WV; ++f) c = __fmaf_rn(w[f], u2f((u >> (FB * f)) & FMASK), c);
    if (!(c > 0.f)) return;           /* counts only from slices outside the window */
    S = __fmaf_rn(m, c, S);
#if MF == 3
    acc = __fmaf_rn(m, __fmul_rn(c, c), acc);
#else
    acc = __fmaf_rn(m, __fmul_rn(c, logf(c)), acc);
#endif
}

/* Reduce both channels (lane-strided partial sums, then shuffle tree); optionally drop the
   field that the next slice will occupy while the bins are in registers. */
__device__ __forceinline__ void reduce2(unsigned* ba, unsigned* bh, const float* fa, const float* fh,
        int lane, bool clear, unsigned keep, float& Sa, float& Ca, float& Sh, float& Ch)
{
    Sa = 0.f; Ca = 0.f; Sh = 0.f; Ch = 0.f;
    for (int b = lane; b < TRI; b += 32) {
        const unsigned ua = ba[b], uh = bh[b];
        const float m = (b < NL) ? 1.f : 2.f;     /* off-diagonal bins stand for (a,b) and (b,a) */
        if (ua) acc_bin(ua, fa, m, Sa, Ca);
        if (uh) acc_bin(uh, fh, m, Sh, Ch);
        if (clear) { ba[b] = ua & keep; bh[b] = uh & keep; }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        Sa = __fadd_rn(Sa, __shfl_down_sync(FULL, Sa, o));
        Ca = __fadd_rn(Ca, __shfl_down_sync(FULL, Ca, o));
        Sh = __fadd_rn(Sh, __shfl_down_sync(FULL, Sh, o));
        Ch = __fadd_rn(Ch, __shfl_down_sync(FULL, Ch, o));
    }
}

extern "C" __global__ void __launch_bounds__(32*WARPS)
glcm_nonlinear(const float* __restrict__ amp, const float* __restrict__ hil, float* __restrict__ out,
               int nt, int ni, int nx, float Lf, float cs, float max_entropy)
{
    __shared__ unsigned sbins[WARPS][2][TRI];
    __shared__ unsigned char sq[WARPS][QP];
    __shared__ short rowoff[NL];
    const int lane = threadIdx.x, wid = threadIdx.y;
    for (int a = wid * 32 + lane; a < NL; a += 32 * WARPS) rowoff[a] = NL + a * (2 * NL - a - 1) / 2 - a - 1;
    __syncthreads();

    const int trace = blockIdx.x * WARPS + wid;
    if (trace >= ni * nx) return;                 /* whole warp exits together */
    const int i = trace / nx, x = trace - i * nx;
    unsigned* ba = sbins[wid][0];
    unsigned* bh = sbins[wid][1];
    unsigned char* qp = sq[wid];

    for (int b = lane; b < TRI; b += 32) { ba[b] = 0u; bh[b] = 0u; }
    float wa[WV], wh[WV];                          /* RMS of the slice held in each field */
    #pragma unroll
    for (int f = 0; f < WV; ++f) { wa[f] = 0.f; wh[f] = 0.f; }
    __syncwarp();

    /* march down the trace; slice k lives in field k mod WV */
    for (int k = 0; k < nt; ++k) {
        const int f = k % WV;
        wa[f] = fill_slice(ba, qp, rowoff, amp, k, i, x, ni, nx, Lf, cs, f, lane);
        wh[f] = fill_slice(bh, qp, rowoff, hil, k, i, x, ni, nx, Lf, cs, f, lane);
        __syncwarp();

        /* outputs whose window is complete: t = k - V (and, at the last slice, the clipped tail) */
        const int t_lo = k - V, t_hi = (k == nt - 1) ? nt - 1 : k - V;
        for (int t = t_lo; t <= t_hi; ++t) {
            if (t < 0) continue;
            float va[WV], vh[WV], fa[WV], fh[WV];
            #pragma unroll
            for (int j = 0; j < WV; ++j) { va[j] = vh[j] = fa[j] = fh[j] = 0.f; }
            #pragma unroll
            for (int j = 0; j < WV; ++j) {                /* weights in ascending slice order */
                const int kk = t - V + j;
                if (kk >= 0 && kk < nt) {
                    va[j] = wa[kk % WV]; vh[j] = wh[kk % WV];
                    fa[kk % WV] = va[j]; fh[kk % WV] = vh[j];
                }
            }
            /* after the last reduction of this step, drop the field the next slice will use */
            const bool clear = (t == t_hi) && (k < nt - 1);
            const unsigned keep = ~(FMASK << (FB * ((k + 1) % WV)));
            float Sa, Ca, Sh, Ch;
            reduce2(ba, bh, fa, fh, lane, clear, keep, Sa, Ca, Sh, Ch);
            if (lane == 0) {
                float tot_a = 0.f, tot_h = 0.f;
                #pragma unroll
                for (int j = 0; j < WV; ++j) { tot_a = __fadd_rn(tot_a, va[j]); tot_h = __fadd_rn(tot_h, vh[j]); }
                float res;
                if (!(tot_a > EPS) && !(tot_h > EPS)) {
                    res = (MF == 3) ? 1.0f : 0.0f;
                } else {
#if MF == 3
                    const float ra = (Sa > 0.f) ? __fdiv_rn(__fsqrt_rn(Ca), Sa) : 0.f;
                    const float rh = (Sh > 0.f) ? __fdiv_rn(__fsqrt_rn(Ch), Sh) : 0.f;
                    res = __fadd_rn(ra, rh);
#else
                    const float ra = (Sa > 0.f) ? __fsub_rn(logf(Sa), __fdiv_rn(Ca, Sa)) : 0.f;
                    const float rh = (Sh > 0.f) ? __fsub_rn(logf(Sh), __fdiv_rn(Ch, Sh)) : 0.f;
                    res = __fdiv_rn(__fadd_rn(ra, rh), max_entropy);
#endif
                }
                out[(size_t)t * ni * nx + trace] = res;
            }
            __syncwarp();
        }
    }
}
"""

_mods = {}


def _kernel(kind, mf, L, R, V, O):
    key = (cp.cuda.Device().id, kind, mf, L, R, V, O)
    if key not in _mods:
        src = _KERNEL_LINEAR if kind == 'linear' else _KERNEL_NONLINEAR
        mod = cp.RawModule(code=src, options=(
            '--std=c++11', '--fmad=false',
            f'-DMF={mf}', f'-DL={L}', f'-DR={R}', f'-DV={V}', f'-DO={O}'))
        _mods[key] = mod.get_function('glcm_' + kind)
    return _mods[key]


# --------------------------------------------------------------------------
# Hilbert transform along the time axis (axis 0) with strided cuFFT plans
# --------------------------------------------------------------------------
_plans = {}


def _plan(kind, nt, nb, dtype):
    key = (cp.cuda.Device().id, kind, nt, nb, dtype)
    if key not in _plans:
        m = nt // 2 + 1
        if dtype == 'float64':
            t = cufft.CUFFT_D2Z if kind == 'r2c' else cufft.CUFFT_Z2D
        else:
            t = cufft.CUFFT_R2C if kind == 'r2c' else cufft.CUFFT_C2R
        ishape, oshape = ((nt,), (m,)) if kind == 'r2c' else ((m,), (nt,))
        _plans[key] = cufft.PlanNd((nt,), ishape, nb, 1, oshape, nb, 1, t, nb, 'C', -1, None)
    return _plans[key]


def hilbert_device(amp_gpu, precision='float64'):
    """Imaginary part of the analytic signal along axis 0 (same convention as
    scipy.signal.hilbert(x, axis=0).imag).  The FFTs are evaluated in `precision`
    and the result is returned as float32."""
    nt = amp_gpu.shape[0]
    nb = amp_gpu.size // nt
    m = nt // 2 + 1
    rt = cp.float64 if precision == 'float64' else cp.float32
    ct = cp.complex128 if precision == 'float64' else cp.complex64
    x = cp.ascontiguousarray(amp_gpu, dtype=rt)
    X = cp.empty((m, nb), dtype=ct)
    _plan('r2c', nt, nb, precision).fft(x, X, cufft.CUFFT_FORWARD)
    k = cp.arange(m, dtype=cp.int32)[:, None]
    zero = (k == 0) | ((nt % 2 == 0) & (k == m - 1))
    Y = cp.where(zero, ct(0), X * ct(-1j))
    y = cp.empty((nt, nb), dtype=rt)
    _plan('c2r', nt, nb, precision).fft(Y, y, cufft.CUFFT_INVERSE)
    y /= nt
    return y.astype(cp.float32).reshape(amp_gpu.shape)


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
def _check(metric, half_levels, lateral_radius, vertical_radius, clip_sigmas, co_offset):
    if metric not in VALID:
        raise ValueError(f"metric must be one of {VALID}")
    if not 1 <= half_levels <= 16:
        raise ValueError("half_levels must be in [1, 16]")
    if clip_sigmas <= 0.0:
        raise ValueError("clip_sigmas must be > 0")
    if co_offset < 1:
        raise ValueError("co_offset must be >= 1")
    if not 0 <= lateral_radius <= _MAX_LAT_R or not 0 <= vertical_radius <= _MAX_VERT_R:
        raise ValueError(f"window radii limited to lateral <= {_MAX_LAT_R}, vertical <= {_MAX_VERT_R}")


def glcm_device(amp_gpu, hil_gpu, metric='homogeneity', half_levels=16, lateral_radius=4,
                vertical_radius=1, clip_sigmas=1.5, co_offset=1, t_chunk=None):
    """GLCM attribute of GPU-resident amplitude and Hilbert volumes (float32, C order)."""
    _check(metric, half_levels, lateral_radius, vertical_radius, clip_sigmas, co_offset)
    nt, ni, nx = amp_gpu.shape
    mf = VALID.index(metric)
    L, R, V, O = int(half_levels), int(lateral_radius), int(vertical_radius), int(co_offset)
    out = cp.empty((nt, ni, nx), dtype=cp.float32)
    if mf <= 2:
        tc = t_chunk or 64
        fn = _kernel('linear', mf, L, R, V, O)
        grid = ((nx + _TX - 1) // _TX, (ni + _TY - 1) // _TY, (nt + tc - 1) // tc)
        fn(grid, (_TX, _TY, 1), (amp_gpu, hil_gpu, out, np.int32(nt), np.int32(ni), np.int32(nx),
                                 np.float32(L), np.float32(clip_sigmas), np.int32(tc)))
    else:
        max_entropy = np.float32(2.0) * np.log(np.float32(2 * L + 1))
        fn = _kernel('nonlinear', mf, L, R, V, O)
        grid = ((ni * nx + _WARPS_NL - 1) // _WARPS_NL, 1, 1)
        fn(grid, (32, _WARPS_NL, 1), (amp_gpu, hil_gpu, out, np.int32(nt), np.int32(ni), np.int32(nx),
                                       np.float32(L), np.float32(clip_sigmas), np.float32(max_entropy)))
    return out


def glcm(data, metric='homogeneity', half_levels=16, lateral_radius=4, vertical_radius=1,
         clip_sigmas=1.5, co_offset=1, hilbert_precision='float64'):
    """
    GLCM-based seismic texture attribute on the GPU.

    data : array-like (nt, ni, nx); time is axis 0.  Returns float32 ndarray of the same shape.
    """
    _check(metric, half_levels, lateral_radius, vertical_radius, clip_sigmas, co_offset)
    data = np.ascontiguousarray(data, dtype=np.float32)
    if data.max() == data.min():
        fill = 1.0 if metric in ('homogeneity', 'energy') else 0.0
        return np.full(data.shape, fill, dtype=np.float32)
    amp = cp.asarray(data)
    hil = hilbert_device(amp, hilbert_precision)
    out = glcm_device(amp, hil, metric, half_levels, lateral_radius, vertical_radius,
                      clip_sigmas, co_offset)
    return cp.asnumpy(out)
