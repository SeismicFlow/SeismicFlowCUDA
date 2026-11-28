"""
coherence.py

GPU gradient-structure-tensor (GST) coherence -- single fused, time-marching kernel.

Design
------
Each thread block owns a 2-D lateral tile (32 crosslines x 8 inlines of gradient
positions, i.e. the output tile plus the analysis-window halo) and marches along
the time axis.  At every time step it

  1. advances a per-thread register ring holding the 2K+1 samples needed for the
     time-axis Gaussian derivative (one new global load per thread per step);
  2. stages the current time slice, plus the K-sample lateral halo, in shared
     memory and evaluates the inline and crossline derivatives from it;
  3. forms the six gradient products once per position, sums them over the
     lateral window (warp shuffles along crossline, shared memory along inline);
  4. keeps the lateral sums of the last 2*h_t+1 slices in a register ring, so the
     temporal part of the window sum is a running sum in registers;
  5. once the window is complete, assembles the 3x3 tensor, normalises it by its
     trace, computes the eigenvalues (Cardano) and writes one coherence value.

Every gradient and every product is therefore computed exactly once, the input
volume is read from DRAM once and the output written once: 2 x 4 bytes of
compulsory DRAM traffic per voxel.

Boundary handling is identical to SeismicFlowCore: Gaussian-derivative
correlation with mirror extension and the analysis window evaluated at mirrored
gradient positions.  A gradient position that lies outside the volume along an
axis equals the in-volume gradient at the mirrored position with the sign of the
derivative along that axis reversed (the derivative kernel is antisymmetric).
"""

from __future__ import annotations

import math
import threading
from typing import Tuple

import cupy as cp
import numpy as np

BX, BY = 32, 8          # gradient-position tile (crossline x inline); BX == warp size

_CUDA_SOURCE = r"""
#define BX 32
#define BY 8
#define KS (2*KH+1)
#define WT (2*HT+1)
#define SX (BX + 2*KH)          /* staged slice width  (crossline) */
#define SY (BY + 2*KH)          /* staged slice height (inline)    */

__constant__ float c_k[KS];

/* mirror extension about the edge samples (valid for overshoot < n - 1) */
__device__ __forceinline__ int mirror(int i, int n) {
    if (n == 1) return 0;
    if (i < 0) i = -i;
    if (i >= n) i = 2 * (n - 1) - i;
    return i;
}

/* Eigenvalue-based coherence of the 3x3 structure tensor.
   Eigenvalues by the Cardano (trigonometric) solution; the two eigenvalues that are
   closest together are then recomputed from the 2x2 tensor obtained by deflating the
   isolated eigenvector, which keeps the result accurate to float32 rounding even when
   two eigenvalues nearly coincide (where the trigonometric form loses half the digits). */
__device__ __forceinline__ float coh_from_tensor(float gxx, float gxy, float gxz,
                                                 float gyy, float gyz, float gzz)
{
    const float trace = (gxx + gyy) + gzz;
    if (!(trace >= 1e-12f)) return 0.f;
    const float inv = 1.f / trace;
    gxx *= inv; gxy *= inv; gxz *= inv; gyy *= inv; gyz *= inv; gzz *= inv;
    float e1, e2, e3;
    const float p1 = (gxy*gxy + gxz*gxz) + gyz*gyz;
    const bool diag = p1 < 1e-12f;
    {
        const float q  = ((gxx + gyy) + gzz) / 3.f;
        const float b0 = gxx - q, b1 = gyy - q, b2 = gzz - q;
        const float p2 = (((b0*b0 + b1*b1) + b2*b2) + 2.f*p1) / 6.f;
        const float pp = sqrtf(p2);
        const float det = (b0*(b1*b2 - gyz*gyz) - gxy*(gxy*b2 - gyz*gxz)) + gxz*(gxy*gyz - b1*gxz);
        float rr = det / (((2.f*pp)*pp)*pp);
        rr = fmaxf(-1.f, fminf(1.f, rr));
        if (diag) rr = 0.f;
        const float phi = acosf(rr) / 3.f;
        const float tp = 2.f*pp;
        e1 = q + tp*cosf(phi);
        e3 = q + tp*cosf(phi + 2.0943951023931953f);
        e2 = (3.f*q - e1) - e3;
    }
    if (diag) { e1 = gxx; e2 = gyy; e3 = gzz; }
    { float h = fmaxf(e1, e2), l = fminf(e1, e2); e1 = h; e2 = l; }
    { float h = fmaxf(e1, e3), l = fminf(e1, e3); e1 = h; e3 = l; }
    { float h = fmaxf(e2, e3), l = fminf(e2, e3); e2 = h; e3 = l; }

    float num = e1 - e2, den = e1 + e2;
    if (!diag) {
        /* isolated eigenvalue: e3 if (e1, e2) is the closer pair, else e1 */
        const bool iso3 = (e1 - e2) <= (e2 - e3);
        const float lam = iso3 ? e3 : e1;
        const float a00 = gxx - lam, a11 = gyy - lam, a22 = gzz - lam;
        /* eigenvector: largest cross product of two rows of (G - lam I) */
        const float c0x = gxy*gyz - gxz*a11,  c0y = gxz*gxy - a00*gyz, c0z = a00*a11 - gxy*gxy;   /* r0 x r1 */
        const float c1x = gxy*a22 - gxz*gyz,  c1y = gxz*gxz - a00*a22, c1z = a00*gyz - gxy*gxz;   /* r0 x r2 */
        const float c2x = a11*a22 - gyz*gyz,  c2y = gyz*gxz - gxy*a22, c2z = gxy*gyz - a11*gxz;   /* r1 x r2 */
        const float n0 = (c0x*c0x + c0y*c0y) + c0z*c0z;
        const float n1 = (c1x*c1x + c1y*c1y) + c1z*c1z;
        const float n2 = (c2x*c2x + c2y*c2y) + c2z*c2z;
        float vx = c0x, vy = c0y, vz = c0z, nn = n0;
        if (n1 > nn) { vx = c1x; vy = c1y; vz = c1z; nn = n1; }
        if (n2 > nn) { vx = c2x; vy = c2y; vz = c2z; nn = n2; }
        if (nn > 1e-30f) {                      /* else: all three eigenvalues coincide; keep Cardano */
        const float rn = 1.f / sqrtf(nn);
        vx *= rn; vy *= rn; vz *= rn;
        /* orthonormal basis (u, w) of the complement of v */
        const float ax = fabsf(vx), ay = fabsf(vy), az = fabsf(vz);
        float ux, uy, uz;
        if (ax <= ay && ax <= az)      { ux = 0.f; uy = vz;  uz = -vy; }
        else if (ay <= az)             { ux = -vz; uy = 0.f; uz = vx;  }
        else                           { ux = vy;  uy = -vx; uz = 0.f; }
        const float ru = 1.f / sqrtf((ux*ux + uy*uy) + uz*uz);
        ux *= ru; uy *= ru; uz *= ru;
        const float wx = vy*uz - vz*uy, wy = vz*ux - vx*uz, wz = vx*uy - vy*ux;
        /* projected 2x2 tensor [[a, b], [b, c]] */
        const float gux = (gxx*ux + gxy*uy) + gxz*uz;
        const float guy = (gxy*ux + gyy*uy) + gyz*uz;
        const float guz = (gxz*ux + gyz*uy) + gzz*uz;
        const float gwx = (gxx*wx + gxy*wy) + gxz*wz;
        const float gwy = (gxy*wx + gyy*wy) + gyz*wz;
        const float gwz = (gxz*wx + gyz*wy) + gzz*wz;
        const float a = (ux*gux + uy*guy) + uz*guz;
        const float b = (wx*gux + wy*guy) + wz*guz;
        const float c = (wx*gwx + wy*gwy) + wz*gwz;
        const float hd = (a - c) * 0.5f;
        const float h = sqrtf(hd*hd + b*b);
        const float s = a + c;
        if (iso3) { num = 2.f*h; den = s; }                         /* lambda1, lambda2 = s/2 +- h */
        else      { const float mu = s*0.5f + h; num = e1 - mu; den = e1 + mu; }
        }
    }
    if (!(den > 1e-7f)) return 0.f;
    return fminf(1.f, fmaxf(0.f, num / den));
}

__device__ __forceinline__ float sgn_out(int i, int n) {   /* -1 outside [0,n) */
    return (i < 0 || i >= n) ? -1.f : 1.f;
}

extern "C" __global__ void __launch_bounds__(BX*BY, 3)
gst_coherence_march(const float* __restrict__ d, float* __restrict__ out,
                    int nt, int ni, int nx, int t_chunk)
{
    __shared__ float slice[SY][SX + 1];
    __shared__ float rows[6][BY][BX];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int x0 = blockIdx.x * (BX - 2*HX) - HX;       /* gradient-position origin */
    const int i0 = blockIdx.y * (BY - 2*HI) - HI;
    const int xg = x0 + tx, ig = i0 + ty;               /* this thread's gradient position */
    const int xm = mirror(xg, nx), im = mirror(ig, ni);
    const float sx = sgn_out(xg, nx), si = sgn_out(ig, ni);
    const size_t plane = (size_t)ni * nx;

    const bool is_out = (tx >= HX) && (tx < BX - HX) && (ty >= HI) && (ty < BY - HI)
                        && (xg < nx) && (ig < ni);

    /* mirrored row offsets / column indices of the staged slice, computed once per block */
    __shared__ int rowoff[SY];
    __shared__ int colidx[SX];
    for (int k = ty * BX + tx; k < SY + SX; k += BX * BY) {
        if (k < SY) rowoff[k] = mirror(i0 - KH + k, ni) * nx;
        else        colidx[k - SY] = mirror(x0 - KH + (k - SY), nx);
    }
    __syncthreads();

    const int ta = blockIdx.z * t_chunk;
    const int tb = min(ta + t_chunk, nt);
    if (ta >= tb) return;

    /* register ring for the time derivative: r[k] = d(g - KH + k) */
    float r[KS];
    const int g_first = ta - HT;
    #pragma unroll
    for (int k = 0; k < KS - 1; ++k)
        r[k + 1] = __ldg(d + (size_t)mirror(g_first - KH + k, nt) * plane + (size_t)im * nx + xm);

    /* register ring of lateral window sums for the last WT slices */
    float acc[WT][6];
    #pragma unroll
    for (int w = 0; w < WT; ++w)
        #pragma unroll
        for (int c = 0; c < 6; ++c) acc[w][c] = 0.f;

    for (int g = g_first; g < tb + HT; ++g) {
        /* 1. advance time ring */
        #pragma unroll
        for (int k = 0; k < KS - 1; ++k) r[k] = r[k + 1];
        r[KS - 1] = __ldg(d + (size_t)mirror(g + KH, nt) * plane + (size_t)im * nx + xm);

        /* 2. stage slice g (with lateral halo) in shared memory */
        const float* sb = d + (size_t)mirror(g, nt) * plane;
        for (int ly = ty; ly < SY; ly += BY)
            for (int lx = tx; lx < SX; lx += BX)
                slice[ly][lx] = __ldg(sb + rowoff[ly] + colidx[lx]);
        __syncthreads();

        /* 3. gradients at (g, ig, xg) */
        float gt = 0.f, gi_ = 0.f, gx_ = 0.f;
        #pragma unroll
        for (int k = 0; k < KS; ++k) {
            const float c = c_k[k];
            gt  = fmaf(c, r[k], gt);
            gi_ = fmaf(c, slice[ty + k][tx + KH], gi_);
            gx_ = fmaf(c, slice[ty + KH][tx + k], gx_);
        }
        gt *= sgn_out(g, nt); gi_ *= si; gx_ *= sx;

        /* 4. products, summed along crossline with warp shuffles */
        float p[6] = { gt*gt, gt*gi_, gt*gx_, gi_*gi_, gi_*gx_, gx_*gx_ };
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            float s = p[c];
            #pragma unroll
            for (int o = 1; o <= HX; ++o) {
                s += __shfl_down_sync(0xffffffff, p[c], o);
                s += __shfl_up_sync(0xffffffff, p[c], o);
            }
            rows[c][ty][tx] = s;
        }
        __syncthreads();

        /* 5. sum along inline, push into the temporal ring */
        #pragma unroll
        for (int w = 0; w < WT - 1; ++w)
            #pragma unroll
            for (int c = 0; c < 6; ++c) acc[w][c] = acc[w + 1][c];
        if (is_out) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                float s = 0.f;
                #pragma unroll
                for (int o = -HI; o <= HI; ++o) s += rows[c][ty + o][tx];
                acc[WT - 1][c] = s;
            }
        }

        /* 6. output slice t = g - HT once its window is complete */
        const int t = g - HT;
        if (is_out && t >= ta) {
            float G[6];
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                float s = 0.f;
                #pragma unroll
                for (int w = 0; w < WT; ++w) s += acc[w][c];
                G[c] = s;
            }
            out[(size_t)t * plane + (size_t)ig * nx + xg] = coh_from_tensor(G[0], G[1], G[2], G[3], G[4], G[5]);
        }
        __syncthreads();      /* slice[] and rows[] are rewritten next step */
    }
}
"""

_cache: dict = {}
_lock = threading.Lock()


def _gaussian_derivative(sigma: float) -> np.ndarray:
    k_size = int(8 * sigma + 1)
    if k_size % 2 == 0:
        k_size += 1
    k_half = k_size // 2
    xs = np.arange(k_size, dtype=np.float64) - k_half
    coeff = 1.0 / (math.sqrt(2.0 * math.pi) * sigma ** 3)
    k = -xs * coeff * np.exp(-xs * xs / (2.0 * sigma * sigma))
    s = np.sum(np.abs(k))
    if s > 1e-10:
        k /= s
    return k.astype(np.float32)


def _get_kernel(kh: int, ht: int, hi: int, hx: int, kern: np.ndarray):
    key = (cp.cuda.Device().id, kh, ht, hi, hx, kern.tobytes())
    with _lock:
        if key not in _cache:
            mod = cp.RawModule(
                code=_CUDA_SOURCE,
                options=("--std=c++11", "-Xptxas", "-O3", "--fmad=false",
                         f"-DKH={kh}", f"-DHT={ht}", f"-DHI={hi}", f"-DHX={hx}"),
            )
            ptr = mod.get_global("c_k")
            cp.cuda.runtime.memcpy(ptr.ptr, kern.ctypes.data, kern.nbytes,
                                   cp.cuda.runtime.memcpyHostToDevice)
            _cache[key] = (mod, mod.get_function("gst_coherence_march"))
        return _cache[key][1]


def coherence_device(data_gpu: cp.ndarray,
                     window: Tuple[int, int, int] = (3, 3, 3),
                     sigma: float = 1.0,
                     t_chunk: int = 64) -> cp.ndarray:
    """GST coherence of a float32 C-contiguous CuPy array already resident on the GPU."""
    assert data_gpu.ndim == 3 and data_gpu.dtype == cp.float32 and data_gpu.flags.c_contiguous
    nt, ni, nx = data_gpu.shape
    wt, wi, wx = (int(w) for w in window)
    if min(wt, wi, wx) < 1 or not (wt % 2 and wi % 2 and wx % 2):
        raise ValueError("window extents must be odd and >= 1")
    ht, hi, hx = wt // 2, wi // 2, wx // 2
    if 2 * hx >= BX or 2 * hi >= BY:
        raise ValueError(f"lateral window too large for the {BX}x{BY} tile")
    kern = _gaussian_derivative(sigma)
    kh = kern.size // 2
    fn = _get_kernel(kh, ht, hi, hx, kern)
    out = cp.empty_like(data_gpu)
    grid = (math.ceil(nx / (BX - 2 * hx)), math.ceil(ni / (BY - 2 * hi)), math.ceil(nt / t_chunk))
    fn(grid, (BX, BY, 1), (data_gpu, out, np.int32(nt), np.int32(ni), np.int32(nx), np.int32(t_chunk)))
    return out


def coherence(data,
              window: Tuple[int, int, int] = (3, 3, 3),
              sigma: float = 1.0) -> np.ndarray:
    """
    GPU GST coherence.

    Parameters
    ----------
    data   : array-like, shape (n_time, n_inline, n_crossline); converted to float32
    window : odd analysis-window extents (time, inline, crossline), default (3, 3, 3)
    sigma  : standard deviation of the Gaussian derivative, default 1.0

    Returns
    -------
    numpy.ndarray, float32, same shape as data, values in [0, 1]
    """
    data = np.ascontiguousarray(data, dtype=np.float32)
    if data.ndim != 3:
        raise ValueError("data must be 3-D (n_time, n_inline, n_crossline)")
    out = coherence_device(cp.asarray(data), window, sigma)
    return cp.asnumpy(out)
