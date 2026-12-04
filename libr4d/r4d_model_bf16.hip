// The small bf16 ops the engine issues between the GEMMs: embedding gathers, norms, elementwise
// ops, rope, KV stores. Every op in a step needs a device launch, because the engine's buffers
// live in VRAM and `rad_issue` refuses an op with no launch for its operands' domain.
//
// The arithmetic is libref's (the oracle, spec §17); each kernel names the ref function it must
// equal, rounding in the same places:
//
//   * every reduction accumulates in f32 and only the store narrows to bf16;
//   * `f32_to_bf16` is round-to-nearest-even (r4d_common.h), as in ref;
//   * a negative index (token id, gather row, KV slot) is padding and writes a zero row or skips
//     the store. It is not clamped to zero, which would duplicate token 0 across padding.
//
// One divergence from ref: ref checks index arrays on the host and refuses out-of-range values. A
// kernel cannot without a copy and sync on the step path, so the bound is an argument and an
// out-of-range index is treated like a negative one (zero row or no store) instead of faulting.
//
// `expf`, `powf` and `sincosf` are the accurate forms, not the `__` approximations: rope positions
// reach 262144, beyond __sincosf's argument reduction, and libref uses libm. None is on a hot path.
//
// No fusion: fused forms such as `rmsnorm_add` are separate entry points the architecture plugin
// selects (spec §2.3).
//
// Entry points return a negative code rather than throwing, as in r4d_gemm_i8a8.hip.

#include "r4d.h"
#include "r4d_args.h"
#include "r4d_emit.h"
#include "r4d_common.h"
#include "rad_yarn.h"
#include "r4d_softmax2.h"
#include "r4d_fp8_wmma.h"
#include "r4d_chain.h"
#include "r4d_kv_i4r.h"
#include "rad_kv_i4r.h"   /* rad_kv_i4r_rot_mask: the rotated int4 cache's ablation switch */

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

/* The f32 reference encoder shares rope's schema but keeps its activations in f32. */
extern "C" int r4d_rad_encoder_rope(const RadArgs*, RadStream);

namespace {

constexpr uint32_t kWave    = 32;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / kWave;

// Sum across the block, broadcast to every thread: one LDS round trip after the wave reduction.
template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = r4d_wave_sum(v);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    return s;
}

// ---------------------------------------------------------------------------- embed_lookup
// ref_embed_lookup. One block per token; a negative id, or one at or above n_vocab, writes a zero
// row.
//
// `vocab_off` is the first global row of this rank's table, making the embedding vocab-parallel:
// ids stay global, a rank subtracts the offset, and another rank's token takes the zero-row path.
// Summing the ranks reconstructs x. `mult` scales every entry with one rounding (Gemma's
// sqrt(hidden)); 1 is a plain copy.
//
// The body; embed_lookup_kernel and its chained form wrap it (its blocks return early).
__device__ __forceinline__ void embed_lookup_body(
    const int32_t* __restrict__ tok, const uint16_t* __restrict__ wte, uint16_t* __restrict__ x,
    uint32_t n_embd, int32_t n_vocab, int32_t vocab_off, uint32_t x_ld, float mult) {
    const uint32_t m = blockIdx.x;
    const int32_t id = tok[m] - vocab_off;
    uint16_t* __restrict__ dst = x + (size_t)m * x_ld;
    if (id < 0 || id >= n_vocab) {
        for (uint32_t i = threadIdx.x; i < n_embd; i += kThreads) dst[i] = 0;
        return;
    }
    const uint16_t* __restrict__ src = wte + (size_t)id * n_embd;
    if (mult == 1.0f) {
        for (uint32_t i = threadIdx.x; i < n_embd; i += kThreads) dst[i] = src[i];
        return;
    }
    for (uint32_t i = threadIdx.x; i < n_embd; i += kThreads) dst[i] = f32_to_bf16(bf16_to_f32(src[i]) * mult);
}

#define R4D_EL_PARAMS const int32_t* __restrict__ tok, const uint16_t* __restrict__ wte,         \
    uint16_t* __restrict__ x, uint32_t n_embd, int32_t n_vocab, int32_t vocab_off, uint32_t x_ld, \
    float mult
__global__ __launch_bounds__(kThreads) void embed_lookup_kernel(R4D_EL_PARAMS) {
    embed_lookup_body(tok, wte, x, n_embd, n_vocab, vocab_off, x_ld, mult);
}
__global__ __launch_bounds__(kThreads) void r4dchain_embed_lookup(R4D_EL_PARAMS) {
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait(rec);
    embed_lookup_body(tok, wte, x, n_embd, n_vocab, vocab_off, x_ld, mult);
    if (found) r4d_chain_done(rec);
}
#undef R4D_EL_PARAMS

// ---------------------------------------------------------------------------- embed_lookup_q
// ref_embed_lookup_q. x[m] = bf16(wte[id] * scale), from a table of E4M3 codes with one scale (Q)
// or plain bf16; an absent scale is one. This is the n-gram table's gather
// (arch/common/rad_block_ple.h) when --ngram-placement lets a card read the table, in VRAM or in
// pinned host memory over the link.
//
// One thread per quad of entries: an n-gram row is only 160 entries, so a block per row would
// leave most threads idle. Consecutive threads take consecutive quads. V = 1 walks one entry at a
// time, for widths or pitches the quad's 4- and 8-byte accesses would misalign.
//
// Bit-identical to libavx's lookup table: a code decodes to f32 exactly (v_cvt_pk_f32_fp8 or the
// software form in r4d_fp8_wmma.h), the scale product rounds once in f32, and f32_to_bf16 rounds
// to nearest even. An id outside [0, n_vocab) after the offset writes a zero row.
template <uint32_t V, bool Q>
__global__ __launch_bounds__(kThreads) void embed_lookup_q_kernel(
    const int32_t* __restrict__ tok, const void* __restrict__ wte, const void* __restrict__ sc,
    uint32_t sc_f32, uint16_t* __restrict__ x, uint32_t M, uint32_t n_embd, int32_t n_vocab,
    int32_t vocab_off, uint32_t x_ld) {
    const uint32_t per_row = n_embd / V;
    const uint64_t g = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
    if (g >= (uint64_t)M * per_row) return;
    const uint32_t m = (uint32_t)(g / per_row), j = (uint32_t)(g % per_row) * V;
    const int32_t id = tok[m] - vocab_off;
    uint16_t* __restrict__ dst = x + (size_t)m * x_ld + j;
    if (id < 0 || id >= n_vocab) {
        if constexpr (V == 4) *(uint2*)dst = make_uint2(0u, 0u);
        else                  dst[0] = 0;
        return;
    }
    const float s = !sc ? 1.0f : sc_f32 ? *(const float*)sc : bf16_to_f32(*(const uint16_t*)sc);
    const size_t at = (size_t)id * n_embd + j;
    float v[V];
    if constexpr (Q && V == 4) {
        const uint32_t q = *(const uint32_t*)((const uint8_t*)wte + at);
        const v2f lo = r4d_fp8::e4m3_pk<false>(q), hi = r4d_fp8::e4m3_pk<true>(q);
        v[0] = lo.x; v[1] = lo.y; v[2] = hi.x; v[3] = hi.y;
    } else if constexpr (Q) {
        v[0] = r4d_fp8::e4m3(((const uint8_t*)wte)[at]);
    } else if constexpr (V == 4) {
        const uint2 b = *(const uint2*)((const uint16_t*)wte + at);
        v[0] = bf16_to_f32((uint16_t)b.x); v[1] = bf16_to_f32((uint16_t)(b.x >> 16));
        v[2] = bf16_to_f32((uint16_t)b.y); v[3] = bf16_to_f32((uint16_t)(b.y >> 16));
    } else {
        v[0] = bf16_to_f32(((const uint16_t*)wte)[at]);
    }
    if constexpr (V == 4) {
        *(uint2*)dst = make_uint2(
            (uint32_t)f32_to_bf16(v[0] * s) | ((uint32_t)f32_to_bf16(v[1] * s) << 16),
            (uint32_t)f32_to_bf16(v[2] * s) | ((uint32_t)f32_to_bf16(v[3] * s) << 16));
    } else {
        dst[0] = f32_to_bf16(v[0] * s);
    }
}

// ---------------------------------------------------------------------------- gather_rows
// ref_gather_rows. Like the embedding gather, with the same negative-index rule, but the source
// row pitch is the caller's: it gathers from padded activation buffers (one logits row per
// sequence out of a prefill chunk).
//
// The body; gather_rows_kernel and its chained form wrap it (its blocks return early).
__device__ __forceinline__ void gather_rows_body(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ idx, uint16_t* __restrict__ y,
    uint32_t n, int32_t src_rows, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const int32_t r = idx[m];
    uint16_t* __restrict__ dst = y + (size_t)m * y_ld;
    if (r < 0 || r >= src_rows) {
        for (uint32_t i = threadIdx.x; i < n; i += kThreads) dst[i] = 0;
        return;
    }
    const uint16_t* __restrict__ src = x + (size_t)r * x_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) dst[i] = src[i];
}
#define R4D_GR_PARAMS const uint16_t* __restrict__ x, const int32_t* __restrict__ idx,           \
    uint16_t* __restrict__ y, uint32_t n, int32_t src_rows, uint32_t x_ld, uint32_t y_ld
__global__ __launch_bounds__(kThreads) void gather_rows_kernel(R4D_GR_PARAMS) {
    gather_rows_body(x, idx, y, n, src_rows, x_ld, y_ld);
}
__global__ __launch_bounds__(kThreads) void r4dchain_gather_rows(R4D_GR_PARAMS) {
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait(rec);
    gather_rows_body(x, idx, y, n, src_rows, x_ld, y_ld);
    if (found) r4d_chain_done(rec);
}
#undef R4D_GR_PARAMS

// ---------------------------------------------------------------- byte row gather / scatter
//
// ref_gather_rows and ref_scatter_rows at dtype u8. Separate from the bf16 pair because these move
// opaque bytes: the KV pool's tier traffic, where a row is one layer's fragment of one block.
// libref's bf16 path loads through float, which need not preserve a NaN payload; at u8 every value
// is exact in float, so oracle and kernel agree on any payload.
//
// One uchar4 per thread step. The registry constrains `n` to a multiple of 16, so there is no
// ragged path.
__global__ __launch_bounds__(kThreads) void gather_rows_u8_kernel(
    const uchar4* __restrict__ x, const int32_t* __restrict__ idx, uchar4* __restrict__ y,
    uint32_t n4, int32_t src_rows, uint32_t x_ld4, uint32_t y_ld4) {
    const uint32_t m = blockIdx.x;
    const int32_t r = idx[m];
    uchar4* __restrict__ dst = y + (size_t)m * y_ld4;
    if (r < 0 || r >= src_rows) {
        const uchar4 z = make_uchar4(0, 0, 0, 0);
        for (uint32_t i = threadIdx.x; i < n4; i += kThreads) dst[i] = z;
        return;
    }
    const uchar4* __restrict__ src = x + (size_t)r * x_ld4;
    for (uint32_t i = threadIdx.x; i < n4; i += kThreads) dst[i] = src[i];
}

// The mirror. A negative index writes nothing: the destination is a live pool, so the gather's
// zero-fill would be data loss here.
__global__ __launch_bounds__(kThreads) void scatter_rows_u8_kernel(
    const uchar4* __restrict__ v, const int32_t* __restrict__ idx, uchar4* __restrict__ x,
    uint32_t n4, int32_t dst_rows, uint32_t v_ld4, uint32_t x_ld4) {
    const uint32_t m = blockIdx.x;
    const int32_t r = idx[m];
    if (r < 0 || r >= dst_rows) return;
    const uchar4* __restrict__ src = v + (size_t)m * v_ld4;
    uchar4* __restrict__ dst = x + (size_t)r * x_ld4;
    for (uint32_t i = threadIdx.x; i < n4; i += kThreads) dst[i] = src[i];
}

// ---------------------------------------------------------------------------- rmsnorm
// ref_rmsnorm: y = x * rsqrt(mean(x^2) + eps) * (w + wadd).
//
// `wadd` is added to the gain in f32 after the load: it is GemmaRMSNorm's `1 +` (Qwen3.5,
// Qwen3-Next and Gemma store a zero-centred gamma), and forming `1 + w` in bf16 loses 0.3% per
// channel. r4d_rmsnorm_had_quant_i8 takes the same argument.
//
// The gain is f32 or bf16 (WF32), read off the operand by the shim. Architecture plugins declare
// norm gains RAD_F32, since they are small and a rounded gain shows in the norm.
//
// Two passes over the row: n is 256 (a QK-norm head) or 5120 (the hidden state), so the row is in
// L1 for the second pass, and one-pass Welford would only change the rounding.
//
// `TX` is the row's element: bf16, or f32 for a residual stream kept in f32 (a video decoder's),
// read as it is; the output is bf16 either way.
__device__ __forceinline__ float act_f32(uint16_t v) { return bf16_to_f32(v); }
__device__ __forceinline__ float act_f32(float v) { return v; }

// The body; rmsnorm_kernel and its chained form wrap it below (the cliff rows return early).
template <bool WF32, uint32_t THR, typename TX = uint16_t>
__device__ __forceinline__ void rmsnorm_body(
    const TX* __restrict__ x, const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t n, float eps, float wadd, float mult, uint32_t x_ld, uint32_t y_ld, uint32_t M) {
    __shared__ float lds[THR / kWave];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;   // a row the launch added past the full-card cliff (r4d_cliff_rows)
    const TX* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;

    float ss = r4d_lanes_sumsq(xr, n, [](TX h) { return act_f32(h); });
    ss = block_sum<THR / kWave>(ss, lds);
    const float s = rsqrtf(ss / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += THR) {
        const float g = !w ? 1.0f : WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        yr[i] = f32_to_bf16(act_f32(xr[i]) * s * (g + wadd) * mult);
    }
}

#define R4D_RN_PARAMS const TX* __restrict__ x, const void* __restrict__ w,                       \
    uint16_t* __restrict__ y, uint32_t n, float eps, float wadd, float mult, uint32_t x_ld,      \
    uint32_t y_ld, uint32_t M
template <bool WF32, uint32_t THR, typename TX = uint16_t>
__global__ __launch_bounds__(THR) void rmsnorm_kernel(R4D_RN_PARAMS) {
    rmsnorm_body<WF32, THR, TX>(x, w, y, n, eps, wadd, mult, x_ld, y_ld, M);
}
template <bool WF32, uint32_t THR, typename TX = uint16_t>
__global__ __launch_bounds__(THR) void r4dchain_rmsnorm(R4D_RN_PARAMS) {
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait_vec(rec);
    rmsnorm_body<WF32, THR, TX>(x, w, y, n, eps, wadd, mult, x_ld, y_ld, M);
    if (found) r4d_chain_done(rec);
}
#undef R4D_RN_PARAMS

// ---------------------------------------------------------------------------- add_rmsnorm
// x = x + a, rounded as `add` rounds it, then y = rmsnorm(x) over the x just written, computed as
// rmsnorm_kernel computes it: the same width (r4d_act_threads), the sum over kR4dSumLanes' columns,
// the same block_sum. Byte-identical to `add` followed by `rmsnorm`, on x and on y. At the
// narrowest width a thread sums only the x it wrote itself, so the add and the sum are one pass;
// a wider block sums x other threads wrote, behind a barrier.
template <bool WF32, uint32_t THR>
__device__ __forceinline__ void add_rmsnorm_body(
    uint16_t* __restrict__ x, const uint16_t* __restrict__ a, const void* __restrict__ w,
    uint16_t* __restrict__ y, uint32_t n, float eps, float wadd, float mult, uint32_t x_ld,
    uint32_t a_ld, uint32_t y_ld, uint32_t M) {
    __shared__ float lds[THR / kWave];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;   // a row the launch added past the full-card cliff (r4d_cliff_rows)
    uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    const uint16_t* __restrict__ ar = a + (size_t)m * a_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;

    float ss = 0.0f;
    if constexpr (THR == kR4dSumLanes) {
        for (uint32_t i = threadIdx.x; i < n; i += THR) {
            const uint16_t h = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(ar[i]));
            xr[i] = h;
            const float v = bf16_to_f32(h);
            ss += v * v;
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += THR)
            xr[i] = f32_to_bf16(bf16_to_f32(xr[i]) + bf16_to_f32(ar[i]));
        __syncthreads();
        ss = r4d_lanes_sumsq(xr, n, [](uint16_t h) { return bf16_to_f32(h); });
    }
    ss = block_sum<THR / kWave>(ss, lds);
    const float s = rsqrtf(ss / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += THR) {
        const float g = !w ? 1.0f : WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * s * (g + wadd) * mult);
    }
}

#define R4D_ARN_PARAMS uint16_t* __restrict__ x, const uint16_t* __restrict__ a,                  \
    const void* __restrict__ w, uint16_t* __restrict__ y, uint32_t n, float eps, float wadd,     \
    float mult, uint32_t x_ld, uint32_t a_ld, uint32_t y_ld, uint32_t M
template <bool WF32, uint32_t THR>
__global__ __launch_bounds__(THR) void add_rmsnorm_kernel(R4D_ARN_PARAMS) {
    add_rmsnorm_body<WF32, THR>(x, a, w, y, n, eps, wadd, mult, x_ld, a_ld, y_ld, M);
}
template <bool WF32, uint32_t THR>
__global__ __launch_bounds__(THR) void r4dchain_add_rmsnorm(R4D_ARN_PARAMS) {
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait_vec(rec);
    add_rmsnorm_body<WF32, THR>(x, a, w, y, n, eps, wadd, mult, x_ld, a_ld, y_ld, M);
    if (found) r4d_chain_done(rec);
}
#undef R4D_ARN_PARAMS

// ---------------------------------------------------------------------------- rmsnorm_p
// ref_rmsnorm_p: y = x * rsqrt(mean(x^2) + eps), rmsnorm with no gain. Gemma's attention applies
// it to V (llama.cpp's ggml_rms_norm(V, eps)), which has no checkpoint gain. Accumulates exactly as
// rmsnorm does, so the two agree bit for bit where rmsnorm's gain is one.
__global__ __launch_bounds__(kThreads) void rmsnorm_p_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint32_t n, float eps, uint32_t x_ld, uint32_t y_ld, uint32_t M) {
    __shared__ float lds[kThreads / kWave];
    const uint32_t m = blockIdx.x;
    if (m >= M) return;   // a row the launch added past the full-card cliff (r4d_cliff_rows)
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) { const float v = bf16_to_f32(xr[i]); ss += v * v; }
    ss = block_sum<kThreads / kWave>(ss, lds);
    const float s = rsqrtf(ss / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += kThreads)
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * s);
}

// ---------------------------------------------------------------------------- add / mul
// ref_add / ref_mul with one broadcast rule: an operand of exactly n elements against an output of
// rows*n broadcasts along rows; nothing else broadcasts, so shape bugs are not hidden.
// `b_step` 0 reads one element per row; with b_ld 0 too, a scalar for the whole op. `div` (add
// only) divides the sum after its rounding and rounds again, the last step of a mean summed
// pairwise; 1 is the plain sum.
//
// r4dchain_binary is the chained form (r4d_chain.h), taken at decode heights.
#define R4D_BIN_PARAMS                                                                           \
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, uint16_t* __restrict__ y,    \
    uint32_t n, uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, int mul, uint32_t b_step, float div
__device__ __forceinline__ void binary_body(R4D_BIN_PARAMS) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ ar = a + (size_t)m * a_ld;
    const uint16_t* __restrict__ br = b + (size_t)m * b_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        const float u = bf16_to_f32(ar[i]), v = bf16_to_f32(br[i * b_step]);
        float r = mul ? u * v : u + v;
        if (div != 1.0f) r = bf16_to_f32(f32_to_bf16(r)) / div;
        yr[i] = f32_to_bf16(r);
    }
}
__global__ __launch_bounds__(kThreads) void binary_kernel(R4D_BIN_PARAMS) {
    binary_body(a, b, y, n, a_ld, b_ld, y_ld, mul, b_step, div);
}
__global__ __launch_bounds__(kThreads) void r4dchain_binary(R4D_BIN_PARAMS) {
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait_vec(rec);
    binary_body(a, b, y, n, a_ld, b_ld, y_ld, mul, b_step, div);
    if (found) r4d_chain_done(rec);
}
#undef R4D_BIN_PARAMS

// The f32 form (a video decoder's residual stream, a vocoder's branch mean), with the same
// broadcast rule and `div`. Flat over the M x n extent: a vocoder's last stages are a few channels
// over a million rows, which a workgroup a row would leave mostly idle. `y` may be `a` (an
// in-place residual): each element is read before it is written, by the same thread.
__global__ __launch_bounds__(kThreads) void binary_f32_kernel(
    const float* __restrict__ a, const float* __restrict__ b, float* y, uint32_t n,
    uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, int mul, uint32_t b_step, float div,
    uint64_t total) {
    for (uint64_t t = (uint64_t)blockIdx.x * kThreads + threadIdx.x; t < total;
         t += (uint64_t)gridDim.x * kThreads) {
        const uint64_t m = t / n;
        const uint32_t i = (uint32_t)(t - m * n);
        const float u = a[m * a_ld + i], v = b[m * b_ld + (size_t)i * b_step];
        float r = mul ? u * v : u + v;
        if (div != 1.0f) r = r / div;
        y[m * y_ld + i] = r;
    }
}

// ref_add / ref_mul over int32 (a drafter's ids and positions), computed as libref computes them:
// each operand read as f32, the f32 sum (or product), `div` applied to that rounded back to int32,
// then st_dt's integer store -- round to nearest even, saturate to [-2^31, 2^31 - 1], NaN to 0.
// Not a wrapping integer add: identical to one while |a|, |b| and |a + b| stay below 2^24.
__device__ __forceinline__ float i32_sat_round(float v) {
    if (v != v) return 0.0f;
    const float r = rintf(v);
    return r < -0x1p31f ? -0x1p31f : (r > 0x1p31f ? 0x1p31f : r);
}
__global__ __launch_bounds__(kThreads) void binary_i32_kernel(
    const int32_t* __restrict__ a, const int32_t* __restrict__ b, int32_t* y, uint32_t n,
    uint32_t a_ld, uint32_t b_ld, uint32_t y_ld, int mul, float div, uint64_t total) {
    for (uint64_t t = (uint64_t)blockIdx.x * kThreads + threadIdx.x; t < total;
         t += (uint64_t)gridDim.x * kThreads) {
        const uint64_t m = t / n;
        const uint32_t i = (uint32_t)(t - m * n);
        const float u = (float)a[m * a_ld + i], v = (float)b[m * b_ld + i];
        float r = mul ? u * v : u + v;
        if (div != 1.0f) r = i32_sat_round(r) / div;
        const float q = i32_sat_round(r);
        y[m * y_ld + i] = q >= 0x1p31f ? INT32_MAX : (int32_t)q;
    }
}

// ref_mul_weight over an f32 weight (a layer scale kept f32): y = x * w, one row of n elements
// broadcast down the rows, or with `w_step` 0 one element for the whole op.
__global__ __launch_bounds__(kThreads) void mul_wf32_kernel(
    const uint16_t* __restrict__ x, const float* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t n, uint32_t x_ld, uint32_t y_ld, uint32_t w_step) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads)
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * w[i * w_step]);
}

// ref_mul_weight into an f32 output (a layer scale on a branch about to join an f32 residual):
// x bf16 or f32, the weight bf16 or f32, the product rounded once to f32. Flat, as the f32 binary.
template <typename TX, typename TW>
__global__ __launch_bounds__(kThreads) void mul_weight_f32_kernel(
    const TX* __restrict__ x, const TW* __restrict__ w, float* __restrict__ y, uint32_t n,
    uint32_t x_ld, uint32_t y_ld, uint32_t w_step, uint64_t total) {
    for (uint64_t t = (uint64_t)blockIdx.x * kThreads + threadIdx.x; t < total;
         t += (uint64_t)gridDim.x * kThreads) {
        const uint64_t m = t / n;
        const uint32_t i = (uint32_t)(t - m * n);
        y[m * y_ld + i] = act_f32(x[m * x_ld + i]) * act_f32(w[(size_t)i * w_step]);
    }
}

// ---------------------------------------------------------------------------- sigmoid
// ref_sigmoid, its own op so the selector can name a gated attention's sigmoid(gate).
//
// Row-wise with a pitch because the operand is a column slice: the gate is the second half of each
// head of an interleaved [tokens, heads, 2*head_dim] projection, `n` wide inside a stride of 2n.
//
// r4dchain_sigmoid is the chained form (r4d_chain.h), taken at decode heights.
#define R4D_SIG_PARAMS                                                                           \
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y, uint32_t n, uint32_t x_ld,         \
    uint32_t y_ld
__device__ __forceinline__ void sigmoid_body(R4D_SIG_PARAMS) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads)
        yr[i] = f32_to_bf16(1.0f / (1.0f + expf(-bf16_to_f32(xr[i]))));
}
__global__ __launch_bounds__(kThreads) void sigmoid_kernel(R4D_SIG_PARAMS) {
    sigmoid_body(x, y, n, x_ld, y_ld);
}
__global__ __launch_bounds__(kThreads) void r4dchain_sigmoid(R4D_SIG_PARAMS) {
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait_vec(rec);
    sigmoid_body(x, y, n, x_ld, y_ld);
    if (found) r4d_chain_done(rec);
}
#undef R4D_SIG_PARAMS

// ---------------------------------------------------------------------------- logit_softcap
// ref_logit_softcap: y = cap * tanh(x / cap), the final-logit softcap. Row-wise with a pitch like
// sigmoid; on a contiguous buffer x_ld == n.
//
// A row is spread over gridDim.y blocks: it is a vocabulary shard (65536 wide at Gemma 4's tp 4)
// and decode has few rows, so one block per row leaves most CUs idle (~85 us at one row on an
// R9700). Elementwise, so the split changes no bits.
__global__ __launch_bounds__(kThreads) void logit_softcap_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        yr[i] = f32_to_bf16(cap * tanhf(bf16_to_f32(xr[i]) / cap));
}

/* The f32 leg, for logits the gemm writes as f32. Same shape as the bf16 leg, with no rounding. */
__global__ __launch_bounds__(kThreads) void logit_softcap_kernel_f32(
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const float* __restrict__ xr = x + (size_t)m * x_ld;
    float* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        yr[i] = cap * tanhf(xr[i] / cap);
}

/* The chained forms of both legs (RadKernelChainFn): the same loop between the wait and the add. */
__global__ __launch_bounds__(kThreads) void r4dchain_logit_softcap(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait_vec(rec);
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        yr[i] = f32_to_bf16(cap * tanhf(bf16_to_f32(xr[i]) / cap));
    if (found) r4d_chain_done(rec);
}
__global__ __launch_bounds__(kThreads) void r4dchain_logit_softcap_f32(
    const float* __restrict__ x, float* __restrict__ y,
    uint32_t n, float cap, uint32_t x_ld, uint32_t y_ld) {
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait_vec(rec);
    const uint32_t m = blockIdx.x;
    const float* __restrict__ xr = x + (size_t)m * x_ld;
    float* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads)
        yr[i] = cap * tanhf(xr[i] / cap);
    if (found) r4d_chain_done(rec);
}

/* Blocks per softcap row: eight elements a thread, at most 64 blocks. */
static uint32_t softcap_blocks_per_row(int n) {
    uint32_t b = (uint32_t)((n + kThreads * 8 - 1) / (kThreads * 8));
    return b < 1 ? 1 : (b > 64 ? 64 : b);
}

// ---------------------------------------------------------------------------- multimax
// ERNIE-5.5 piecewise polynomial logit activation evaluated in f32:
//   y = x + t0*ReLU(r0 - x) + t1*ReLU(x - r1) + t2*ReLU(r2 - x)^2 + t3*ReLU(x - r3)^2
// Safe when y aliases x (in-place).
static __device__ __forceinline__ float multimax_ld(const float* p, uint32_t i) { return p[i]; }
static __device__ __forceinline__ float multimax_ld(const uint16_t* p, uint32_t i) {
    return bf16_to_f32(p[i]);
}
static __device__ __forceinline__ void multimax_st(float* p, uint32_t i, float v) { p[i] = v; }
static __device__ __forceinline__ void multimax_st(uint16_t* p, uint32_t i, float v) {
    p[i] = f32_to_bf16(v);
}

template <class T>
__global__ __launch_bounds__(kThreads) void multimax_kernel(
    const T* x, const void* __restrict__ r_ptr, uint32_t r_dt,
    const void* __restrict__ t_ptr, uint32_t t_dt,
    T* y, uint32_t n, uint32_t x_ld, uint32_t y_ld) {
    auto ld4 = [](const void* p, uint32_t dt, int i) -> float {
        return dt == RAD_F32 ? ((const float*)p)[i] : bf16_to_f32(((const uint16_t*)p)[i]);
    };
    const float r0 = ld4(r_ptr, r_dt, 0), r1 = ld4(r_ptr, r_dt, 1);
    const float r2 = ld4(r_ptr, r_dt, 2), r3 = ld4(r_ptr, r_dt, 3);
    const float t0 = ld4(t_ptr, t_dt, 0), t1 = ld4(t_ptr, t_dt, 1);
    const float t2 = ld4(t_ptr, t_dt, 2), t3 = ld4(t_ptr, t_dt, 3);
    const uint32_t m = blockIdx.x;
    const T* xr = x + (size_t)m * x_ld;
    T* yr = y + (size_t)m * y_ld;
    for (uint32_t i = blockIdx.y * kThreads + threadIdx.x; i < n; i += gridDim.y * kThreads) {
        const float v = multimax_ld(xr, i);
        const float d0 = fmaxf(0.0f, r0 - v);
        const float d1 = fmaxf(0.0f, v - r1);
        const float d2 = fmaxf(0.0f, r2 - v);
        const float d3 = fmaxf(0.0f, v - r3);
        multimax_st(yr, i, v + t0 * d0 + t1 * d1 + t2 * d2 * d2 + t3 * d3 * d3);
    }
}

// ---------------------------------------------------------------------------- scale
// ref_scale: y = x * s, s a [1] weight broadcast over every element (Gemma's per-layer scalar on
// the residual stream). Row-wise with a pitch like sigmoid. The scalar is loaded once per block;
// it is f32 or bf16 (the checkpoint's layer_scalar is bf16), selected by `s_dt`.
__global__ __launch_bounds__(kThreads) void scale_kernel(
    const uint16_t* __restrict__ x, const void* __restrict__ s, uint32_t s_dt,
    uint16_t* __restrict__ y, uint32_t n, uint32_t x_ld, uint32_t y_ld) {
    const uint32_t m = blockIdx.x;
    const float sv = (s_dt == RAD_F32) ? ((const float*)s)[0] : bf16_to_f32(((const uint16_t*)s)[0]);
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads)
        yr[i] = f32_to_bf16(bf16_to_f32(xr[i]) * sv);
}

// ---------------------------------------------------------------------------- silu_mul
// ref_silu_mul: y[.., i] = silu(gu[.., i]) * gu[.., n + i]. The gate is the first half, the order in
// which rad-convert fuses gate_proj and up_proj.
//
// A row is split over grid.y, kSiluPer elements per thread, so decode's few rows use more than a
// few workgroups. A thread's loads are unconditional (a column past the row reads the last element
// and its store is dropped), so all are in flight at once.
//
// r4dchain_silu_mul is the chained form (r4d_chain.h), taken up to a decode step's routed slots.
constexpr uint32_t kSiluPer = 4;
#define R4D_SM_PARAMS                                                                            \
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y, uint32_t n, uint32_t gu_ld,       \
    uint32_t y_ld
__device__ __forceinline__ void silu_mul_body(R4D_SM_PARAMS) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ gr = gu + (size_t)m * gu_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    const uint32_t i0 = blockIdx.y * (kSiluPer * kThreads) + threadIdx.x;
    uint16_t gv[kSiluPer], uv[kSiluPer];
#pragma unroll
    for (uint32_t u = 0; u < kSiluPer; ++u) {
        const uint32_t i = i0 + u * kThreads, ic = i < n ? i : n - 1u;
        gv[u] = gr[ic];
        uv[u] = gr[n + ic];
    }
#pragma unroll
    for (uint32_t u = 0; u < kSiluPer; ++u) {
        const uint32_t i = i0 + u * kThreads;
        const float g = bf16_to_f32(gv[u]);
        if (i < n) yr[i] = f32_to_bf16((g / (1.0f + expf(-g))) * bf16_to_f32(uv[u]));
    }
}
__global__ __launch_bounds__(kThreads) void silu_mul_kernel(R4D_SM_PARAMS) {
    silu_mul_body(gu, y, n, gu_ld, y_ld);
}
__global__ __launch_bounds__(kThreads) void r4dchain_silu_mul(R4D_SM_PARAMS) {
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait_vec(rec);
    silu_mul_body(gu, y, n, gu_ld, y_ld);
    if (found) r4d_chain_done(rec);
}
#undef R4D_SM_PARAMS

// ---------------------------------------------------------------------------- gelu_mul
// ref_gelu_mul: y[.., i] = gelu_tanh(gu[.., i]) * gu[.., n + i], gate first as in silu_mul. The tanh
// GELU (gemma's gelu_pytorch_tanh), not erf, with the same constants as the gemm_nt_bias
// "gelu_tanh" epilogue so the two agree bit for bit.
// r4dchain_gelu_mul is the chained form (r4d_chain.h), taken at decode heights.
#define R4D_GM_PARAMS                                                                            \
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ y, uint32_t n, uint32_t gu_ld,        \
    uint32_t y_ld
__device__ __forceinline__ void gelu_mul_body(R4D_GM_PARAMS) {
    const uint32_t m = blockIdx.x;
    const uint16_t* __restrict__ gr = gu + (size_t)m * gu_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        const float g = bf16_to_f32(gr[i]);
        const float k0 = 0.7978845608028654f, k1 = 0.044715f;
        const float gelu = 0.5f * g * (1.0f + tanhf(k0 * (g + k1 * g * g * g)));
        yr[i] = f32_to_bf16(gelu * bf16_to_f32(gr[n + i]));
    }
}
__global__ __launch_bounds__(kThreads) void gelu_mul_kernel(R4D_GM_PARAMS) {
    gelu_mul_body(gu, y, n, gu_ld, y_ld);
}
__global__ __launch_bounds__(kThreads) void r4dchain_gelu_mul(R4D_GM_PARAMS) {
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait_vec(rec);
    gelu_mul_body(gu, y, n, gu_ld, y_ld);
    if (found) r4d_chain_done(rec);
}
#undef R4D_GM_PARAMS

// ---------------------------------------------------------------------------- rope
// ref_rope, in place over a fused [n_head + 2*n_head_kv] head row; the trailing V heads are left
// alone, which is why the op takes the fused projection.
//
// NeoX pairs element i with i + rot/2; GPT-J pairs 2i with 2i+1. The checkpoint decides, and the
// wrong choice yields fluent text with broken positions. With one position component per token,
// mrope is bit-identical to neox (rad_block_attn_gated.h), so the shim maps it.
//
// Partial rotary: `rot` may be less than head_dim (64 of 256 here) and the tail is untouched. The
// base ladder's exponent divides by `den`: `rot` for `rotary` (default), `head_dim` for `head`
// (the proportional variant).
//
// One thread per pair: two loads and two stores, no reduction, no LDS.
//
// Multi-component modes (ref_rope's rope_freqs): `mode` 2 mrope, 3 imrope, 4 axial, up to three
// sections, with component c of token m at pos[c * plane + m]. `plane` 0 is the one-component
// form, where every mode is neox.
__device__ __forceinline__ int rope_comp(int mode, uint32_t i, const int* sec, int n_sec,
                                         uint32_t* j) {
    *j = i;
    if (mode == 3) {
        if (i % 3 == 1 && (int)i < 3 * sec[1]) return 1;
        if (i % 3 == 2 && (int)i < 3 * sec[2]) return 2;
        return 0;
    }
    int c = 0, start = 0;
    while (c + 1 < n_sec && (int)i >= start + sec[c]) { start += sec[c]; ++c; }
    *j = i - (uint32_t)start;
    return c;
}

// r4dchain_rope is the chained form (r4d_chain.h), taken at decode heights.
#define R4D_ROPE_PARAMS                                                                          \
    uint16_t* __restrict__ qkv, const int32_t* __restrict__ pos, uint32_t head_dim,              \
    uint32_t n_rope_heads, uint32_t rot, uint32_t nfreq, int den, int gptj, float theta,         \
    float rscale, uint32_t row_pitch, int mode, int s0, int s1, int s2, int n_sec,               \
    uint32_t plane, RadYarn yarn, RadLlama3 l3, uint32_t rot_off, int inverse
#define R4D_ROPE_ARGS                                                                            \
    qkv, pos, head_dim, n_rope_heads, rot, nfreq, den, gptj, theta, rscale, row_pitch, mode, s0, \
    s1, s2, n_sec, plane, yarn, l3, rot_off, inverse
__device__ __forceinline__ void rope_body(R4D_ROPE_PARAMS) {
    const uint32_t m = blockIdx.x;
    const uint32_t half = rot / 2;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = (float)pos[m] / div;
    const int sec[3] = { s0, s1, s2 };

    for (uint32_t t = threadIdx.x + blockIdx.y * kThreads; t < n_rope_heads * half;
         t += kThreads * gridDim.y) {
        const uint32_t h = t / half, i = t % half;
        uint16_t* __restrict__ hd = qkv + (size_t)m * row_pitch + (size_t)h * head_dim + rot_off;
        float inv = 1.0f / powf(theta, (float)(2 * i) / (float)den);
        float p = p0;
        if (plane) {
            uint32_t j = i;
            const int c = rope_comp(mode, i, sec, n_sec, &j);
            p = (float)pos[(size_t)c * plane + m] / div;
            if (mode == 4)
                inv = 1.0f / powf(theta, (float)(2 * j) / (float)(2 * sec[c]));
        }
        inv = yarn.frequency(inv, (int)i);
        inv = l3.frequency(inv);
        /* The proportional ladder rotates the whole head with every frequency past nfreq zero
         * (HF's _compute_proportional_rope_parameters): pair i is (i, i + head_dim/2), and pairs
         * past nfreq turn by 0 (cos 1, sin 0), returning the value exactly. */
        if (i >= nfreq) inv = 0.0f;
        const float ang = p * inv;
        float c, s;
        sincosf(ang, &s, &c);
        if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
        if (inverse) s = -s;
        const uint32_t i0 = gptj ? 2 * i : i;
        const uint32_t i1 = gptj ? 2 * i + 1 : i + half;
        const float x0 = bf16_to_f32(hd[i0]), x1 = bf16_to_f32(hd[i1]);
        hd[i0] = f32_to_bf16(x0 * c - x1 * s);
        hd[i1] = f32_to_bf16(x0 * s + x1 * c);
    }
}
__global__ __launch_bounds__(kThreads) void rope_kernel(R4D_ROPE_PARAMS) {
    rope_body(R4D_ROPE_ARGS);
}
__global__ __launch_bounds__(kThreads) void r4dchain_rope(R4D_ROPE_PARAMS) {
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait(rec);
    rope_body(R4D_ROPE_ARGS);
    if (found) r4d_chain_done(rec);
}
#undef R4D_ROPE_ARGS
#undef R4D_ROPE_PARAMS

// The same rotary at prefill row counts with each (token, pair) angle computed once. rope_kernel
// gives every (head, pair) its own thread, which recomputes powf and the accurate sincosf for every
// head; the angle depends on the token and the pair alone, so at 32 heads 31 of 32 evaluations are
// repeats (q at 408 tokens: ~50 us on gfx1200). Here a thread owns one pair of one token and turns
// that pair in every head. Byte-identical: the angle, cos and sin are rope_kernel's expressions on
// the same inputs, and each head's two stores are its.
__global__ __launch_bounds__(kThreads) void rope_rows_kernel(
    uint16_t* __restrict__ qkv, const int32_t* __restrict__ pos, uint32_t M,
    uint32_t head_dim, uint32_t n_rope_heads, uint32_t rot, uint32_t nfreq, int den, int gptj,
    float theta, float rscale, uint32_t row_pitch,
    int mode, int s0, int s1, int s2, int n_sec, uint32_t plane, RadYarn yarn, RadLlama3 l3,
    uint32_t rot_off, int inverse) {
    const uint32_t half = rot / 2;
    const uint32_t rpb = kThreads / half;                 // rows a block; half <= kThreads
    const uint32_t m = blockIdx.x * rpb + threadIdx.x / half, i = threadIdx.x % half;
    if (threadIdx.x >= rpb * half || m >= M) return;
    const float div = rscale != 0.0f ? rscale : 1.0f;
    const float p0 = (float)pos[m] / div;
    const int sec[3] = { s0, s1, s2 };

    float inv = 1.0f / powf(theta, (float)(2 * i) / (float)den);
    float p = p0;
    if (plane) {
        uint32_t j = i;
        const int c = rope_comp(mode, i, sec, n_sec, &j);
        p = (float)pos[(size_t)c * plane + m] / div;
        if (mode == 4)
            inv = 1.0f / powf(theta, (float)(2 * j) / (float)(2 * sec[c]));
    }
    inv = yarn.frequency(inv, (int)i);
    inv = l3.frequency(inv);
    if (i >= nfreq) inv = 0.0f;
    const float ang = p * inv;
    float c, s;
    sincosf(ang, &s, &c);
    if (yarn.factor != 0.0f) { c *= yarn.magnitude; s *= yarn.magnitude; }
    if (inverse) s = -s;
    const uint32_t i0 = gptj ? 2 * i : i;
    const uint32_t i1 = gptj ? 2 * i + 1 : i + half;
    uint16_t* __restrict__ row = qkv + (size_t)m * row_pitch;
    for (uint32_t h = 0; h < n_rope_heads; ++h) {
        uint16_t* __restrict__ hd = row + (size_t)h * head_dim + rot_off;
        const float x0 = bf16_to_f32(hd[i0]), x1 = bf16_to_f32(hd[i1]);
        hd[i0] = f32_to_bf16(x0 * c - x1 * s);
        hd[i1] = f32_to_bf16(x0 * s + x1 * c);
    }
}

// ---------------------------------------------------------------------------- kv_store
// ref_kv_store. The paged layout every kernel in this project shares:
//
//     kv_cache[num_blocks, kv_heads, block_size, 2 * head_dim]
//
// K then V inside a slot: key element d at [..., d], value element d at [..., head_dim + d]. A flat
// slot index (`slot_mapping`) splits into block = slot / block_size, offset = slot % block_size. A
// negative slot is padding and stores nothing.
// The body: a padding row's block returns early, so the chained form (r4dchain_kv_store,
// r4d_chain.h; taken at decode heights) wraps it.
#define R4D_KVS_PARAMS                                                                           \
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,                              \
    const int32_t* __restrict__ slot, uint16_t* __restrict__ kv, uint32_t head_dim,              \
    uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks, uint32_t k_ld, uint32_t v_ld
__device__ __forceinline__ void kv_store_body(R4D_KVS_PARAMS) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const size_t slot_base = ((size_t)blk * kv_heads * block_size + (size_t)off) * 2 * head_dim;
    const size_t head_step = (size_t)block_size * 2 * head_dim;

    for (uint32_t j = threadIdx.x; j < kv_heads * head_dim; j += kThreads) {
        const uint32_t h = j / head_dim, d = j % head_dim;
        uint16_t* __restrict__ c = kv + slot_base + (size_t)h * head_step;
        c[d]            = k[(size_t)t * k_ld + j];
        c[head_dim + d] = v[(size_t)t * v_ld + j];
    }
}
__global__ __launch_bounds__(kThreads) void kv_store_kernel(R4D_KVS_PARAMS) {
    kv_store_body(k, v, slot, kv, head_dim, kv_heads, block_size, n_blocks, k_ld, v_ld);
}
__global__ __launch_bounds__(kThreads) void r4dchain_kv_store(R4D_KVS_PARAMS) {
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait(rec);
    kv_store_body(k, v, slot, kv, head_dim, kv_heads, block_size, n_blocks, k_ld, v_ld);
    if (found) r4d_chain_done(rec);
}
#undef R4D_KVS_PARAMS

// The same scatter into an E4M3 cache: the write side of the fp8kv attention family and its
// `k_descale` / `v_descale` operands.
//
// The scale is a caller constant: the reader's descale is indexed `[seq * kv_heads + kv_head]`
// (r4d.h), one number per sequence, so it cannot depend on the token written. vLLM has the same
// contract and defaults both scales to 1.0, where the store is a plain E4M3 round of the bf16.
//
// Four columns per thread: two v_cvt_pk_fp8_f32 fill one dword, stored at once. The entry point
// requires head_dim % 4 == 0, so a group never straddles two heads.
__global__ __launch_bounds__(kThreads) void kv_store_fp8_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks,
    uint32_t k_ld, uint32_t v_ld, float k_inv, float v_inv) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const size_t slot_base = ((size_t)blk * kv_heads * block_size + (size_t)off) * 2 * head_dim;
    const size_t head_step = (size_t)block_size * 2 * head_dim;

    for (uint32_t j = threadIdx.x * 4u; j < kv_heads * head_dim; j += kThreads * 4u) {
        const uint32_t h = j / head_dim, d = j % head_dim;
        uint8_t* __restrict__ c = kv + slot_base + (size_t)h * head_step;
        float kf[4], vf[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            kf[e] = bf16_to_f32(k[(size_t)t * k_ld + j + (uint32_t)e]) * k_inv;
            vf[e] = bf16_to_f32(v[(size_t)t * v_ld + j + (uint32_t)e]) * v_inv;
        }
        // Clamped because v_cvt_pk_fp8_f32 returns NaN for out-of-range input instead of
        // saturating (as in quant_act_fp8).
        int pk = 0, pv = 0;
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(kf[0], -448.0f), 448.0f),
                                             fminf(fmaxf(kf[1], -448.0f), 448.0f), pk, false);
        pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(kf[2], -448.0f), 448.0f),
                                             fminf(fmaxf(kf[3], -448.0f), 448.0f), pk, true);
        pv = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vf[0], -448.0f), 448.0f),
                                             fminf(fmaxf(vf[1], -448.0f), 448.0f), pv, false);
        pv = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vf[2], -448.0f), 448.0f),
                                             fminf(fmaxf(vf[3], -448.0f), 448.0f), pv, true);
        *(uint32_t*)(c + d)            = (uint32_t)pk;
        *(uint32_t*)(c + head_dim + d) = (uint32_t)pv;
    }
}

// The store of a streamed KV group (docs/OPS.md "kv_store_streamed"): kv_store into the group's
// two copies. A token's k and v go to its block's row of the host mirror always, and to the ring at
// `res[block]` only when that block is resident; both planes have the same row pitch, so one offset
// serves both. libref refuses a slot past the id space or a map entry outside [-1, slots); a kernel
// cannot return a status, so here such a token stores nothing and such an entry reads as absent
// (the mirror is still written and the resolve refuses the step). A legal call is bit-identical to
// the reference.
template <int BF16>
__global__ __launch_bounds__(kThreads) void kv_store_streamed_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    const int32_t* __restrict__ res, uint8_t* __restrict__ host,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,
    uint32_t k_ld, uint32_t v_ld, float k_inv, float v_inv) {
    const uint32_t t = blockIdx.x;
    const int32_t s = slot[t];
    if (s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    if (blk >= blocks) return;
    /* Both planes are byte planes of the same paged layout; a bf16 element is two bytes, so every
     * offset and pitch doubles while the row arithmetic stays one expression. */
    const size_t EB = BF16 ? 2 : 1;
    const size_t row = (size_t)kv_heads * block_size * 2 * head_dim * EB;
    const size_t so  = (size_t)off * 2 * head_dim * EB;
    uint8_t* const m = host + (size_t)blk * row + so;
    const int32_t sl = res[blk];
    /* A map entry outside [-1, slots) is not an address: treat it as absent. */
    uint8_t* const c = (sl >= 0 && (uint32_t)sl < slots) ? kv + (size_t)sl * row + so : nullptr;
    const size_t head_step = (size_t)block_size * 2 * head_dim * EB;

    for (uint32_t j = threadIdx.x * 4u; j < kv_heads * head_dim; j += kThreads * 4u) {
        const uint32_t h = j / head_dim, d = j % head_dim;
        uint8_t* const mrow = m + (size_t)h * head_step;
        uint8_t* const crow = c ? c + (size_t)h * head_step : nullptr;
        float kf[4], vf[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            kf[e] = bf16_to_f32(k[(size_t)t * k_ld + j + (uint32_t)e]) * k_inv;
            vf[e] = bf16_to_f32(v[(size_t)t * v_ld + j + (uint32_t)e]) * v_inv;
        }
        if constexpr (BF16) {
            /* kv_store_bf16's bytes: the value itself, no descales (k_inv/v_inv are 1). */
            uint16_t* const mk = (uint16_t*)mrow;
            uint16_t* const mv = (uint16_t*)(mrow + (size_t)head_dim * 2);
            uint16_t* const ck = crow ? (uint16_t*)crow : nullptr;
            uint16_t* const cv = crow ? (uint16_t*)(crow + (size_t)head_dim * 2) : nullptr;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const uint16_t kb = f32_to_bf16(kf[e]), vb = f32_to_bf16(vf[e]);
                mk[d + e] = kb;
                mv[d + e] = vb;
                if (ck) { ck[d + e] = kb; cv[d + e] = vb; }
            }
        } else {
            int pk = 0, pv = 0;
            pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(kf[0], -448.0f), 448.0f),
                                                 fminf(fmaxf(kf[1], -448.0f), 448.0f), pk, false);
            pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(kf[2], -448.0f), 448.0f),
                                                 fminf(fmaxf(kf[3], -448.0f), 448.0f), pk, true);
            pv = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vf[0], -448.0f), 448.0f),
                                                 fminf(fmaxf(vf[1], -448.0f), 448.0f), pv, false);
            pv = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(vf[2], -448.0f), 448.0f),
                                                 fminf(fmaxf(vf[3], -448.0f), 448.0f), pv, true);
            *(uint32_t*)(mrow + d)        = (uint32_t)pk;
            *(uint32_t*)(mrow + head_dim + d) = (uint32_t)pv;
            if (crow) {
                *(uint32_t*)(crow + d)        = (uint32_t)pk;
                *(uint32_t*)(crow + head_dim + d) = (uint32_t)pv;
            }
        }
    }
}

// The int8 store (abi/rad_builder.h): a head's K and its V each as int8 codes against one f16
// scale, the head's absmax / 127, written after the codes. One workgroup a (token, head) and one
// dim a lane, so the absmax is a block reduction through LDS. The scale is rounded to f16 first
// and the codes are taken against the rounded value, which is what a reader multiplies by; it is
// clamped so 127 times it stays an f16. An all-zero head stores scale 0 and codes 0.
//
// kv_i8_quant is a lane's part of that: its K and V codes and the head's two scales. It holds the
// block's barrier, so every lane of the block calls it, a padding row's included.
struct KvI8 { uint8_t k, v; uint16_t ks, vs; };
__device__ __forceinline__ KvI8 kv_i8_quant(const uint16_t* __restrict__ k,
                                            const uint16_t* __restrict__ v, uint32_t head_dim,
                                            uint32_t k_ld, uint32_t v_ld, float (*s_m)[32]) {
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const bool in = d < head_dim;
    const float kf = in ? bf16_to_f32(k[(size_t)t * k_ld + (size_t)h * head_dim + d]) : 0.0f;
    const float vf = in ? bf16_to_f32(v[(size_t)t * v_ld + (size_t)h * head_dim + d]) : 0.0f;
    float km = r4d_wave_max(fabsf(kf)), vm = r4d_wave_max(fabsf(vf));
    if ((d & 31u) == 0u) { s_m[0][d >> 5] = km; s_m[1][d >> 5] = vm; }
    __syncthreads();
    km = 0.0f; vm = 0.0f;
    for (uint32_t w = 0; w < blockDim.x / 32u; ++w) {
        km = fmaxf(km, s_m[0][w]);
        vm = fmaxf(vm, s_m[1][w]);
    }
    const __fp16 k16 = (__fp16)fminf(km / 127.0f, 515.0f);
    const __fp16 v16 = (__fp16)fminf(vm / 127.0f, 515.0f);
    const float ksc = (float)k16, vsc = (float)v16;
    const float kr = ksc > 0.0f ? rintf(kf / ksc) : 0.0f;
    const float vr = vsc > 0.0f ? rintf(vf / vsc) : 0.0f;
    KvI8 q;
    q.k  = (uint8_t)(int8_t)(int)fminf(fmaxf(kr, -127.0f), 127.0f);
    q.v  = (uint8_t)(int8_t)(int)fminf(fmaxf(vr, -127.0f), 127.0f);
    q.ks = __builtin_bit_cast(uint16_t, k16);
    q.vs = __builtin_bit_cast(uint16_t, v16);
    return q;
}
// A lane's bytes into a token's row of a head.
__device__ __forceinline__ void kv_i8_put(uint8_t* __restrict__ c, uint32_t head_dim, KvI8 q) {
    const uint32_t d = threadIdx.x;
    c[d]            = q.k;
    c[head_dim + d] = q.v;
    if (d == 0u) {
        *(uint16_t*)(c + 2 * head_dim)     = q.ks;
        *(uint16_t*)(c + 2 * head_dim + 2) = q.vs;
    }
}

// The body takes the block's reduction table from the kernel that calls it; it is a function
// because a padding row's block returns early and the chained form (r4dchain_kv_store_i8,
// r4d_chain.h, taken at decode heights) must still add to its queue's counter.
#define R4D_KVI_PARAMS                                                                           \
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,                              \
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv, uint32_t head_dim,               \
    uint32_t kv_heads, uint32_t block_size, uint32_t n_blocks, uint32_t k_ld, uint32_t v_ld
#define R4D_KVI_ARGS k, v, slot, kv, head_dim, kv_heads, block_size, n_blocks, k_ld, v_ld
__device__ __forceinline__ void kv_store_i8_body(R4D_KVI_PARAMS, float (*s_m)[32]) {
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const KvI8 q = kv_i8_quant(k, v, head_dim, k_ld, v_ld, s_m);
    const int32_t s = slot[t];
    if (d >= head_dim || s < 0 || (uint32_t)s / block_size >= n_blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const size_t row = 2 * (size_t)head_dim + 4;
    kv_i8_put(kv + (((size_t)blk * kv_heads + h) * block_size + off) * row, head_dim, q);
}
__global__ __launch_bounds__(1024) void kv_store_i8_kernel(R4D_KVI_PARAMS) {
    __shared__ float s_m[2][32];
    kv_store_i8_body(R4D_KVI_ARGS, s_m);
}
__global__ __launch_bounds__(1024) void r4dchain_kv_store_i8(R4D_KVI_PARAMS) {
    __shared__ float s_m[2][32];
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait(rec);
    kv_store_i8_body(R4D_KVI_ARGS, s_m);
    if (found) r4d_chain_done(rec);
}
#undef R4D_KVI_ARGS
#undef R4D_KVI_PARAMS

// The int8 store of a streamed group: kv_store_i8's bytes to the token's row of its block in the
// host mirror always, and to the ring at `res[block]` when that block is resident. A slot past the
// id space stores nothing and a map entry outside [-1, slots) reads as absent, as in
// kv_store_streamed_kernel.
__global__ __launch_bounds__(1024) void kv_store_streamed_i8_kernel(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    const int32_t* __restrict__ res, uint8_t* __restrict__ host,
    uint32_t head_dim, uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,
    uint32_t k_ld, uint32_t v_ld) {
    __shared__ float s_m[2][32];
    const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const KvI8 q = kv_i8_quant(k, v, head_dim, k_ld, v_ld, s_m);
    const int32_t s = slot[t];
    if (d >= head_dim || s < 0) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    if (blk >= blocks) return;
    const size_t row = 2 * (size_t)head_dim + 4;
    const size_t brow = (size_t)kv_heads * block_size * row;      // one block of every head
    const size_t o = ((size_t)h * block_size + off) * row;
    kv_i8_put(host + (size_t)blk * brow + o, head_dim, q);
    const int32_t sl = res[blk];
    if (sl >= 0 && (uint32_t)sl < slots) kv_i8_put(kv + (size_t)sl * brow + o, head_dim, q);
}

// The rotated int4 / int6 store (abi/rad_kv_i4r.h, r4d_kv_i4r.h; BITS 4 or 6): a workgroup of two
// waves a (token, head), wave 0 rotating and quantising the head's K, wave 1 its V, each into its
// half of the token's row (rad_kvr_row_bytes: the nibbles of K and V, at 6 bits their high pairs,
// K's f16 scale, V's). No LDS and no barrier: a wave holds its whole head, HD / 32 values a lane.
// A padding row's waves return before any exchange, uniformly. The bytes are rad_kvr_quant's.
//
// STREAMED: the row goes to the host mirror's block always and to the ring slot `res[block]` names
// when that is in [0, slots), as kv_store_streamed_i8_kernel writes it; a slot past the id space
// stores nothing.
template <int HD, int BITS, int STREAMED>
__device__ __forceinline__ void kv_store_i4r_body(
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,
    const int32_t* __restrict__ res, uint8_t* __restrict__ host,
    uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,
    uint32_t k_ld, uint32_t v_ld, float nrm, int rot) {
    constexpr int VPL = HD / 32;
    const uint32_t t = blockIdx.x, h = blockIdx.y;
    const int lane = (int)(threadIdx.x & 31u), half = (int)(threadIdx.x >> 5);
    const int32_t s = slot[t];
    if (s < 0 || (uint32_t)s / block_size >= blocks) return;
    const uint32_t blk = (uint32_t)s / block_size, off = (uint32_t)s % block_size;
    const uint16_t* src = half ? v + (size_t)t * v_ld : k + (size_t)t * k_ld;
    src += (size_t)h * HD + (size_t)lane * VPL;
    float x[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) x[j] = bf16_to_f32(src[j]);
    constexpr size_t row = (size_t)HD * BITS / 4 + 4;
    const int rot_h = (rot >> half) & 1;
    if constexpr (STREAMED) {
        const size_t brow = (size_t)kv_heads * block_size * row;
        const size_t o = ((size_t)h * block_size + off) * row;
        const int32_t sl = res[blk];
        r4d_i4r::store_head<HD, BITS>(x, lane, half, nrm, rot_h, host + (size_t)blk * brow + o,
                                      (sl >= 0 && (uint32_t)sl < slots) ? kv + (size_t)sl * brow + o
                                                                        : nullptr);
    } else {
        r4d_i4r::store_head<HD, BITS>(x, lane, half, nrm, rot_h,
                                      kv + (((size_t)blk * kv_heads + h) * block_size + off) * row,
                                      nullptr);
    }
}
#define R4D_KVR_PARAMS                                                                           \
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,                              \
    const int32_t* __restrict__ slot, uint8_t* __restrict__ kv,                                  \
    const int32_t* __restrict__ res, uint8_t* __restrict__ host,                                 \
    uint32_t kv_heads, uint32_t block_size, uint32_t blocks, uint32_t slots,                     \
    uint32_t k_ld, uint32_t v_ld, float nrm, int rot
#define R4D_KVR_ARGS k, v, slot, kv, res, host, kv_heads, block_size, blocks, slots, k_ld, v_ld, nrm, \
                     rot
template <int HD, int BITS, int STREAMED>
__global__ __launch_bounds__(64) void kv_store_i4r_kernel(R4D_KVR_PARAMS) {
    kv_store_i4r_body<HD, BITS, STREAMED>(R4D_KVR_ARGS);
}
template <int HD, int BITS, int STREAMED>
__global__ __launch_bounds__(64) void r4dchain_kv_store_i4r(R4D_KVR_PARAMS) {
    R4dChainRec rec{};
    const bool found = r4d_chain_load(&rec);
    if (found) r4d_chain_wait(rec);
    kv_store_i4r_body<HD, BITS, STREAMED>(R4D_KVR_ARGS);
    if (found) r4d_chain_done(rec);
}
#undef R4D_KVR_ARGS
#undef R4D_KVR_PARAMS

}  // namespace

// ================================================================================ entry points
//
// Pitches are in elements; 0 means tight. Pointers are bf16 except the index arrays, which are i32
// (the core's derived buffers are all i32, core/sched/batch.cpp).

static int embed_lookup_bf16_emit(long tok, long wte, long x, int M, int n_embd, int n_vocab,
                                  int vocab_off, int x_ld, float mult, RadStream stream,
                                  bool chain = false) {
    if (!tok || !wte || !x) return -1;
    if (M <= 0 || n_embd <= 0 || n_vocab <= 0 || vocab_off < 0) return -2;
    if (!x_ld) x_ld = n_embd;
    return R4D_EMIT(stream, (chain ? r4dchain_embed_lookup : embed_lookup_kernel),
                    dim3((uint32_t)M), dim3(kThreads), 0,
                    (const int32_t*)tok, (const uint16_t*)wte,
                    (uint16_t*)x, (uint32_t)n_embd, (int32_t)n_vocab, (int32_t)vocab_off,
                    (uint32_t)x_ld, mult) == RAD_OK ? 0 : -4;
}

/* The quad walk when width, pitch and both bases allow its 4- and 8-byte accesses (a bf16 quad is
 * 8 bytes); otherwise one entry per thread. */
static int embed_lookup_q_emit(const int32_t* tok, const void* wte, bool q, const void* sc,
                               bool sc_f32, uint16_t* x, long long M, int n_embd, int n_vocab,
                               int vocab_off, long long x_ld, RadStream stream) {
    const bool quad = n_embd % 4 == 0 && x_ld % 4 == 0 && r4d_aligned(x, 8) &&
                      r4d_aligned(wte, q ? 4 : 8);
    const uint64_t threads = (uint64_t)M * (uint64_t)(quad ? n_embd / 4 : n_embd);
    const dim3 grid((uint32_t)((threads + kThreads - 1) / kThreads));
#define R4D_ELQ(V, Q)                                                                             \
    R4D_EMIT(stream, (embed_lookup_q_kernel<V, Q>), grid, dim3(kThreads), 0, tok, wte, sc,      \
             (uint32_t)(sc_f32 ? 1u : 0u), x, (uint32_t)M, (uint32_t)n_embd, (int32_t)n_vocab,   \
             (int32_t)vocab_off, (uint32_t)x_ld)
    const int rc = quad ? (q ? R4D_ELQ(4, true) : R4D_ELQ(4, false))
                        : (q ? R4D_ELQ(1, true) : R4D_ELQ(1, false));
#undef R4D_ELQ
    return rc == RAD_OK ? 0 : -4;
}

static int gather_rows_bf16_emit(long x, long idx, long y, int M, int n, int src_rows,
                                 int x_ld, int y_ld, RadStream stream, bool chain = false) {
    if (!x || !idx || !y) return -1;
    if (M <= 0 || n <= 0 || src_rows <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    return R4D_EMIT(stream, (chain ? r4dchain_gather_rows : gather_rows_kernel),
                    dim3((uint32_t)M), dim3(kThreads), 0,
                    (const uint16_t*)x, (const int32_t*)idx,
                    (uint16_t*)y, (uint32_t)n, (int32_t)src_rows,
                    (uint32_t)x_ld, (uint32_t)y_ld) == RAD_OK ? 0 : -4;
}

/* Byte rows. `n`, `x_ld` and `y_ld` are in bytes here and divided down to uchar4 inside. */
static int gather_rows_u8_emit(long x, long idx, long y, int M, int n, int src_rows,
                               int x_ld, int y_ld, RadStream stream) {
    if (!x || !idx || !y) return -1;
    if (M <= 0 || n <= 0 || src_rows <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    if ((n | x_ld | y_ld) & 3) return -2;        /* the registry constrains n; pitches too */
    return R4D_EMIT(stream, gather_rows_u8_kernel, dim3((uint32_t)M), dim3(kThreads), 0,
                    (const uchar4*)x, (const int32_t*)idx, (uchar4*)y,
                    (uint32_t)(n / 4), (int32_t)src_rows,
                    (uint32_t)(x_ld / 4), (uint32_t)(y_ld / 4)) == RAD_OK ? 0 : -4;
}

static int scatter_rows_u8_emit(long v, long idx, long x, int M, int n, int dst_rows,
                                int v_ld, int x_ld, RadStream stream) {
    if (!v || !idx || !x) return -1;
    if (M <= 0 || n <= 0 || dst_rows <= 0) return -2;
    if (!v_ld) v_ld = n;
    if (!x_ld) x_ld = n;
    if ((n | v_ld | x_ld) & 3) return -2;
    return R4D_EMIT(stream, scatter_rows_u8_kernel, dim3((uint32_t)M), dim3(kThreads), 0,
                    (const uchar4*)v, (const int32_t*)idx, (uchar4*)x,
                    (uint32_t)(n / 4), (int32_t)dst_rows,
                    (uint32_t)(v_ld / 4), (uint32_t)(x_ld / 4)) == RAD_OK ? 0 : -4;
}


// Short rows (n <= 256: per-head q/k norms at head_dim 64..256): a wave a row, eight rows a block.
// rmsnorm_kernel gives such a row a whole workgroup of 256+ threads, most of them idle, and at a
// prefill step's T x heads rows (13,000 at 408 tokens x 32 heads) the launch is bound by workgroup
// dispatch: ~48 us for 1.7 MB on gfx1200.
//
// Byte-identical to rmsnorm_kernel at any width it is launched at. There, with n no wider than the
// block, thread i holds element i alone; each wave's 32 squares are summed by r4d_wave_sum and the
// wave sums are added in wave order from 0.f (block_sum), the waves past the row adding exact
// zeros. Here lane l holds elements l + 32c of the row, chunk c summed by the same r4d_wave_sum,
// and the chunk sums added in the same order. The scale and the store are rmsnorm_kernel's.
constexpr uint32_t kShortNormMax = 256;
template <bool WF32>
__global__ __launch_bounds__(256) void rmsnorm_short_kernel(
    const uint16_t* __restrict__ x, const void* __restrict__ w, uint16_t* __restrict__ y,
    uint32_t n, float eps, float wadd, float mult, uint32_t x_ld, uint32_t y_ld, uint32_t M) {
    const uint32_t lane = threadIdx.x & (kWave - 1);
    const uint32_t m = blockIdx.x * (256u / kWave) + threadIdx.x / kWave;
    if (m >= M) return;
    const uint16_t* __restrict__ xr = x + (size_t)m * x_ld;
    uint16_t* __restrict__ yr = y + (size_t)m * y_ld;
    constexpr uint32_t NC = kShortNormMax / kWave;
    float v[NC];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t c = 0; c < NC; ++c) {
        const uint32_t i = lane + c * kWave;
        v[c] = i < n ? bf16_to_f32(xr[i]) : 0.0f;
        if (c * kWave < n) {
            float q = 0.0f;
            q += v[c] * v[c];
            ss += r4d_wave_sum(q);
        }
    }
    const float s = rsqrtf(ss / (float)n + eps);
#pragma unroll
    for (uint32_t c = 0; c < NC; ++c) {
        const uint32_t i = lane + c * kWave;
        if (i >= n) continue;
        const float g = !w ? 1.0f : WF32 ? ((const float*)w)[i] : bf16_to_f32(((const uint16_t*)w)[i]);
        yr[i] = f32_to_bf16(v[c] * s * (g + wadd) * mult);
    }
}

// `w_f32` selects an f32 or bf16 gain; a null `w` is a gain of one. `mult` scales the row before
// its single rounding.
/* `chain`: the chained form, at decode heights (r4d_rad_rmsnorm passes the row's resolved
 * parameter). `rows_form`: the caller declared `rmsnorm_rows` and the short-row form may be taken
 * (rmsnorm_short_kernel); every other caller keeps rmsnorm_kernel. */
static int rmsnorm_mult_launch(long x, long w, long y, int M, int n, float eps, float wadd,
                               float mult, int w_f32, int x_ld, int y_ld, long stream,
                               bool chain, bool rows_form = false) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    // One workgroup per row, so decode rows are latency-bound. r4d_act_threads is the measured
    // width table; the sum of squares folds in kR4dSumLanes' partition at every width, so the
    // fused norms (r4d_rmsnorm_quant_fp8, r4d_rmsnorm_quant_i8) stay byte-identical to this one
    // followed by the quantiser at whatever width they run.
    const int thr = r4d_act_threads(M, n);
    // A drafter's 256-row head norm at 256 threads is exactly a full card; step past the cliff.
    const bool ch = chain && M <= 64;
    /* Short rows at more rows than the card has waves: a wave a row (rmsnorm_short_kernel, the
     * same bytes). Below that the per-row workgroups already fill the part. Opt-in by op name, so
     * every other caller's launch is the one it had. */
    if (rows_form && n <= (int)kShortNormMax && M >= 1024 && !ch) {
        /* Eight waves a block, stepped past the cliff r4d_cliff_rows names for the card's wave
         * count (on the 32-CU part 1024 rows are 1024 waves: 17 us against 7 at 3264). */
        const dim3 grid(r4d_cliff_rows(((uint32_t)M + 7u) / 8u, 1, 8));
        if (w_f32)
            hipLaunchKernelGGL((rmsnorm_short_kernel<true>), grid, dim3(256), 0, (hipStream_t)stream,
                               (const uint16_t*)x, (const void*)w, (uint16_t*)y, (uint32_t)n, eps,
                               wadd, mult, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M);
        else
            hipLaunchKernelGGL((rmsnorm_short_kernel<false>), grid, dim3(256), 0, (hipStream_t)stream,
                               (const uint16_t*)x, (const void*)w, (uint16_t*)y, (uint32_t)n, eps,
                               wadd, mult, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M);
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }
#define R4D_RN_T(wf, T)                                                                         \
    hipLaunchKernelGGL((ch ? r4dchain_rmsnorm<wf, T> : rmsnorm_kernel<wf, T>),                  \
                       dim3(r4d_cliff_rows((uint32_t)M, 1, T / kWave)),                         \
                       dim3(T), 0,                                                              \
                       (hipStream_t)stream, (const uint16_t*)x, (const void*)w, (uint16_t*)y,   \
                       (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M)
#define R4D_RN(wf)                                                                              \
    do { if (thr == 1024)     R4D_RN_T(wf, 1024);                                               \
         else if (thr == 512) R4D_RN_T(wf, 512);                                                \
         else                 R4D_RN_T(wf, 256); } while (0)
    if (w_f32) R4D_RN(true);
    else       R4D_RN(false);
#undef R4D_RN
#undef R4D_RN_T
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// The weightless norm. Unlike rmsnorm it is not templated on width: rmsnorm's width is pinned to
// match the fused rmsnorm_quant_fp8, and rmsnorm_p has no fused counterpart, so it uses kThreads.
extern "C" int r4d_rmsnorm_p_bf16(long x, long y, int M, int n, float eps,
                                  int x_ld, int y_ld, long stream) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL(rmsnorm_p_kernel, dim3(r4d_cliff_rows((uint32_t)M, 1, kThreads / kWave)),
                       dim3(kThreads), 0, (hipStream_t)stream,
                       (const uint16_t*)x, (uint16_t*)y, (uint32_t)n, eps,
                       (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// `op` is 0 for a sum, 1 for a product. `b_ld` 0 broadcasts one row of n down the rows; -1 is a
// one-element b, broadcast as a scalar.
static int binary_bf16_emit(long a, long b, long y, int M, int n, int op, int a_ld, int b_ld,
                            int y_ld, long stream, bool chain) {
    if (!a || !b || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!a_ld) a_ld = n;
    if (!y_ld) y_ld = n;
    const uint32_t b_step = b_ld < 0 ? 0u : 1u;
    if (b_ld < 0) b_ld = 0;
#define R4D_BIN(K_)                                                                              \
    hipLaunchKernelGGL(K_, dim3((uint32_t)M), dim3(kThreads), 0, (hipStream_t)stream,            \
                       (const uint16_t*)a, (const uint16_t*)b, (uint16_t*)y, (uint32_t)n,        \
                       (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, op, b_step, 1.0f)
    if (chain) R4D_BIN(r4dchain_binary);
    else       R4D_BIN(binary_kernel);
#undef R4D_BIN
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r4d_binary_bf16(long a, long b, long y, int M, int n, int op,
                               int a_ld, int b_ld, int y_ld, long stream) {
    return binary_bf16_emit(a, b, y, M, n, op, a_ld, b_ld, y_ld, stream, false);
}

static int sigmoid_emit(long x, long y, int M, int n, int x_ld, int y_ld, long stream, bool chain) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
#define R4D_SIG(K_)                                                                              \
    hipLaunchKernelGGL(K_, dim3((uint32_t)M), dim3(kThreads), 0, (hipStream_t)stream,            \
                       (const uint16_t*)x, (uint16_t*)y, (uint32_t)n, (uint32_t)x_ld,            \
                       (uint32_t)y_ld)
    if (chain) R4D_SIG(r4dchain_sigmoid);
    else       R4D_SIG(sigmoid_kernel);
#undef R4D_SIG
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// ---------------------------------------------------------------------------- fill
// y[m, i] = v over an [M, n] extent with a row pitch, for a rank with nothing to compute whose
// downstream reader (an all-reduce, a residual) still needs a defined buffer. A memset cannot
// handle the pitch or a two-byte value.
// T is the element's bits: uint16_t for bf16, uint32_t for f32.
template<typename T>
__global__ __launch_bounds__(kThreads) void fill_kernel(T* __restrict__ y, uint32_t n,
                                                        uint32_t y_ld, T v) {
    T* __restrict__ yr = y + (size_t)blockIdx.x * y_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) yr[i] = v;
}

// Host form of r4d_common.h's f32_to_bf16 (which is __device__), round-to-nearest-even.
static inline uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

extern "C" int r4d_fill_bf16(long y, int M, int n, int y_ld, float value, long stream) {
    if (!y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL(fill_kernel<uint16_t>, dim3((uint32_t)M), dim3(kThreads), 0,
                       (hipStream_t)stream, (uint16_t*)y, (uint32_t)n, (uint32_t)y_ld,
                       f32_to_bf16_host(value));
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r4d_fill_f32(long y, int M, int n, int y_ld, float value, long stream) {
    if (!y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!y_ld) y_ld = n;
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof bits);
    hipLaunchKernelGGL(fill_kernel<uint32_t>, dim3((uint32_t)M), dim3(kThreads), 0,
                       (hipStream_t)stream, (uint32_t*)y, (uint32_t)n, (uint32_t)y_ld, bits);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

/* `chain`: the chained form (the plugin entry, where the row resolved with `chain`). */
static int logit_softcap_bf16_emit(long x, long y, int M, int n, float cap,
                                   int x_ld, int y_ld, long stream, bool chain) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!(cap > 0.0f)) return -3;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL((chain ? r4dchain_logit_softcap : logit_softcap_kernel),
                       dim3((uint32_t)M, softcap_blocks_per_row(n)),
                       dim3(kThreads), 0,
                       (hipStream_t)stream,
                       (const uint16_t*)x, (uint16_t*)y, (uint32_t)n, cap,
                       (uint32_t)x_ld, (uint32_t)y_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

static int logit_softcap_f32_emit(long x, long y, int M, int n, float cap,
                                  int x_ld, int y_ld, long stream, bool chain) {
    if (!x || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!(cap > 0.0f)) return -3;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL((chain ? r4dchain_logit_softcap_f32 : logit_softcap_kernel_f32),
                       dim3((uint32_t)M, softcap_blocks_per_row(n)),
                       dim3(kThreads), 0,
                       (hipStream_t)stream,
                       (const float*)x, (float*)y, (uint32_t)n, cap,
                       (uint32_t)x_ld, (uint32_t)y_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

extern "C" int r4d_scale_bf16(long x, long s, uint32_t s_dt, long y, int M, int n,
                              int x_ld, int y_ld, long stream) {
    if (!x || !s || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (s_dt != RAD_F32 && s_dt != RAD_BF16) return -3;
    if (!x_ld) x_ld = n;
    if (!y_ld) y_ld = n;
    hipLaunchKernelGGL(scale_kernel, dim3((uint32_t)M), dim3(kThreads), 0,
                       (hipStream_t)stream,
                       (const uint16_t*)x, (const void*)s, s_dt, (uint16_t*)y, (uint32_t)n,
                       (uint32_t)x_ld, (uint32_t)y_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

static int silu_mul_emit(long gu, long y, int M, int n, int gu_ld, int y_ld, long stream,
                         bool chain) {
    if (!gu || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!gu_ld) gu_ld = 2 * n;
    if (!y_ld) y_ld = n;
    const uint32_t chunks = ((uint32_t)n + kSiluPer * kThreads - 1u) / (kSiluPer * kThreads);
#define R4D_SM(K_)                                                                               \
    hipLaunchKernelGGL(K_, dim3((uint32_t)M, chunks), dim3(kThreads), 0, (hipStream_t)stream,    \
                       (const uint16_t*)gu, (uint16_t*)y, (uint32_t)n, (uint32_t)gu_ld,          \
                       (uint32_t)y_ld)
    if (chain) R4D_SM(r4dchain_silu_mul);
    else       R4D_SM(silu_mul_kernel);
#undef R4D_SM
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// GELU-gated product, the gemma FFN activation. Same shape and gate order as silu_mul; tanh GELU to
// match ref_gelu_mul's act_gelu_tanh.
static int gelu_mul_emit(long gu, long y, int M, int n, int gu_ld, int y_ld, long stream,
                         bool chain) {
    if (!gu || !y) return -1;
    if (M <= 0 || n <= 0) return -2;
    if (!gu_ld) gu_ld = 2 * n;
    if (!y_ld) y_ld = n;
#define R4D_GM(K_)                                                                               \
    hipLaunchKernelGGL(K_, dim3((uint32_t)M), dim3(kThreads), 0, (hipStream_t)stream,            \
                       (const uint16_t*)gu, (uint16_t*)y, (uint32_t)n, (uint32_t)gu_ld,          \
                       (uint32_t)y_ld)
    if (chain) R4D_GM(r4dchain_gelu_mul);
    else       R4D_GM(gelu_mul_kernel);
#undef R4D_GM
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// The single launch of rope_kernel. `n_rope_heads` is n_head + n_head_kv (the Q and K heads of a
// fused projection) or just one buffer's heads when q and k are separate tensors. `yarn` with
// factor 0 is the plain rotary (the YaRN blend returns the frequency unchanged and no magnitude is
// applied), and so is `l3` with factor 0 (Llama 3's scaling, after YaRN's, which no caller combines
// with it). `den` is the ladder width (`rot` for `rotary`, `head_dim` for `head`). `mode` 2 is
// mrope, 3 imrope, 4 axial, `sec[0..n_sec)` the sections and `plane` the component pitch of `pos`;
// plane 0 is the one-component rotary.
static int rope_launch(long qkv, long pos, int M, int head_dim, int n_rope_heads, int rot, int den,
                       int gptj, float theta, float rscale, int row_pitch, int mode,
                       const int* sec, int n_sec, int plane, RadYarn yarn, long stream,
                       int nfreq = -1, RadLlama3 l3 = RadLlama3{}, bool rows_form = false,
                       bool chain = false, int rot_off = 0, int inverse = 0) {
    if (!qkv || !pos) return -1;
    if (M <= 0 || head_dim <= 0 || n_rope_heads <= 0) return -2;
    if (rot <= 0 || rot > head_dim || (rot & 1)) return -3;
    if (rot_off < 0 || rot_off + rot > head_dim) return -3;
    if (n_sec < 0 || n_sec > 3 || (n_sec && !sec)) return -3;
    if (!row_pitch) row_pitch = n_rope_heads * head_dim;
    const uint32_t pairs = (uint32_t)n_rope_heads * (uint32_t)(rot / 2);
    const uint32_t gy = (pairs + kThreads - 1) / kThreads;
    const int s0 = n_sec > 0 ? sec[0] : 0, s1 = n_sec > 1 ? sec[1] : 0, s2 = n_sec > 2 ? sec[2] : 0;
    if (nfreq < 0) nfreq = rot / 2;
    /* Prefill rows with at least four heads: one angle a (token, pair), every head turned with it
     * (rope_rows_kernel, the same bytes). Decode rows keep a thread a (head, pair), which spreads a
     * single token over the card. Opt-in by op name (`rope_rows`): every other caller's launch is
     * the one it had. */
    if (rows_form && M >= 64 && n_rope_heads >= 4 && rot / 2 <= (int)kThreads) {
        const uint32_t rpb = kThreads / (uint32_t)(rot / 2);
        hipLaunchKernelGGL(rope_rows_kernel, dim3(((uint32_t)M + rpb - 1) / rpb), dim3(kThreads), 0,
                           (hipStream_t)stream, (uint16_t*)qkv, (const int32_t*)pos, (uint32_t)M,
                           (uint32_t)head_dim, (uint32_t)n_rope_heads, (uint32_t)rot,
                           (uint32_t)nfreq, (int)den, gptj, theta, rscale, (uint32_t)row_pitch, mode,
                           s0, s1, s2, n_sec, (uint32_t)plane, yarn, l3, (uint32_t)rot_off,
                           inverse);
        return hipGetLastError() == hipSuccess ? 0 : -4;
    }
#define R4D_ROPE(K_)                                                                             \
    hipLaunchKernelGGL(K_, dim3((uint32_t)M, gy), dim3(kThreads), 0, (hipStream_t)stream,        \
                       (uint16_t*)qkv, (const int32_t*)pos, (uint32_t)head_dim,                  \
                       (uint32_t)n_rope_heads, (uint32_t)rot, (uint32_t)nfreq, (int)den, gptj,   \
                       theta, rscale, (uint32_t)row_pitch, mode, s0, s1, s2, n_sec,              \
                       (uint32_t)plane, yarn, l3, (uint32_t)rot_off, inverse)
    if (chain) R4D_ROPE(r4dchain_rope);
    else       R4D_ROPE(rope_kernel);
#undef R4D_ROPE
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

static int kv_store_emit(long k, long v, long slot, long kv, int M, int head_dim, int kv_heads,
                         int block_size, int n_blocks, int k_ld, int v_ld, long stream,
                         bool chain) {
    if (!k || !v || !slot || !kv) return -1;
    if (M <= 0 || head_dim <= 0 || kv_heads <= 0 || block_size <= 0 || n_blocks <= 0) return -2;
    if (!k_ld) k_ld = kv_heads * head_dim;
    if (!v_ld) v_ld = kv_heads * head_dim;
    /* The fp8 cache is its own entry, kv_store_fp8_emit, chosen by the kv-cache dtype. */
#define R4D_KVS(K_)                                                                              \
    hipLaunchKernelGGL(K_, dim3((uint32_t)M), dim3(kThreads), 0, (hipStream_t)stream,            \
                       (const uint16_t*)k, (const uint16_t*)v, (const int32_t*)slot,             \
                       (uint16_t*)kv, (uint32_t)head_dim, (uint32_t)kv_heads,                    \
                       (uint32_t)block_size, (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld)
    if (chain) R4D_KVS(r4dchain_kv_store);
    else       R4D_KVS(kv_store_kernel);
#undef R4D_KVS
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// bf16 k and v in, E4M3 cache out. `k_scale` and `v_scale` are the reader's descales, so this
// divides by them; 1.0 is the vLLM default and what the attention kernels assume when their
// descale pointers are null.
static int kv_store_fp8_emit(long k, long v, long slot, long kv, int M, int head_dim,
                             int kv_heads, int block_size, int n_blocks,
                             int k_ld, int v_ld, float k_scale, float v_scale,
                             RadStream stream) {
    if (!k || !v || !slot || !kv) return -1;
    if (M <= 0 || head_dim <= 0 || kv_heads <= 0 || block_size <= 0 || n_blocks <= 0) return -2;
    // Four columns per thread, so a head must be whole groups or a group would straddle two heads.
    if (head_dim % 4) return -3;
    if (!(k_scale > 0.0f) || !(v_scale > 0.0f)) return -5;
    if (!k_ld) k_ld = kv_heads * head_dim;
    if (!v_ld) v_ld = kv_heads * head_dim;
    return R4D_EMIT(stream, kv_store_fp8_kernel, dim3((uint32_t)M), dim3(kThreads), 0,
                    (const uint16_t*)k, (const uint16_t*)v, (const int32_t*)slot,
                    (uint8_t*)kv, (uint32_t)head_dim, (uint32_t)kv_heads,
                    (uint32_t)block_size, (uint32_t)n_blocks, (uint32_t)k_ld, (uint32_t)v_ld,
                    1.0f / k_scale, 1.0f / v_scale) == RAD_OK ? 0 : -4;
}

// ================================================================================ logits_gemm
//
// The output is f32, which is why this kernel exists: `logits_gemm` is r4d_gemm_bf16_nt_m16's
// arithmetic, but that kernel writes bf16 and the engine's logits buffer is f32 (eight mantissa
// bits are too few for nucleus cuts between neighbouring probabilities).
//
// One workgroup per vocabulary column, 256 threads striding K. At n_vocab 248320 and K 5120 the
// 2.5 GiB weight read per step is the cost. Untuned: one correct variant.
//
// Rows are processed in chunks of kLgRows so accumulators stay in registers. M is one row per
// sampled position (`gather_rows` runs first), so one chunk usually covers it.

namespace {

constexpr uint32_t kLgRows = 8;    // rows held in registers at once
constexpr uint32_t kLgVec  = 8;    // bf16 per 128-bit load

// LGR rows are held at once. Every row's sum is independent of the others (the same per-thread
// 8-term chunks added in k order, the same lane butterfly, the same wave order), so LGR changes how
// many times a column's weights are re-read -- once per LGR-row chunk -- and not one output byte.
// The M > 8 head uses logits_gemm_body_wide below instead; this body stays the 8-row reference.
template <uint32_t LGR>
__device__ __forceinline__ void logits_gemm_body(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t K, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    __shared__ float lds[kWaves][LGR];
    const uint32_t j = blockIdx.x;
    if (j >= N) return;
    const uint16_t* __restrict__ wj = w + (size_t)j * K;

    for (uint32_t r0 = 0; r0 < M; r0 += LGR) {
        const uint32_t nr = (M - r0) < LGR ? (M - r0) : LGR;
        float acc[LGR];
#pragma unroll
        for (uint32_t i = 0; i < LGR; ++i) acc[i] = 0.0f;

        for (uint32_t k = threadIdx.x * kLgVec; k < K; k += kThreads * kLgVec) {
            uint16_t wv[kLgVec];
#pragma unroll
            for (uint32_t p = 0; p < kLgVec; ++p) wv[p] = wj[k + p];
#pragma unroll
            for (uint32_t i = 0; i < LGR; ++i) {
                if (i >= nr) break;
                const uint16_t* __restrict__ ar = a + (size_t)(r0 + i) * a_ld + k;
                float s = 0.0f;
#pragma unroll
                for (uint32_t p = 0; p < kLgVec; ++p) s += bf16_to_f32(ar[p]) * bf16_to_f32(wv[p]);
                acc[i] += s;
            }
        }

        for (uint32_t i = 0; i < nr; ++i) {
            float v = acc[i];
            v = r4d_wave_sum(v);
            const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
            if (lane == 0) lds[wave][i] = v;
        }
        __syncthreads();
        if (threadIdx.x < nr) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t q = 0; q < kWaves; ++q) v += lds[q][threadIdx.x];
            c[(size_t)(r0 + threadIdx.x) * c_ld + j] = v;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kThreads) void logits_gemm_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t K, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    logits_gemm_body<kLgRows>(a, w, c, M, K, N, a_ld, c_ld);
}

// Wide form of the M > 8 head: a block takes LGC whole vocabulary columns and LGR rows a pass. Per
// 8-wide k chunk each weight is one 16-byte load widened once, each activation row's chunk is one
// 16-byte load widened once and shared by the LGC columns. Every (row, column) sum is formed exactly
// as logits_gemm_body forms it -- s = 0; s += a[p] * w[p] for p = 0..7; acc += s per chunk in k
// order; lane butterfly; then the eight wave partials in wave order -- so it is BYTE-IDENTICAL.
// Needs a, w 16-byte aligned and a_ld a multiple of eight (the host checks).
__device__ __forceinline__ void lg_widen8(const uint4 v, float* f) {
    f[0] = __builtin_bit_cast(float, v.x << 16); f[1] = __builtin_bit_cast(float, v.x & 0xffff0000u);
    f[2] = __builtin_bit_cast(float, v.y << 16); f[3] = __builtin_bit_cast(float, v.y & 0xffff0000u);
    f[4] = __builtin_bit_cast(float, v.z << 16); f[5] = __builtin_bit_cast(float, v.z & 0xffff0000u);
    f[6] = __builtin_bit_cast(float, v.w << 16); f[7] = __builtin_bit_cast(float, v.w & 0xffff0000u);
}
// Sixteen accumulators a lane, each wave-summed with r4d_wave_sum's exact tree (offsets 16, 8, 4, 2,
// 1; every add is commutative, so a lane holding both operands' sums in either order is bit-equal):
// after the offset-16 add both lanes of a pair hold the same sums, so one keeps the low eight values
// and the other the high eight, and so down. Lane l ends with the wave sum of value (l >> 1) & 15.
__device__ __forceinline__ float lg_wave_sum16(float (&a)[16], uint32_t lane) {
    const bool l1 = lane & 2u, l2 = lane & 4u, l4 = lane & 8u, l8 = lane & 16u;
    float b[8], c[4], d[2];
#pragma unroll
    for (uint32_t q = 0; q < 16; ++q) a[q] = a[q] + swap16(a[q]);
#pragma unroll
    for (uint32_t j = 0; j < 8; ++j) b[j] = r4d_dpp_xor_add<0x168>(r4d_pick(l8, a[8 + j], a[j]));
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) c[j] = r4d_dpp_xor_add<0x164>(r4d_pick(l4, b[4 + j], b[j]));
#pragma unroll
    for (uint32_t j = 0; j < 2; ++j) d[j] = r4d_dpp_xor_add<0x162>(r4d_pick(l2, c[2 + j], c[j]));
    return r4d_dpp_xor_add<0x161>(r4d_pick(l1, d[1], d[0]));
}
template <uint32_t LGR, uint32_t LGC>
__device__ __forceinline__ void logits_gemm_body_wide(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t K, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    __shared__ float lds[kWaves][LGR * LGC];
    const uint32_t j0 = blockIdx.x * LGC;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;

    for (uint32_t r0 = 0; r0 < M; r0 += LGR) {
        const uint32_t nr = (M - r0) < LGR ? (M - r0) : LGR;
        float acc[LGR][LGC];
#pragma unroll
        for (uint32_t i = 0; i < LGR; ++i)
#pragma unroll
            for (uint32_t x = 0; x < LGC; ++x) acc[i][x] = 0.0f;

        for (uint32_t k = threadIdx.x * kLgVec; k < K; k += kThreads * kLgVec) {
            float wf[LGC][8];
#pragma unroll
            for (uint32_t x = 0; x < LGC; ++x) {
                uint4 wv = make_uint4(0, 0, 0, 0);
                if (j0 + x < N) wv = *(const uint4*)(w + (size_t)(j0 + x) * K + k);
                lg_widen8(wv, wf[x]);
            }
#pragma unroll
            for (uint32_t i = 0; i < LGR; ++i) {
                // rows past M re-read the last row (the sums are discarded): no dynamic row count
                const uint32_t ri = (r0 + i) < M ? (r0 + i) : M - 1;
                const uint4 av = *(const uint4*)(a + (size_t)ri * a_ld + k);
                float af[8];
                lg_widen8(av, af);
#pragma unroll
                for (uint32_t x = 0; x < LGC; ++x) {
                    float s = 0.0f;
#pragma unroll
                    for (uint32_t p = 0; p < kLgVec; ++p) s += af[p] * wf[x][p];
                    acc[i][x] += s;
                }
            }
        }

        static_assert((LGR * LGC) % 16 == 0, "reduce in groups of sixteen");
#pragma unroll
        for (uint32_t g = 0; g < LGR * LGC / 16; ++g) {
            float t[16];
#pragma unroll
            for (uint32_t q = 0; q < 16; ++q) t[q] = acc[(g * 16 + q) / LGC][(g * 16 + q) % LGC];
            const float v = lg_wave_sum16(t, lane);
            if (!(lane & 1u)) lds[wave][g * 16 + ((lane >> 1) & 15u)] = v;
        }
        __syncthreads();
        for (uint32_t t = threadIdx.x; t < nr * LGC; t += kThreads) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t q = 0; q < kWaves; ++q) v += lds[q][t];
            const uint32_t i = t / LGC, x = t % LGC;
            if (j0 + x < N) c[(size_t)(r0 + i) * c_ld + j0 + x] = v;
        }
        __syncthreads();
    }
}
#define LG_WIDE_KERNEL(R, C)                                                                       \
    __global__ __launch_bounds__(kThreads) void logits_gemm_wide_##R##x##C(                        \
        const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,     \
        uint32_t M, uint32_t K, uint32_t N, uint32_t a_ld, uint32_t c_ld) {                        \
        logits_gemm_body_wide<R, C>(a, w, c, M, K, N, a_ld, c_ld);                                 \
    }
LG_WIDE_KERNEL(8, 8)

// The same projection with each wave taking four whole vocabulary columns, for a head where the
// 256-thread block per column is the cost: at n_embd 4096 a thread of that kernel makes two 16-byte
// weight loads before the block-wide sum, and each row widens both operands for its own product.
//
// BYTE-IDENTICAL to logits_gemm_kernel: lane l of a wave runs, in turn, threads 32q + l of that
// kernel's block for q = 0..7 -- the same 8-wide k chunks, each summed from 0 and added to the
// thread's accumulator in k order -- reduces each q with the same lane butterfly, and adds the
// eight wave sums in q order from 0. Only where the threads run changes, and bf16 widens to f32
// exactly, so each weight is widened once for every row and each activation once for every
// column. A q's loads (four columns and up to kLgRows rows, two chunks each) are issued before its
// arithmetic.
constexpr uint32_t kLgCols = 4, kLgKi = 2;   // columns a wave; 2048-wide chunks of n_embd 4096
__global__ __launch_bounds__(kThreads) void logits_gemm_cols_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    constexpr uint32_t C = kLgCols, KI = kLgKi, K = KI * kThreads * kLgVec, V = KI * kLgVec;
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t j0 = (blockIdx.x * kWaves + wave) * C;
    if (j0 >= N) return;
    for (uint32_t r0 = 0; r0 < M; r0 += kLgRows) {
        const uint32_t nr = (M - r0) < kLgRows ? (M - r0) : kLgRows;
        float v[C][kLgRows];
#pragma unroll
        for (uint32_t x = 0; x < C; ++x)
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) v[x][i] = 0.0f;
#pragma unroll 1
        for (uint32_t q = 0; q < kWaves; ++q) {
            const uint32_t k0 = (q * kWave + lane) * kLgVec;
            uint4 wv[C][KI], av[kLgRows][KI];
#pragma unroll
            for (uint32_t x = 0; x < C; ++x) {
                const uint16_t* wr = w + (size_t)(j0 + x < N ? j0 + x : N - 1) * K + k0;
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t)
                    wv[x][t] = *(const uint4*)(wr + t * kThreads * kLgVec);
            }
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) {
                if (i >= nr) break;
                const uint16_t* ar = a + (size_t)(r0 + i) * a_ld + k0;
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t)
                    av[i][t] = *(const uint4*)(ar + t * kThreads * kLgVec);
            }
            float wf[C][V];
#pragma unroll
            for (uint32_t x = 0; x < C; ++x)
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t) {
                    const uint32_t ww[4] = { wv[x][t].x, wv[x][t].y, wv[x][t].z, wv[x][t].w };
#pragma unroll
                    for (uint32_t p = 0; p < kLgVec; ++p)
                        wf[x][t * kLgVec + p] = bf16_to_f32((uint16_t)(ww[p / 2] >> (16 * (p & 1))));
                }
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) {
                if (i >= nr) break;
                float af[V];
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t) {
                    const uint32_t aw[4] = { av[i][t].x, av[i][t].y, av[i][t].z, av[i][t].w };
#pragma unroll
                    for (uint32_t p = 0; p < kLgVec; ++p)
                        af[t * kLgVec + p] = bf16_to_f32((uint16_t)(aw[p / 2] >> (16 * (p & 1))));
                }
#pragma unroll
                for (uint32_t x = 0; x < C; ++x) {
                    float acc = 0.0f;
#pragma unroll
                    for (uint32_t t = 0; t < KI; ++t) {
                        float s = 0.0f;
#pragma unroll
                        for (uint32_t p = 0; p < kLgVec; ++p)
                            s += af[t * kLgVec + p] * wf[x][t * kLgVec + p];
                        acc += s;
                    }
                    v[x][i] += r4d_wave_sum(acc);
                }
            }
        }
#pragma unroll
        for (uint32_t x = 0; x < C; ++x) {
            float out = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i)
                if (i == lane) out = v[x][i];
            if (lane < nr && j0 + x < N) c[(size_t)(r0 + lane) * c_ld + j0 + x] = out;
        }
    }
}

// The column form at an n_embd that is not a multiple of 2048, such as Qwen3.8-27B's 5120. There a
// thread of logits_gemm_kernel holds KLO + 1 chunks while 32q + l < QB * 32, else KLO
// (KLO = K / 2048, QB = (K % 2048) / 256): at 5120 waves 0-3 of its block sum three chunks and
// waves 4-7 two.
//
// BYTE-IDENTICAL to logits_gemm_kernel, as logits_gemm_cols_kernel is: lane l runs thread 32q + l
// in turn for q = 0..7, with that thread's own chunk count, so every (row, column) keeps the block
// kernel's order -- each chunk an eight-term sum from 0, the thread's chunks added from 0 in k
// order, the lane butterfly per q, the wave sums added from 0 in q order. Three chunks for four
// columns and eight rows do not fit the registers (256 VGPRs, 160 spilled), so a q step works XH
// columns by RH rows at a time; which (row, column) pair is visited first changes nothing in any
// pair's sum.
//
// At 5120 the three-chunk steps take four columns by four rows and the two-chunk steps four by
// eight (256 VGPRs, no spills). Of five such shapes that compile without spills it was the fastest
// on an R9700 at Qwen3.8-27B's TP2 slice (124160 x 5120, r4d_selftest --perflogits), in us,
// against logits_gemm_kernel: 8 rows 2157.0 / 4288.6, 16 rows 3888.7 / 7997.9, 1 row 2010.1 /
// 2005.5.
constexpr uint32_t kLgSpan = kThreads * kLgVec;   // 2048: the k stride of one thread's chunks

template <uint32_t KI, uint32_t K, uint32_t C, uint32_t XH, uint32_t RH>
__device__ __forceinline__ void logits_cols_q(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, uint32_t q, uint32_t lane,
    uint32_t j0, uint32_t N, uint32_t r0, uint32_t nr, uint32_t a_ld, float (&v)[C][kLgRows]) {
    constexpr uint32_t V = KI * kLgVec;
    const uint32_t k0 = (q * kWave + lane) * kLgVec;
#pragma unroll
    for (uint32_t xb = 0; xb < C; xb += XH) {
        uint4 wv[XH][KI];
#pragma unroll
        for (uint32_t x = 0; x < XH; ++x) {
            const uint16_t* wr = w + (size_t)(j0 + xb + x < N ? j0 + xb + x : N - 1) * K + k0;
#pragma unroll
            for (uint32_t t = 0; t < KI; ++t) wv[x][t] = *(const uint4*)(wr + t * kLgSpan);
        }
        float wf[XH][V];
#pragma unroll
        for (uint32_t x = 0; x < XH; ++x)
#pragma unroll
            for (uint32_t t = 0; t < KI; ++t) {
                const uint32_t ww[4] = { wv[x][t].x, wv[x][t].y, wv[x][t].z, wv[x][t].w };
#pragma unroll
                for (uint32_t p = 0; p < kLgVec; ++p)
                    wf[x][t * kLgVec + p] = bf16_to_f32((uint16_t)(ww[p / 2] >> (16 * (p & 1))));
            }
#pragma unroll
        for (uint32_t rb = 0; rb < kLgRows; rb += RH) {
            if (rb >= nr) break;
            uint4 av[RH][KI];
#pragma unroll
            for (uint32_t i = 0; i < RH; ++i) {
                if (rb + i >= nr) break;
                const uint16_t* ar = a + (size_t)(r0 + rb + i) * a_ld + k0;
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t) av[i][t] = *(const uint4*)(ar + t * kLgSpan);
            }
#pragma unroll
            for (uint32_t i = 0; i < RH; ++i) {
                if (rb + i >= nr) break;
                float af[V];
#pragma unroll
                for (uint32_t t = 0; t < KI; ++t) {
                    const uint32_t aw[4] = { av[i][t].x, av[i][t].y, av[i][t].z, av[i][t].w };
#pragma unroll
                    for (uint32_t p = 0; p < kLgVec; ++p)
                        af[t * kLgVec + p] = bf16_to_f32((uint16_t)(aw[p / 2] >> (16 * (p & 1))));
                }
#pragma unroll
                for (uint32_t x = 0; x < XH; ++x) {
                    float acc = 0.0f;
#pragma unroll
                    for (uint32_t t = 0; t < KI; ++t) {
                        float s = 0.0f;
#pragma unroll
                        for (uint32_t p = 0; p < kLgVec; ++p)
                            s += af[t * kLgVec + p] * wf[x][t * kLgVec + p];
                        acc += s;
                    }
                    v[xb + x][rb + i] += r4d_wave_sum(acc);
                }
            }
        }
    }
}

// C columns a wave; the steps whose threads hold KLO + 1 chunks work XH_HI columns x RH_HI rows at
// a time, the others XH_LO x RH_LO.
template <uint32_t K, uint32_t C, uint32_t XH_HI, uint32_t RH_HI, uint32_t XH_LO, uint32_t RH_LO>
__global__ __launch_bounds__(kThreads) void logits_gemm_cols_k_kernel(
    const uint16_t* __restrict__ a, const uint16_t* __restrict__ w, float* __restrict__ c,
    uint32_t M, uint32_t N, uint32_t a_ld, uint32_t c_ld) {
    static_assert(K % (kWave * kLgVec) == 0, "a wave's 32 lanes must hold the same chunk count");
    static_assert(C % XH_HI == 0 && C % XH_LO == 0 && kLgRows % RH_HI == 0 && kLgRows % RH_LO == 0,
                  "a step's columns and rows must divide the wave's");
    constexpr uint32_t KLO = K / kLgSpan, QB = (K % kLgSpan) / (kWave * kLgVec);
    const uint32_t lane = threadIdx.x & (kWave - 1), wave = threadIdx.x / kWave;
    const uint32_t j0 = (blockIdx.x * kWaves + wave) * C;
    if (j0 >= N) return;
    for (uint32_t r0 = 0; r0 < M; r0 += kLgRows) {
        const uint32_t nr = (M - r0) < kLgRows ? (M - r0) : kLgRows;
        float v[C][kLgRows];
#pragma unroll
        for (uint32_t x = 0; x < C; ++x)
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i) v[x][i] = 0.0f;
#pragma unroll 1
        for (uint32_t q = 0; q < QB; ++q)
            logits_cols_q<KLO + 1, K, C, XH_HI, RH_HI>(a, w, q, lane, j0, N, r0, nr, a_ld, v);
#pragma unroll 1
        for (uint32_t q = QB; q < kWaves; ++q)
            logits_cols_q<KLO, K, C, XH_LO, RH_LO>(a, w, q, lane, j0, N, r0, nr, a_ld, v);
#pragma unroll
        for (uint32_t x = 0; x < C; ++x) {
            float out = 0.0f;
#pragma unroll
            for (uint32_t i = 0; i < kLgRows; ++i)
                if (i == lane) out = v[x][i];
            if (lane < nr && j0 + x < N) c[(size_t)(r0 + lane) * c_ld + j0 + x] = out;
        }
    }
}

}  // namespace

//   a  [M][K]       bf16, `a_ld` elements a row (0 = K)
//   w  [N][K]       bf16, tight
//   c  [M][N]       f32,  `c_ld` elements a row (0 = N)
extern "C" int r4d_logits_gemm_bf16(long a, long w, long c, int M, int K, int N,
                                    int a_ld, int c_ld, long stream) {
    if (!a || !w || !c) return -1;
    if (M <= 0 || K <= 0 || N <= 0) return -2;
    if (K % (int)kLgVec) return -3;      // a thread owns eight columns; see the kernel
    if (!a_ld) a_ld = K;
    if (!c_ld) c_ld = N;
    // M > 8: eight rows by eight columns a block (logits_gemm_body_wide), 16-byte loads of both
    // operands. Byte-identical to the 8-row kernel, which stays the form for M <= 8 and for operands
    // that are not 16-byte aligned.
    if (M > (int)kLgRows && !(((uintptr_t)a | (uintptr_t)w | ((uintptr_t)a_ld * 2)) & 15))
        hipLaunchKernelGGL(logits_gemm_wide_8x8, dim3((uint32_t)(((uint32_t)N + 7) / 8)), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)a, (const uint16_t*)w, (float*)c,
                           (uint32_t)M, (uint32_t)K, (uint32_t)N, (uint32_t)a_ld, (uint32_t)c_ld);
    else
        hipLaunchKernelGGL(logits_gemm_kernel, dim3((uint32_t)N), dim3(kThreads), 0,
                           (hipStream_t)stream, (const uint16_t*)a, (const uint16_t*)w, (float*)c,
                           (uint32_t)M, (uint32_t)K, (uint32_t)N, (uint32_t)a_ld, (uint32_t)c_ld);
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// The column form; n_embd must be 4096 or 5120 and an activation row whole 16 bytes.
extern "C" int r4d_logits_gemm_bf16_cols(long a, long w, long c, int M, int K, int N, int a_ld,
                                         int c_ld, long stream) {
    if (!a || !w || !c) return -1;
    if (M <= 0 || N <= 0) return -2;
    if (!a_ld) a_ld = K;
    if (!c_ld) c_ld = N;
    if (a_ld % (int)kLgVec) return -3;
    const uint32_t per = kWaves * kLgCols;
    const dim3 grid(((uint32_t)N + per - 1) / per);
    if (K == (int)(kLgKi * kThreads * kLgVec)) {
        hipLaunchKernelGGL(logits_gemm_cols_kernel, grid, dim3(kThreads), 0, (hipStream_t)stream,
                           (const uint16_t*)a, (const uint16_t*)w, (float*)c, (uint32_t)M,
                           (uint32_t)N, (uint32_t)a_ld, (uint32_t)c_ld);
    } else if (K == 5120) {
        hipLaunchKernelGGL((logits_gemm_cols_k_kernel<5120, kLgCols, kLgCols, kLgRows / 2, kLgCols,
                                                       kLgRows>),
                           grid, dim3(kThreads), 0, (hipStream_t)stream, (const uint16_t*)a,
                           (const uint16_t*)w, (float*)c, (uint32_t)M, (uint32_t)N,
                           (uint32_t)a_ld, (uint32_t)c_ld);
    } else {
        return -3;
    }
    return hipGetLastError() == hipSuccess ? 0 : -4;
}

// ============================================================== the plugin ABI entry points
//
// Unpacking RadArgs and deriving row pitches belongs to the kernel library (libr4d/r4d_args.h).
// The kernels take raw pointers and one pitch, so anything unpitched must be tight (spec 2.1).
// Before each launch an op checks:
//
//   * the dtype, from the operand itself: a row's `dtype` constraint is a necessary condition on
//     the geometry, not a promise about the tensors, and an f32 operand read as bf16 is garbage.
//   * the row pitch: r4d_rows_pitch() returns elements, or -1 (RAD_E_STRIDE) for a strided inner
//     axis.
//   * the row count, from the operand, never the `M` parameter: M is ranged, so the args hold the
//     band's upper bound (libref/ref_ops.h).
/* bf16 is the only activation width these kernels read. */
static inline int dt_bf16(const RadTensor* t) {
    return (t && t->dtype == RAD_BF16) ? RAD_OK : RAD_E_DTYPE;
}
static inline int dt_i32(const RadTensor* t) {
    return (t && (t->dtype == RAD_I32 || t->dtype == RAD_U32)) ? RAD_OK : RAD_E_DTYPE;
}

/* Opaque bytes: KV tier traffic, whose contents are whatever the attention kernel wrote. */
static inline int dt_u8(const RadTensor* t) {
    return (t && (t->dtype == RAD_U8 || t->dtype == RAD_I8)) ? RAD_OK : RAD_E_DTYPE;
}

#define R4D_NEED(x) do { const int _s = (x); if (_s != RAD_OK) return R4D_NO(_s); } while (0)

/* ------------------------------------------------------------------ embed_lookup */

enum { EL_TOK = 0, EL_WTE, EL_X };

extern "C" int r4d_rad_embed_lookup(const RadArgs* a, RadStream stream) {
    const RadTensor* tok = r4d_opt(a, EL_TOK);
    const RadTensor* wte = r4d_opt(a, EL_WTE);
    const RadTensor* x   = r4d_opt(a, EL_X);
    if (!tok || !wte || !x) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_i32(tok));
    R4D_NEED(dt_bf16(wte));
    R4D_NEED(dt_bf16(x));
    if (!r4d_contig(tok) || !r4d_contig(wte)) return R4D_NO(RAD_E_STRIDE);

    const long long n_embd = r4d_geti_or(a, "n_embd", r4d_dim(wte, (int)wte->rank - 1));
    const long long n_vocab = r4d_geti_or(a, "n_vocab", r4d_dim(wte, (int)wte->rank - 2));
    const long long voff = r4d_geti_or(a, "vocab_offset", 0);
    if (n_embd <= 0 || n_vocab <= 0 || voff < 0) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(wte) < n_vocab * n_embd) return R4D_NO(RAD_E_SHAPE);

    long long M = 0;
    const long long x_ld = r4d_rows_pitch(x, n_embd, &M);
    if (x_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || r4d_numel(tok) < M) return R4D_NO(RAD_E_SHAPE);

    const float mult = (float)r4d_getf(a, "mult", 1.0);
    /* The chained form at decode heights, where the row resolved with `chain`. */
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
    return embed_lookup_bf16_emit(r4d_addr(tok), r4d_addr(wte), r4d_addr(x),
                                  (int)M, (int)n_embd, (int)n_vocab, (int)voff, (int)x_ld,
                                  mult, stream, ch) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ embed_lookup_q */

/* Operand 4, `ahead`, is not read: it carries upcoming prompt ids for a host reader that
 * prefetches table rows from a file, and a card reads its table in place. */
enum { ELQ_TOK = 0, ELQ_WTE, ELQ_SCALE, ELQ_X };

extern "C" int r4d_rad_embed_lookup_q(const RadArgs* a, RadStream stream) {
    const RadTensor* tok = r4d_opt(a, ELQ_TOK);
    const RadTensor* wte = r4d_opt(a, ELQ_WTE);
    const RadTensor* sc  = r4d_opt(a, ELQ_SCALE);
    const RadTensor* x   = r4d_opt(a, ELQ_X);
    if (!tok || !wte || !x) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_i32(tok));
    R4D_NEED(dt_bf16(x));
    const bool q = wte->dtype == RAD_F8E4M3;
    if (!q && wte->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (sc && sc->dtype != RAD_BF16 && sc->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (sc && r4d_numel(sc) < 1) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_contig(tok) || !r4d_contig(wte)) return R4D_NO(RAD_E_STRIDE);

    const long long n_embd = r4d_geti_or(a, "n_embd", r4d_dim(wte, (int)wte->rank - 1));
    const long long n_vocab = r4d_geti_or(a, "n_vocab", r4d_dim(wte, (int)wte->rank - 2));
    const long long voff = r4d_geti_or(a, "vocab_offset", 0);
    if (n_embd <= 0 || n_vocab <= 0 || voff < 0) return R4D_NO(RAD_E_SHAPE);
    if (r4d_numel(wte) < n_vocab * n_embd) return R4D_NO(RAD_E_SHAPE);

    long long M = 0;
    const long long x_ld = r4d_rows_pitch(x, n_embd, &M);
    if (x_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || r4d_numel(tok) < M) return R4D_NO(RAD_E_SHAPE);

    return embed_lookup_q_emit((const int32_t*)r4d_addr(tok), (const void*)r4d_addr(wte), q,
                               sc ? (const void*)r4d_addr(sc) : nullptr,
                               sc && sc->dtype == RAD_F32, (uint16_t*)r4d_addr(x), M,
                               (int)n_embd, (int)n_vocab, (int)voff, x_ld, stream) == 0
               ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ gather_rows */

enum { GR_X = 0, GR_IDX, GR_Y };

extern "C" int r4d_rad_gather_rows(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = r4d_opt(a, GR_X);
    const RadTensor* idx = r4d_opt(a, GR_IDX);
    const RadTensor* y   = r4d_opt(a, GR_Y);
    if (!x || !idx || !y) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(x));
    R4D_NEED(dt_i32(idx));
    R4D_NEED(dt_bf16(y));
    if (!r4d_contig(idx)) return R4D_NO(RAD_E_STRIDE);

    const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, src = 0;
    const long long y_ld = r4d_rows_pitch(y, n, &M);
    const long long x_ld = r4d_rows_pitch(x, n, &src);
    if (y_ld < 0 || x_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || src <= 0 || r4d_numel(idx) < M) return R4D_NO(RAD_E_SHAPE);

    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
    return gather_rows_bf16_emit(r4d_addr(x), r4d_addr(idx), r4d_addr(y),
                                 (int)M, (int)n, (int)src, (int)x_ld, (int)y_ld,
                                 stream, ch) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ byte rows */
/* The u8 forms. `n` is a byte count, so r4d_rows_pitch's pitches are byte pitches. */
extern "C" int r4d_rad_gather_rows_u8(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = r4d_opt(a, GR_X);
    const RadTensor* idx = r4d_opt(a, GR_IDX);
    const RadTensor* y   = r4d_opt(a, GR_Y);
    if (!x || !idx || !y) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_u8(x));
    R4D_NEED(dt_i32(idx));
    R4D_NEED(dt_u8(y));
    if (!r4d_contig(idx)) return R4D_NO(RAD_E_STRIDE);

    const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, src = 0;
    const long long y_ld = r4d_rows_pitch(y, n, &M);
    const long long x_ld = r4d_rows_pitch(x, n, &src);
    if (y_ld < 0 || x_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || src <= 0 || r4d_numel(idx) < M) return R4D_NO(RAD_E_SHAPE);

    return gather_rows_u8_emit(r4d_addr(x), r4d_addr(idx), r4d_addr(y),
                               (int)M, (int)n, (int)src, (int)x_ld, (int)y_ld,
                               stream) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* Operands (v, idx, x), x inout: rows the call does not name are left unchanged. */
enum { SR_V = 0, SR_IDX, SR_X };

extern "C" int r4d_rad_scatter_rows_u8(const RadArgs* a, RadStream stream) {
    const RadTensor* v   = r4d_opt(a, SR_V);
    const RadTensor* idx = r4d_opt(a, SR_IDX);
    const RadTensor* x   = r4d_opt(a, SR_X);
    if (!v || !idx || !x) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_u8(v));
    R4D_NEED(dt_i32(idx));
    R4D_NEED(dt_u8(x));
    if (!r4d_contig(idx)) return R4D_NO(RAD_E_STRIDE);

    const long long n = r4d_geti_or(a, "n", r4d_dim(v, (int)v->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, dst = 0;
    const long long v_ld = r4d_rows_pitch(v, n, &M);
    const long long x_ld = r4d_rows_pitch(x, n, &dst);
    if (v_ld < 0 || x_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || dst <= 0 || r4d_numel(idx) < M) return R4D_NO(RAD_E_SHAPE);

    return scatter_rows_u8_emit(r4d_addr(v), r4d_addr(idx), r4d_addr(x),
                                (int)M, (int)n, (int)dst, (int)v_ld, (int)x_ld,
                                stream) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* The same copy for rows declared bf16 (e.g. an encoder's rows over a language model's
 * embeddings): a bf16 row of n is 2n bytes. */
extern "C" int r4d_rad_scatter_rows_bf16(const RadArgs* a, RadStream stream) {
    const RadTensor* v   = r4d_opt(a, SR_V);
    const RadTensor* idx = r4d_opt(a, SR_IDX);
    const RadTensor* x   = r4d_opt(a, SR_X);
    if (!v || !idx || !x) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(v));
    R4D_NEED(dt_i32(idx));
    R4D_NEED(dt_bf16(x));
    if (!r4d_contig(idx)) return R4D_NO(RAD_E_STRIDE);

    const long long n = r4d_geti_or(a, "n", r4d_dim(v, (int)v->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, dst = 0;
    const long long v_ld = r4d_rows_pitch(v, n, &M);
    const long long x_ld = r4d_rows_pitch(x, n, &dst);
    if (v_ld < 0 || x_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || dst <= 0 || r4d_numel(idx) < M) return R4D_NO(RAD_E_SHAPE);

    return scatter_rows_u8_emit(r4d_addr(v), r4d_addr(idx), r4d_addr(x),
                                (int)M, (int)(2 * n), (int)dst, (int)(2 * v_ld), (int)(2 * x_ld),
                                stream) == 0 ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r4d_rad_softmax2(const RadArgs* a, RadStream stream) {
    return launch_softmax2_f32(a, stream);
}

/* ------------------------------------------------------------------ cast (bf16 -> bf16) */
/* A strided row copy, which is what `cast` reduces to when both ends are the same dtype. A
 * drafter conditioned on the trunk's intermediate hidden states must copy rows out of the residual
 * stream before the next layer overwrites them, and ref's host implementation is refused in a
 * serve. libr4d's 2D copy takes byte pitches, so taps can land side by side as column slices of
 * one [T, 5 * n_embd] row. */
enum { CS_X = 0, CS_Y };

extern "C" int r4d_rad_cast(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, CS_X);
    const RadTensor* y = r4d_opt(a, CS_Y);
    if (!x || !y) return R4D_NO(RAD_E_INVAL);
    /* A copy at the dtype both sides share: bf16, or f32 (a latent kept aside and put back). */
    if (x->dtype != y->dtype || (x->dtype != RAD_BF16 && x->dtype != RAD_F32))
        return R4D_NO(RAD_E_DTYPE);
    const long long es = x->dtype == RAD_F32 ? 4 : 2;

    const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    const long long y_ld = r4d_rows_pitch(y, n, &M);
    const long long x_ld = r4d_rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0) return R4D_NO(RAD_E_STRIDE);
    /* The row count is the destination's: a tap's destination is sized for the step's ceiling
     * while the source holds the live rows, so the source need only have at least as many. */
    if (M <= 0 || Mx < M) return R4D_NO(RAD_E_SHAPE);

    return r4d_p2p_copy2d(r4d_addr(y), r4d_addr(x), y_ld * es, x_ld * es, n * es, M,
                          (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ rmsnorm */

enum { RN_X = 0, RN_W, RN_Y };

/* The norm over f32 rows into bf16 (a video decoder's f32 residual stream), at the bf16 form's
 * width so the two fold a row's sum of squares alike. */
static int rmsnorm_x_f32(const float* x, const void* w, uint16_t* y, int M, int n, float eps,
                         float wadd, float mult, int w_f32, int x_ld, int y_ld, RadStream stream) {
    const int thr = r4d_act_threads(M, n);
#define R4D_RNF_T(wf, T)                                                                        \
    hipLaunchKernelGGL((rmsnorm_kernel<wf, T, float>), dim3((uint32_t)M), dim3(T), 0,          \
                       (hipStream_t)stream, x, w, y, (uint32_t)n, eps, wadd, mult,              \
                       (uint32_t)x_ld, (uint32_t)y_ld, (uint32_t)M)
#define R4D_RNF(wf)                                                                             \
    do { if (thr == 1024)     R4D_RNF_T(wf, 1024);                                              \
         else if (thr == 512) R4D_RNF_T(wf, 512);                                               \
         else                 R4D_RNF_T(wf, 256); } while (0)
    if (w_f32) R4D_RNF(true);
    else       R4D_RNF(false);
#undef R4D_RNF
#undef R4D_RNF_T
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* `rows_form`: the row is `rmsnorm_rows`, which may take the short-row form (rmsnorm_short_kernel).
 * Every other caller passes false and gets the launch it always had. */
static int rmsnorm_emit(const RadArgs* a, RadStream s, bool rows_form) {
    const RadTensor* x = r4d_opt(a, RN_X);
    const RadTensor* w = r4d_opt(a, RN_W);
    const RadTensor* y = r4d_opt(a, RN_Y);
    if (!x || !y) return R4D_NO(RAD_E_INVAL);
    /* The row bf16, or f32 (read as it is); the output bf16. */
    if (x->dtype != RAD_BF16 && x->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    R4D_NEED(dt_bf16(y));
    const bool x_f32 = x->dtype == RAD_F32;
    /* An absent gain is one (Gemma 4's value norm, its multimodal embedder's pre-projection norm).
     * `wadd` without a gain is refused. */
    if (!w) {
        if (x_f32) return R4D_NO(RAD_E_DTYPE);
        const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
        if (n <= 0) return R4D_NO(RAD_E_SHAPE);
        if (r4d_getf(a, "wadd", 0.0) != 0.0) return R4D_NO(RAD_E_INVAL);
        long long M = 0, My = 0;
        const long long x_ld = r4d_rows_pitch(x, n, &M);
        const long long y_ld = r4d_rows_pitch(y, n, &My);
        if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
        if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);
        return rmsnorm_mult_launch(r4d_addr(x), 0, r4d_addr(y), (int)M, (int)n,
                                (float)r4d_getf(a, "eps", 1e-6), 0.0f,
                                (float)r4d_getf(a, "mult", 1.0), 0, (int)x_ld, (int)y_ld,
                                (long)(uintptr_t)s, r4d_geti_or(a, "chain", 0) != 0) == 0
                   ? RAD_OK : RAD_E_DEVICE;
    }
    if (!r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);
    /* The gain may be f32 (as plugins declare norm gains) or bf16; its width is read off the
     * operand rather than assumed. */
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const int w_f32 = w->dtype == RAD_F32;

    const long long n = r4d_geti_or(a, "n", r4d_dim(w, (int)w->rank - 1));
    if (n <= 0 || r4d_numel(w) < n) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &M);
    const long long y_ld = r4d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);

    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    if (x_f32)
        return rmsnorm_x_f32((const float*)x->data, w->data, (uint16_t*)y->data, (int)M, (int)n,
                             eps, wadd, (float)r4d_getf(a, "mult", 1.0), w_f32, (int)x_ld,
                             (int)y_ld, s);
    return rmsnorm_mult_launch(r4d_addr(x), r4d_addr(w), r4d_addr(y), (int)M, (int)n, eps, wadd,
                            (float)r4d_getf(a, "mult", 1.0),
                            w_f32, (int)x_ld, (int)y_ld, (long)(uintptr_t)s,
                            r4d_geti_or(a, "chain", 0) != 0, rows_form) == 0
               ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int r4d_rad_rmsnorm(const RadArgs* a, RadStream s) {
    return rmsnorm_emit(a, s, false);
}

/* `rmsnorm_rows`: the same norm, whose launch may take the short-row form (n <= 256 at 1024 rows
 * or more, the head norms of a prefill step). Byte-identical to the row above at every width. */
extern "C" int r4d_rad_rmsnorm_rows(const RadArgs* a, RadStream s) {
    return rmsnorm_emit(a, s, true);
}

/* ------------------------------------------------------------------ add_rmsnorm */

enum { AN_X = 0, AN_A, AN_W, AN_Y };

extern "C" int r4d_rad_add_rmsnorm(const RadArgs* a, RadStream s) {
    int emit_rc = RAD_OK;
    const RadTensor* x  = r4d_opt(a, AN_X);
    const RadTensor* ad = r4d_opt(a, AN_A);
    const RadTensor* w  = r4d_opt(a, AN_W);
    const RadTensor* y  = r4d_opt(a, AN_Y);
    if (!x || !ad || !w || !y) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(x));
    R4D_NEED(dt_bf16(ad));
    R4D_NEED(dt_bf16(y));
    if (!r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const bool w_f32 = w->dtype == RAD_F32;
    const long long n = r4d_geti_or(a, "n", r4d_dim(w, (int)w->rank - 1));
    if (n <= 0 || r4d_numel(w) < n) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Ma = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &M);
    const long long a_ld = r4d_rows_pitch(ad, n, &Ma);
    const long long y_ld = r4d_rows_pitch(y, n, &My);
    if (x_ld < 0 || a_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || Ma < M || My < M) return R4D_NO(RAD_E_SHAPE);
    const float eps  = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    /* rmsnorm's width, from the same table (see rmsnorm_mult_launch) */
    const int thr = r4d_act_threads((int)M, (int)n);
    /* The chained form at decode heights, where the row resolved with `chain`. */
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
#define R4D_AN_T(wf, T)                                                                         \
    emit_rc = ch                                                                                \
        ? R4D_EMIT(s, (r4dchain_add_rmsnorm<wf, T>),                                            \
                   dim3(r4d_cliff_rows((uint32_t)M, 1, T / kWave)), dim3(T), 0,                  \
                   (uint16_t*)r4d_wp(x), (const uint16_t*)r4d_p(ad), r4d_p(w),                  \
                   (uint16_t*)r4d_wp(y), (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld,           \
                   (uint32_t)a_ld, (uint32_t)y_ld, (uint32_t)M)                                 \
        : R4D_EMIT(s, (add_rmsnorm_kernel<wf, T>),                                              \
                   dim3(r4d_cliff_rows((uint32_t)M, 1, T / kWave)), dim3(T), 0,                  \
                   (uint16_t*)r4d_wp(x), (const uint16_t*)r4d_p(ad), r4d_p(w),                  \
                   (uint16_t*)r4d_wp(y), (uint32_t)n, eps, wadd, mult, (uint32_t)x_ld,           \
                   (uint32_t)a_ld, (uint32_t)y_ld, (uint32_t)M)
#define R4D_AN(wf)                                                                              \
    do { if (thr == 1024)     R4D_AN_T(wf, 1024);                                               \
         else if (thr == 512) R4D_AN_T(wf, 512);                                                \
         else                 R4D_AN_T(wf, 256); } while (0)
    if (w_f32) R4D_AN(true);
    else       R4D_AN(false);
#undef R4D_AN
#undef R4D_AN_T
    return emit_rc;
}

/* ------------------------------------------------------------------ rmsnorm_p */

extern "C" int r4d_rad_rmsnorm_p(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* y = r4d_opt(a, 1);
    if (!x || !y) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(x));
    R4D_NEED(dt_bf16(y));

    const long long n = r4d_geti_or(a, "n", r4d_dim(x, (int)x->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &M);
    const long long y_ld = r4d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);

    const float eps = (float)r4d_getf(a, "eps", 1e-6);
    const int rc = r4d_rmsnorm_p_bf16(r4d_addr(x), r4d_addr(y), (int)M, (int)n, eps,
                                      (int)x_ld, (int)y_ld, (long)(uintptr_t)s);
    return rc == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ add / mul */

enum { BI_A = 0, BI_B, BI_Y };

/* Every row of each op shares this: every operand bf16, or (add_f32) every operand f32, or
 * (add_i32) every operand int32. */
static int binary(const RadArgs* a, int mul, RadStream s) {
    const RadTensor* A = r4d_opt(a, BI_A);
    const RadTensor* B = r4d_opt(a, BI_B);
    const RadTensor* Y = r4d_opt(a, BI_Y);
    if (!A || !B || !Y) return R4D_NO(RAD_E_INVAL);
    const bool f32 = Y->dtype == RAD_F32;
    const bool i32 = Y->dtype == RAD_I32;
    const uint32_t dt = f32 ? (uint32_t)RAD_F32 : i32 ? (uint32_t)RAD_I32 : (uint32_t)RAD_BF16;
    if (A->dtype != dt || B->dtype != dt || Y->dtype != dt) return R4D_NO(RAD_E_DTYPE);
    /* `div` is add's alone (mul's schema has none); 0 and non-finite values are refused, as libref
     * refuses them. */
    const double div = mul ? 1.0 : r4d_getf(a, "div", 1.0);
    if (!(div != 0.0) || !std::isfinite(div)) return R4D_NO(RAD_E_INVAL);

    const long long n = r4d_geti_or(a, "n", r4d_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Ma = 0;
    const long long y_ld = r4d_rows_pitch(Y, n, &M);
    const long long a_ld = r4d_rows_pitch(A, n, &Ma);
    if (y_ld < 0 || a_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || Ma < M) return R4D_NO(RAD_E_SHAPE);

    /* The one broadcast rule: exactly n elements against M rows broadcasts along rows (pitch 0).
     * Anything between n and M*n is a shape bug and is refused. */
    long long b_ld = 0;
    if (r4d_numel(B) == n && M > 1) {
        if (!r4d_contig(B)) return R4D_NO(RAD_E_STRIDE);
    } else {
        long long Mb = 0;
        b_ld = r4d_rows_pitch(B, n, &Mb);
        if (b_ld < 0) return R4D_NO(RAD_E_STRIDE);
        if (Mb < M) return R4D_NO(RAD_E_SHAPE);
        if (b_ld == 0) return R4D_NO(RAD_E_STRIDE);   /* 0 means broadcast; a real pitch cannot be 0 */
    }

    if (i32) {
        const uint64_t total = (uint64_t)M * (uint64_t)n;
        const uint64_t blocks = std::min<uint64_t>((total + kThreads - 1) / kThreads, 65536u);
        hipLaunchKernelGGL(binary_i32_kernel, dim3((uint32_t)blocks), dim3(kThreads), 0,
                           (hipStream_t)s, (const int32_t*)A->data, (const int32_t*)B->data,
                           (int32_t*)Y->data, (uint32_t)n, (uint32_t)a_ld, (uint32_t)b_ld,
                           (uint32_t)y_ld, mul, (float)div, total);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (f32) {
        const uint64_t total = (uint64_t)M * (uint64_t)n;
        const uint64_t blocks = std::min<uint64_t>((total + kThreads - 1) / kThreads, 65536u);
        hipLaunchKernelGGL(binary_f32_kernel, dim3((uint32_t)blocks), dim3(kThreads), 0,
                           (hipStream_t)s, (const float*)A->data, (const float*)B->data,
                           (float*)Y->data, (uint32_t)n, (uint32_t)a_ld, (uint32_t)b_ld,
                           (uint32_t)y_ld, mul, 1u, (float)div, total);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (div != 1.0) {
        hipLaunchKernelGGL(binary_kernel, dim3((uint32_t)M), dim3(kThreads), 0, (hipStream_t)s,
                           (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data,
                           (uint32_t)n, (uint32_t)a_ld, (uint32_t)b_ld, (uint32_t)y_ld, mul, 1u,
                           (float)div);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    return binary_bf16_emit(r4d_addr(A), r4d_addr(B), r4d_addr(Y), (int)M, (int)n, mul,
                            (int)a_ld, (int)b_ld, (int)y_ld, (long)(uintptr_t)s,
                            r4d_geti_or(a, "chain", 0) != 0 && M <= 64) == 0 ? RAD_OK
                                                                             : RAD_E_DEVICE;
}

extern "C" int r4d_rad_add(const RadArgs* a, RadStream s) { return binary(a, 0, s); }
extern "C" int r4d_rad_mul(const RadArgs* a, RadStream s) { return binary(a, 1, s); }

/* mul_weight: y = x * w, `w` a bf16 weight of one element (pitch -1, a scalar) or one row (pitch
 * 0, broadcast down the rows). The f32 row (mul_weight_f32) writes an f32 `y` from a bf16 or f32
 * `x`; the bf16 row a bf16 `y` from a bf16 `x`. */
extern "C" int r4d_rad_mul_weight(const RadArgs* a, RadStream s) {
    const RadTensor* X = r4d_opt(a, 0);
    const RadTensor* W = r4d_opt(a, 1);
    const RadTensor* Y = r4d_opt(a, 2);
    if (!X || !W || !Y) return R4D_NO(RAD_E_INVAL);
    const bool y_f32 = Y->dtype == RAD_F32;
    if (y_f32 ? (X->dtype != RAD_BF16 && X->dtype != RAD_F32) : X->dtype != RAD_BF16)
        return R4D_NO(RAD_E_DTYPE);
    /* The weight bf16 or f32 (a layer scale a model keeps f32; libref reads either). */
    if (W->dtype != RAD_BF16 && W->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (!y_f32 && Y->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", r4d_dim(Y, (int)Y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    const long long y_ld = r4d_rows_pitch(Y, n, &M);
    const long long x_ld = r4d_rows_pitch(X, n, &Mx);
    if (y_ld < 0 || x_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mx < M) return R4D_NO(RAD_E_SHAPE);
    long long w_ld;
    if (r4d_numel(W) == 1) w_ld = -1;
    else if (r4d_numel(W) == n && r4d_contig(W)) w_ld = 0;
    else return R4D_NO(RAD_E_SHAPE);
    if (y_f32) {
        const uint64_t total = (uint64_t)M * (uint64_t)n;
        const dim3 grid((uint32_t)std::min<uint64_t>((total + kThreads - 1) / kThreads, 65536u));
        const uint32_t ws = w_ld < 0 ? 0u : 1u;
        const bool xf = X->dtype == RAD_F32, wf = W->dtype == RAD_F32;
#define R4D_MWF(TX, TW)                                                                          \
        hipLaunchKernelGGL((mul_weight_f32_kernel<TX, TW>), grid, dim3(kThreads), 0,             \
                           (hipStream_t)s, (const TX*)X->data, (const TW*)W->data,               \
                           (float*)Y->data, (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, ws,     \
                           total)
        if (xf && wf)      R4D_MWF(float, float);
        else if (xf)       R4D_MWF(float, uint16_t);
        else if (wf)       R4D_MWF(uint16_t, float);
        else               R4D_MWF(uint16_t, uint16_t);
#undef R4D_MWF
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    if (W->dtype == RAD_F32) {
        hipLaunchKernelGGL(mul_wf32_kernel, dim3((uint32_t)M), dim3(kThreads), 0, (hipStream_t)s,
                           (const uint16_t*)X->data, (const float*)W->data, (uint16_t*)Y->data,
                           (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld, w_ld < 0 ? 0u : 1u);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    return r4d_binary_bf16(r4d_addr(X), r4d_addr(W), r4d_addr(Y), (int)M, (int)n, 1,
                           (int)x_ld, (int)w_ld, (int)y_ld,
                           (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ sigmoid */

extern "C" int r4d_rad_sigmoid(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* y = r4d_opt(a, 1);
    if (!x || !y) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(x));
    R4D_NEED(dt_bf16(y));

    /* Row-wise with a pitch: the input is usually a column slice (the gate half of an interleaved
     * [tokens, heads, 2*head_dim] projection, `n` wide inside a stride of 2n). */
    const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &M);
    const long long y_ld = r4d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);

    return sigmoid_emit(r4d_addr(x), r4d_addr(y), (int)M, (int)n, (int)x_ld, (int)y_ld,
                        (long)(uintptr_t)s, r4d_geti_or(a, "chain", 0) != 0 && M <= 64) == 0
        ? RAD_OK
        : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ fill */

extern "C" int r4d_rad_fill(const RadArgs* a, RadStream s) {
    const RadTensor* y = r4d_opt(a, 0);
    if (!y) return R4D_NO(RAD_E_INVAL);
    if (y->dtype != RAD_BF16 && y->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long y_ld = r4d_rows_pitch(y, n, &M);
    if (y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0) return R4D_NO(RAD_E_SHAPE);
    const double v = r4d_getf(a, "value", 0.0);
    const int e = (y->dtype == RAD_F32 ? r4d_fill_f32 : r4d_fill_bf16)(
        r4d_addr(y), (int)M, (int)n, (int)y_ld, (float)v, (long)(uintptr_t)s);
    return e == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ logit_softcap */

extern "C" int r4d_rad_logit_softcap(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* y = r4d_opt(a, 1);
    if (!x || !y) return R4D_NO(RAD_E_INVAL);
    /* Two legs: bf16 logits, or f32 logits as the gemm hands the sampler. */
    const bool leg_bf16 = (x->dtype == RAD_BF16) && (y->dtype == RAD_BF16);
    const bool leg_f32  = (x->dtype == RAD_F32)  && (y->dtype == RAD_F32);
    if (!leg_bf16 && !leg_f32) return R4D_NO(RAD_E_DTYPE);

    /* Gemma 4 issues cap 30.0; the default serves direct calls. A zero cap would divide by zero
     * in every lane. */
    const float cap = (float)r4d_getf(a, "cap", 30.0);
    if (!(cap > 0.0f)) return R4D_NO(RAD_E_INVAL);

    /* Row-wise with a pitch, as sigmoid. */
    const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &M);
    const long long y_ld = r4d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);

    /* The chained form at decode heights, where the row resolved with `chain`. */
    const bool ch = r4d_geti_or(a, "chain", 0) != 0 && M <= 64;
    const int rc = leg_bf16
        ? logit_softcap_bf16_emit(r4d_addr(x), r4d_addr(y), (int)M, (int)n, cap,
                                  (int)x_ld, (int)y_ld, (long)(uintptr_t)s, ch)
        : logit_softcap_f32_emit(r4d_addr(x), r4d_addr(y), (int)M, (int)n, cap,
                                 (int)x_ld, (int)y_ld, (long)(uintptr_t)s, ch);
    return rc == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ multimax */

extern "C" int r4d_rad_multimax(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* r = r4d_opt(a, 1);
    const RadTensor* t = r4d_opt(a, 2);
    const RadTensor* y = r4d_opt(a, 3);
    if (!x || !r || !t || !y) return R4D_NO(RAD_E_INVAL);
    const bool leg_bf16 = (x->dtype == RAD_BF16) && (y->dtype == RAD_BF16);
    const bool leg_f32  = (x->dtype == RAD_F32)  && (y->dtype == RAD_F32);
    if (!leg_bf16 && !leg_f32) return R4D_NO(RAD_E_DTYPE);
    if ((r->dtype != RAD_F32 && r->dtype != RAD_BF16) ||
        (t->dtype != RAD_F32 && t->dtype != RAD_BF16))
        return R4D_NO(RAD_E_DTYPE);
    if (r4d_numel(r) != 4 || r4d_numel(t) != 4 || !r4d_contig(r) || !r4d_contig(t))
        return R4D_NO(RAD_E_SHAPE);

    const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &M);
    const long long y_ld = r4d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);

    const dim3 grid((uint32_t)M, softcap_blocks_per_row((int)n));
    if (leg_f32) {
        hipLaunchKernelGGL(multimax_kernel<float>, grid, dim3(kThreads), 0, (hipStream_t)s,
                           (const float*)x->data, r->data, r->dtype, t->data, t->dtype,
                           (float*)y->data, (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld);
    } else {
        hipLaunchKernelGGL(multimax_kernel<uint16_t>, grid, dim3(kThreads), 0, (hipStream_t)s,
                           (const uint16_t*)x->data, r->data, r->dtype, t->data, t->dtype,
                           (uint16_t*)y->data, (uint32_t)n, (uint32_t)x_ld, (uint32_t)y_ld);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ scale */

extern "C" int r4d_rad_scale(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, 0);
    const RadTensor* sc = r4d_opt(a, 1);
    const RadTensor* y = r4d_opt(a, 2);
    if (!x || !sc || !y) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(x));
    R4D_NEED(dt_bf16(y));

    /* `s` is a [1] weight, f32 or bf16. An empty scalar is a shape error, not a zero. It is read
     * on the device, once per block, to avoid a device-to-host sync on the step path. */
    if (sc->dtype != RAD_F32 && sc->dtype != RAD_BF16) return R4D_NO(RAD_E_DTYPE);
    if (r4d_numel(sc) < 1) return R4D_NO(RAD_E_SHAPE);

    /* Row-wise with a pitch, as sigmoid. */
    const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &M);
    const long long y_ld = r4d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);

    return r4d_scale_bf16(r4d_addr(x), r4d_addr(sc), sc->dtype, r4d_addr(y), (int)M, (int)n,
                          (int)x_ld, (int)y_ld,
                          (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ silu_mul */

extern "C" int r4d_rad_silu_mul(const RadArgs* a, RadStream s) {
    const RadTensor* gu = r4d_opt(a, 0);
    const RadTensor* y  = r4d_opt(a, 1);
    if (!gu || !y) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(gu));
    R4D_NEED(dt_bf16(y));

    const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Mg = 0;
    const long long y_ld  = r4d_rows_pitch(y, n, &M);
    const long long gu_ld = r4d_rows_pitch(gu, 2 * n, &Mg);
    if (y_ld < 0 || gu_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mg < M) return R4D_NO(RAD_E_SHAPE);

    return silu_mul_emit(r4d_addr(gu), r4d_addr(y), (int)M, (int)n, (int)gu_ld, (int)y_ld,
                         (long)(uintptr_t)s,
                         r4d_geti_or(a, "chain", 0) != 0 && M <= 1024) == 0 ? RAD_OK
                                                                            : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ gelu_mul */

extern "C" int r4d_rad_gelu_mul(const RadArgs* a, RadStream s) {
    const RadTensor* gu = r4d_opt(a, 0);
    const RadTensor* y  = r4d_opt(a, 1);
    if (!gu || !y) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(gu));
    R4D_NEED(dt_bf16(y));

    const long long n = r4d_geti_or(a, "n", r4d_dim(y, (int)y->rank - 1));
    if (n <= 0) return R4D_NO(RAD_E_SHAPE);
    long long M = 0, Mg = 0;
    const long long y_ld  = r4d_rows_pitch(y, n, &M);
    const long long gu_ld = r4d_rows_pitch(gu, 2 * n, &Mg);
    if (y_ld < 0 || gu_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mg < M) return R4D_NO(RAD_E_SHAPE);

    const int rc = gelu_mul_emit(r4d_addr(gu), r4d_addr(y), (int)M, (int)n, (int)gu_ld, (int)y_ld,
                                 (long)(uintptr_t)s, r4d_geti_or(a, "chain", 0) != 0 && M <= 64);
    return rc == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* ------------------------------------------------------------------ rope */

enum { RP_QKV = 0, RP_POS };

/* `rows_form`: the row is `rope_rows`, which may turn every head of a (token, pair) with the one
 * angle it computed (rope_rows_kernel). Every other caller passes false. */
static int rope_emit(const RadArgs* a, RadStream s, bool rows_form) {
    const RadTensor* qkv = r4d_opt(a, RP_QKV);
    const RadTensor* pos = r4d_opt(a, RP_POS);
    if (!qkv || !pos) return R4D_NO(RAD_E_INVAL);
    if (qkv->dtype == RAD_F32) return r4d_rad_encoder_rope(a, s);
    R4D_NEED(dt_bf16(qkv));
    R4D_NEED(dt_i32(pos));
    /* A component list is read at its own pitch: a [C, M] view of a [C, P] buffer (a tower's
     * per-pass rope positions) is row-contiguous with a leading stride wider than M. */
    if (pos->rank == 2 ? pos->stride[1] != 1 : pos->stride[0] != 1)
        return R4D_NO(RAD_E_STRIDE);

    const long long head_dim  = r4d_geti_or(a, "head_dim", 0);
    const long long n_head    = r4d_geti_or(a, "n_head", 0);
    const long long n_head_kv = r4d_geti_or(a, "n_head_kv", 0);
    const long long rot       = r4d_geti_or(a, "rotary_dim", head_dim);
    if (head_dim <= 0 || n_head <= 0) return R4D_NO(RAD_E_SHAPE);
    if (rot <= 0 || rot > head_dim || (rot & 1)) return R4D_NO(RAD_E_SHAPE);

    /* `ladder`: `rotary` (default) measures the base ladder in `rot`; `head` in `head_dim` (the
     * proportional variant). */
    const char* lad = r4d_gets(a, "ladder");
    long long den = rot;
    if (lad) {
        if (!std::strcmp(lad, "head")) den = head_dim;
        else if (std::strcmp(lad, "rotary")) return R4D_NO(RAD_E_UNSUPPORTED);
    }
    /* `head` is HF's proportional RoPE: the rotation spans the whole head (pair i is
     * (i, i + head_dim/2)) and only the first rotary_dim/2 frequencies are non-zero. Pairing
     * (i, i + rot/2) instead turns the wrong channels (Gemma 4's global layers, 128 of 512) and
     * degrades long-range attention. */

    /* The mode sets how many components a position has. With [M] positions, mrope and imrope are
     * neox. With [C, M] positions and `sections`, each frequency reads its section's component
     * (docs/OPS.md, `rope`). */
    const char* mode = r4d_gets(a, "mode");
    int gptj = 0, mc = 0;
    if (mode) {
        if (!std::strcmp(mode, "gptj")) gptj = 1;
        else if (!std::strcmp(mode, "mrope")) mc = 2;
        else if (!std::strcmp(mode, "imrope")) mc = 3;
        else if (!std::strcmp(mode, "axial")) mc = 4;
        else if (std::strcmp(mode, "neox")) return R4D_NO(RAD_E_SCHEMA);
    }
    int sec[3] = { 0, 0, 0 }, n_sec = 0;
    for (const char* v = r4d_gets(a, "sections"); v && *v;) {
        char* e = nullptr;
        const long x = std::strtol(v, &e, 10);
        if (e == v) break;
        if (x <= 0 || n_sec >= 3) return R4D_NO(RAD_E_SHAPE);
        sec[n_sec++] = (int)x;
        v = e;
    }

    const long long row = (n_head + 2 * n_head_kv) * head_dim;
    long long M = 0;
    const long long pitch = r4d_rows_pitch(qkv, row, &M);
    if (pitch < 0) return R4D_NO(RAD_E_STRIDE);
    const bool multi = pos->rank >= 2;
    const long long Mp = multi ? pos->shape[1] : r4d_numel(pos);
    if (Mp <= 0 || M < Mp) return R4D_NO(RAD_E_SHAPE);
    int plane = 0;
    if (multi) {
        if (!mc || n_sec == 0) return R4D_NO(RAD_E_SHAPE);
        if (pos->shape[0] < (mc == 3 ? 3 : n_sec)) return R4D_NO(RAD_E_SHAPE);
        if (mc == 3 && n_sec != 3) return R4D_NO(RAD_E_SHAPE);
        if (mc != 3 && [&] { int t = 0; for (int c = 0; c < n_sec; ++c) t += sec[c];
                             return t != (int)(rot / 2); }())
            return R4D_NO(RAD_E_SHAPE);
        plane = (int)(pos->stride[0] >= pos->shape[1] ? pos->stride[0] : pos->shape[1]);
    }

    const float theta  = (float)r4d_getf(a, "theta", 10000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);
    const RadYarn yarn = rad_yarn_args(a);
    if (!rad_yarn_valid(yarn)) return R4D_NO(RAD_E_INVAL);
    /* No model uses YaRN with the axial vision rotary or a linear position divide. */
    if (yarn.factor != 0.0f && (mc == 4 || rscale != 1.0f)) return R4D_NO(RAD_E_UNSUPPORTED);
    /* Llama 3's scaling: one-component positions only, and never beside YaRN (libref refuses
     * both alike). */
    const RadLlama3 l3 = rad_llama3_args(a);
    if (!rad_llama3_valid(l3) || (l3.factor != 0.0f && yarn.factor != 0.0f))
        return R4D_NO(RAD_E_INVAL);
    if (l3.factor != 0.0f && (mc == 4 || multi)) return R4D_NO(RAD_E_UNSUPPORTED);
    const long long rot_off = r4d_geti_or(a, "rotary_offset", 0);
    const long long inverse = r4d_geti_or(a, "inverse", 0);
    if (inverse != 0 && inverse != 1) return R4D_NO(RAD_E_INVAL);
    if (rot_off < 0 || rot_off + rot > head_dim) return R4D_NO(RAD_E_SHAPE);
    if (den == head_dim && rot < head_dim && rot_off != 0) return R4D_NO(RAD_E_SHAPE);
    /* The Q and K heads rotate; the trailing V heads do not. */
    long long rot_l = rot, nfreq = rot / 2;
    if (den == head_dim && rot < head_dim && !multi && !gptj && mc == 0) rot_l = head_dim;
    return rope_launch(r4d_addr(qkv), r4d_addr(pos), (int)Mp, (int)head_dim,
                       (int)(n_head + n_head_kv), (int)rot_l, (int)den, gptj, theta, rscale,
                       (int)pitch, mc, sec, n_sec, plane, yarn, (long)(uintptr_t)s,
                       (int)nfreq, l3, rows_form, r4d_geti_or(a, "chain", 0) != 0 && Mp <= 64,
                       (int)rot_off, (int)inverse) == 0
        ? RAD_OK
        : RAD_E_DEVICE;
}

extern "C" int r4d_rad_rope(const RadArgs* a, RadStream s) {
    return rope_emit(a, s, false);
}

/* `rope_rows`: the same rotation, whose launch may compute one angle a (token, pair) and turn every
 * head with it (rope_rows_kernel, the same bytes) at prefill row counts. */
extern "C" int r4d_rad_rope_rows(const RadArgs* a, RadStream s) {
    return rope_emit(a, s, true);
}

/* ------------------------------------------------------------------ kv_store */

enum { KS_K = 0, KS_V, KS_SLOT, KS_CACHE };

/* Geometry shared by both stores, which differ only in the cache dtype, so the paged-layout check
 * exists once. */
struct KvStoreGeom {
    const RadTensor *k, *v, *sm, *kv;
    long long head_dim, block_size, kv_heads, n_blocks, k_ld, v_ld, T;
};

/* A token's row in a (block, head) page is head_dim * row_per_hd16 / 16 + row_extra elements. */
static int kv_store_geom(const RadArgs* a, KvStoreGeom* g, long long row_per_hd16 = 32,
                         long long row_extra = 0) {
    g->k  = r4d_opt(a, KS_K);
    g->v  = r4d_opt(a, KS_V);
    g->sm = r4d_opt(a, KS_SLOT);
    g->kv = r4d_opt(a, KS_CACHE);
    if (!g->k || !g->v || !g->sm || !g->kv) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(g->k));
    R4D_NEED(dt_bf16(g->v));
    R4D_NEED(dt_i32(g->sm));
    if (!r4d_contig(g->sm) || !r4d_contig(g->kv)) return R4D_NO(RAD_E_STRIDE);

    g->head_dim   = r4d_geti_or(a, "head_dim", r4d_dim(g->k, (int)g->k->rank - 1));
    g->block_size = r4d_geti_or(a, "block_size", 0);
    g->kv_heads   = r4d_geti_or(a, "n_head_kv", g->kv->rank == 4 ? g->kv->shape[1] : 0);
    if (g->head_dim <= 0 || g->block_size <= 0 || g->kv_heads <= 0) return R4D_NO(RAD_E_SHAPE);
    /* The shared paged layout is [n_blocks, kv_heads, block_size, 2*head_dim]; refuse a cache that
     * disagrees. */
    if (g->kv->rank != 4) return R4D_NO(RAD_E_SHAPE);
    if (g->kv->shape[1] != g->kv_heads || g->kv->shape[2] != g->block_size ||
        g->kv->shape[3] != g->head_dim * row_per_hd16 / 16 + row_extra) return R4D_NO(RAD_E_SHAPE);
    g->n_blocks = g->kv->shape[0];

    const long long lane = g->kv_heads * g->head_dim;
    long long M = 0, Mv = 0;
    g->k_ld = r4d_rows_pitch(g->k, lane, &M);
    g->v_ld = r4d_rows_pitch(g->v, lane, &Mv);
    if (g->k_ld < 0 || g->v_ld < 0) return R4D_NO(RAD_E_STRIDE);
    g->T = r4d_numel(g->sm);
    if (g->T <= 0 || M < g->T || Mv < g->T) return R4D_NO(RAD_E_SHAPE);
    return RAD_OK;
}

extern "C" int r4d_rad_kv_store(const RadArgs* a, RadStream s) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    R4D_NEED(dt_bf16(g.kv));

    return kv_store_emit(r4d_addr(g.k), r4d_addr(g.v), r4d_addr(g.sm), r4d_addr(g.kv),
                         (int)g.T, (int)g.head_dim, (int)g.kv_heads, (int)g.block_size,
                         (int)g.n_blocks, (int)g.k_ld, (int)g.v_ld, (long)(uintptr_t)s,
                         r4d_geti_or(a, "chain", 0) != 0 && g.T <= 64) == 0 ? RAD_OK
                                                                           : RAD_E_DEVICE;
}

/* The E4M3 store. `k_scale` and `v_scale` are the attention side's descales (one per sequence and
 * head there, a constant here); 1.0 is vLLM's default and the fp8kv kernels' assumption when the
 * descale operands are absent. */
extern "C" int r4d_rad_kv_store_fp8(const RadArgs* a, RadStream stream) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_F8E4M3) return R4D_NO(RAD_E_DTYPE);
    /* Four columns per thread, so a head must be whole groups. */
    if (g.head_dim % 4) return R4D_NO(RAD_E_SHAPE);

    const double ks = r4d_getf(a, "k_scale", 1.0);
    const double vs = r4d_getf(a, "v_scale", 1.0);
    if (!(ks > 0.0) || !(vs > 0.0)) return R4D_NO(RAD_E_INVAL);

    return kv_store_fp8_emit(r4d_addr(g.k), r4d_addr(g.v), r4d_addr(g.sm), r4d_addr(g.kv),
                             (int)g.T, (int)g.head_dim, (int)g.kv_heads, (int)g.block_size,
                             (int)g.n_blocks, (int)g.k_ld, (int)g.v_ld,
                             (float)ks, (float)vs, stream) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* The int8 store: the cache's last extent is a token's row, 2 * head_dim + 4 bytes. A workgroup is
 * a head's dims rounded up to whole waves. */
extern "C" int r4d_rad_kv_store_i8(const RadArgs* a, RadStream stream) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, 32, 4);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_I8) return R4D_NO(RAD_E_DTYPE);
    if (g.head_dim % 4 || g.head_dim > 1024) return R4D_NO(RAD_E_SHAPE);
    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    const uint32_t thr = (uint32_t)((g.head_dim + 31) / 32 * 32);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0 && g.T <= 64;
    return R4D_EMIT(stream, (chain ? r4dchain_kv_store_i8 : kv_store_i8_kernel),
                    dim3((uint32_t)g.T, (uint32_t)g.kv_heads), dim3(thr),
                    0, (const uint16_t*)r4d_addr(g.k), (const uint16_t*)r4d_addr(g.v),
                    (const int32_t*)r4d_addr(g.sm), (uint8_t*)r4d_addr(g.kv),
                    (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                    (uint32_t)g.n_blocks, (uint32_t)k_ld, (uint32_t)v_ld) == RAD_OK ? RAD_OK
                                                                                    : RAD_E_DEVICE;
}

/* The store of a streamed group: kv_store's geometry and conversion (E4M3, or bf16 with no
 * descales), plus the residency map `res` (read, never written: residency is the resolve's) and the
 * host mirror `host`. Both are one block a row of the same byte pitch. State faults are guarded,
 * not refused (see kv_store_streamed_kernel). */
static int kv_store_streamed_i8(const RadArgs* a, RadStream stream);
static int kv_store_i4r_launch(const RadArgs* a, RadStream stream, bool streamed);
extern "C" int r4d_rad_kv_store_streamed(const RadArgs* a, RadStream stream) {
    const RadTensor* kvt = r4d_opt(a, 3);
    if (kvt && kvt->dtype == RAD_I8) return kv_store_streamed_i8(a, stream);
    if (kvt && (kvt->dtype == RAD_I4R || kvt->dtype == RAD_I6R))
        return kv_store_i4r_launch(a, stream, true);
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g);
    if (rc != RAD_OK) return rc;
    if (g.kv->dtype != RAD_F8E4M3 && g.kv->dtype != RAD_BF16)
        return R4D_NO(RAD_E_UNSUPPORTED);
    /* Four columns per thread, so a head must be whole groups. */
    if (g.head_dim % 4) return R4D_NO(RAD_E_SHAPE);

    const RadTensor* res  = r4d_opt(a, 4);
    const RadTensor* host = r4d_opt(a, 5);
    if (!res || !host) return R4D_NO(RAD_E_INVAL);
    if (res->dtype != RAD_I32 || !r4d_contig(res)) return R4D_NO(RAD_E_STRIDE);
    if (host->dtype != RAD_U8 || !r4d_contig(host) || host->rank != 2)
        return R4D_NO(RAD_E_STRIDE);

    const long long row    = g.kv_heads * g.block_size * 2 * g.head_dim *
                             (g.kv->dtype == RAD_BF16 ? 2 : 1);
    const long long blocks = host->shape[0], slots = g.kv->shape[0];
    if (blocks <= 0 || slots <= 0 || row <= 0) return R4D_NO(RAD_E_SHAPE);
    /* Both planes are dense rows of one block, so the same offset addresses the same element. */
    if (host->shape[1] != row || host->stride[0] != row) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(res) < blocks) return R4D_NO(RAD_E_SHAPE);

    const double ks = r4d_getf(a, "k_scale", 1.0);
    const double vs = r4d_getf(a, "v_scale", 1.0);
    if (!(ks > 0.0) || !(vs > 0.0)) return R4D_NO(RAD_E_INVAL);

    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    const bool bf16 = g.kv->dtype == RAD_BF16;
    /* kv_store_bf16 stores the value itself, so a bf16 group uses no descales. */
    const float k_inv = bf16 ? 1.0f : (float)(1.0 / ks);
    const float v_inv = bf16 ? 1.0f : (float)(1.0 / vs);
    if (bf16)
        return R4D_EMIT(stream, kv_store_streamed_kernel<1>, dim3((uint32_t)g.T), dim3(kThreads),
                        0, (const uint16_t*)r4d_addr(g.k), (const uint16_t*)r4d_addr(g.v),
                        (const int32_t*)r4d_addr(g.sm), (uint8_t*)r4d_addr(g.kv),
                        (const int32_t*)r4d_addr(res), (uint8_t*)r4d_addr(host),
                        (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                        (uint32_t)blocks, (uint32_t)slots, (uint32_t)k_ld, (uint32_t)v_ld,
                        k_inv, v_inv) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
    return R4D_EMIT(stream, kv_store_streamed_kernel<0>, dim3((uint32_t)g.T), dim3(kThreads), 0,
                    (const uint16_t*)r4d_addr(g.k), (const uint16_t*)r4d_addr(g.v),
                    (const int32_t*)r4d_addr(g.sm), (uint8_t*)r4d_addr(g.kv),
                    (const int32_t*)r4d_addr(res), (uint8_t*)r4d_addr(host),
                    (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                    (uint32_t)blocks, (uint32_t)slots, (uint32_t)k_ld, (uint32_t)v_ld,
                    k_inv, v_inv) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
}

/* The same into the int8 cache: kv_store_i8's workgroup, a head's dims one a lane, and a row of
 * 2 * head_dim + 4 bytes in both planes. */
static int kv_store_streamed_i8(const RadArgs* a, RadStream stream) {
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, 32, 4);
    if (rc != RAD_OK) return rc;
    if (g.head_dim % 4 || g.head_dim > 1024) return R4D_NO(RAD_E_SHAPE);
    const RadTensor* res  = r4d_opt(a, 4);
    const RadTensor* host = r4d_opt(a, 5);
    if (!res || !host) return R4D_NO(RAD_E_INVAL);
    if (res->dtype != RAD_I32 || !r4d_contig(res)) return R4D_NO(RAD_E_STRIDE);
    if (host->dtype != RAD_U8 || !r4d_contig(host) || host->rank != 2)
        return R4D_NO(RAD_E_STRIDE);
    const long long row    = g.kv_heads * g.block_size * (2 * g.head_dim + 4);
    const long long blocks = host->shape[0], slots = g.kv->shape[0];
    if (blocks <= 0 || slots <= 0 || row <= 0) return R4D_NO(RAD_E_SHAPE);
    if (host->shape[1] != row || host->stride[0] != row) return R4D_NO(RAD_E_STRIDE);
    if (r4d_numel(res) < blocks) return R4D_NO(RAD_E_SHAPE);
    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    return R4D_EMIT(stream, kv_store_streamed_i8_kernel, dim3((uint32_t)g.T, (uint32_t)g.kv_heads),
                    dim3((uint32_t)((g.head_dim + 31) / 32 * 32)), 0,
                    (const uint16_t*)r4d_addr(g.k), (const uint16_t*)r4d_addr(g.v),
                    (const int32_t*)r4d_addr(g.sm), (uint8_t*)r4d_addr(g.kv),
                    (const int32_t*)r4d_addr(res), (uint8_t*)r4d_addr(host),
                    (uint32_t)g.head_dim, (uint32_t)g.kv_heads, (uint32_t)g.block_size,
                    (uint32_t)blocks, (uint32_t)slots, (uint32_t)k_ld,
                    (uint32_t)v_ld) == RAD_OK ? RAD_OK : RAD_E_DEVICE;
}

/* The rotated int4 / int6 store, plain and streamed (abi/rad_kv_i4r.h): the cache's last extent is a
 * token's row of rad_kvr_row_bytes (head_dim + 4, 1.5 head_dim + 4); head_dim 64, 128 or 256. Two
 * waves a (token, head). The streamed form takes the residency map and the host mirror as
 * kv_store_streamed_i8 does. */
static int kv_store_i4r_launch(const RadArgs* a, RadStream stream, bool streamed) {
    const RadTensor* kvt = r4d_opt(a, KS_CACHE);
    const int bits = kvt ? rad_kvr_bits(kvt->dtype) : 0;
    if (!bits) return R4D_NO(RAD_E_DTYPE);
    KvStoreGeom g{};
    const int rc = kv_store_geom(a, &g, 4 * bits, 4);   /* head_dim * bits / 4 + 4 */
    if (rc != RAD_OK) return rc;
    if (g.head_dim != 64 && g.head_dim != 128 && g.head_dim != 256) return R4D_NO(RAD_E_SHAPE);
    const RadTensor* res  = streamed ? r4d_opt(a, 4) : nullptr;
    const RadTensor* host = streamed ? r4d_opt(a, 5) : nullptr;
    long long blocks = g.n_blocks;
    const long long slots = g.kv->shape[0];
    if (streamed) {
        if (!res || !host) return R4D_NO(RAD_E_INVAL);
        if (res->dtype != RAD_I32 || !r4d_contig(res)) return R4D_NO(RAD_E_STRIDE);
        if (host->dtype != RAD_U8 || !r4d_contig(host) || host->rank != 2)
            return R4D_NO(RAD_E_STRIDE);
        const long long row = g.kv_heads * g.block_size * rad_kvr_row_bytes(g.head_dim, bits);
        blocks = host->shape[0];
        if (blocks <= 0 || slots <= 0 || row <= 0) return R4D_NO(RAD_E_SHAPE);
        if (host->shape[1] != row || host->stride[0] != row) return R4D_NO(RAD_E_STRIDE);
        if (r4d_numel(res) < blocks) return R4D_NO(RAD_E_SHAPE);
    }
    const long long k_ld = g.k_ld ? g.k_ld : g.kv_heads * g.head_dim;
    const long long v_ld = g.v_ld ? g.v_ld : g.kv_heads * g.head_dim;
    /* The host's 1 / sqrtf(head_dim), so the device multiplies by the same f32 (rad_kv_i4r_norm). */
    const float nrm = 1.0f / sqrtf((float)g.head_dim);
    const bool chain = !streamed && r4d_geti_or(a, "chain", 0) != 0 && g.T <= 64;
#define R4D_KVR_E(KER, HD, ST)                                                                   \
    (bits == 6 ? R4D_KVR_E2(KER, HD, 6, ST) : R4D_KVR_E2(KER, HD, 4, ST))
#define R4D_KVR_E2(KER, HD, B, ST)                                                               \
    R4D_EMIT(stream, (KER<HD, B, ST>), dim3((uint32_t)g.T, (uint32_t)g.kv_heads), dim3(64), 0,   \
             (const uint16_t*)r4d_addr(g.k), (const uint16_t*)r4d_addr(g.v),                     \
             (const int32_t*)r4d_addr(g.sm), (uint8_t*)r4d_addr(g.kv),                           \
             (const int32_t*)(res ? r4d_addr(res) : 0), (uint8_t*)(host ? r4d_addr(host) : 0),   \
             (uint32_t)g.kv_heads, (uint32_t)g.block_size, (uint32_t)blocks, (uint32_t)slots,    \
             (uint32_t)k_ld, (uint32_t)v_ld, nrm, rad_kv_i4r_rot_mask())
#define R4D_KVR_HD(HD)                                                                           \
    (streamed ? R4D_KVR_E(kv_store_i4r_kernel, HD, 1)                                            \
              : chain ? R4D_KVR_E(r4dchain_kv_store_i4r, HD, 0) : R4D_KVR_E(kv_store_i4r_kernel, HD, 0))
    const int erc = g.head_dim == 64 ? R4D_KVR_HD(64) : g.head_dim == 128 ? R4D_KVR_HD(128)
                                                                         : R4D_KVR_HD(256);
#undef R4D_KVR_HD
#undef R4D_KVR_E2
#undef R4D_KVR_E
    return erc == RAD_OK ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int r4d_rad_kv_store_i4r(const RadArgs* a, RadStream stream) {
    return kv_store_i4r_launch(a, stream, false);
}

/* ------------------------------------------------------------------ logits_gemm
 *
 * gemm_nt's arithmetic with `n_vocab`/`n_embd` for N/K, but writing f32 (see the kernel above).
 * M is one row per sampled position: `gather_rows` runs first, since ungathered logits at
 * max_tok 8192 and a 248K vocabulary would be 8 GiB. */

enum { LG_X = 0, LG_W, LG_Y };

extern "C" int r4d_rad_logits_gemm(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, LG_X);
    const RadTensor* w = r4d_opt(a, LG_W);
    const RadTensor* y = r4d_opt(a, LG_Y);
    if (!x || !w || !y) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(x));
    R4D_NEED(dt_bf16(w));
    /* f32 output, checked. */
    if (y->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);

    const long long n_vocab = r4d_geti_or(a, "n_vocab", r4d_dim(w, 0));
    const long long n_embd  = r4d_geti_or(a, "n_embd", r4d_dim(w, 1));
    if (n_vocab <= 0 || n_embd <= 0) return R4D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd)
        return R4D_NO(RAD_E_SHAPE);

    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n_embd, &M);
    const long long y_ld = r4d_rows_pitch(y, n_vocab, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(x->data, 16) || !r4d_aligned(w->data, 16)) return R4D_NO(RAD_E_ALIGN);

    return r4d_logits_gemm_bf16(r4d_addr(x), r4d_addr(w), r4d_addr(y), (int)M, (int)n_embd,
                                (int)n_vocab, (int)x_ld, (int)y_ld,
                                (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}

/* logits_gemm_bf16_cols: the operands and checks above, then the column form at the n_embd of its
 * row's constraint, with the activation's rows whole 16 bytes. */
extern "C" int r4d_rad_logits_gemm_cols(const RadArgs* a, RadStream s) {
    const RadTensor* x = r4d_opt(a, LG_X);
    const RadTensor* w = r4d_opt(a, LG_W);
    const RadTensor* y = r4d_opt(a, LG_Y);
    if (!x || !w || !y) return R4D_NO(RAD_E_INVAL);
    R4D_NEED(dt_bf16(x));
    R4D_NEED(dt_bf16(w));
    if (y->dtype != RAD_F32) return R4D_NO(RAD_E_DTYPE);
    if (!r4d_contig(w)) return R4D_NO(RAD_E_STRIDE);
    const long long n_vocab = r4d_geti_or(a, "n_vocab", r4d_dim(w, 0));
    const long long n_embd  = r4d_geti_or(a, "n_embd", r4d_dim(w, 1));
    if (n_vocab <= 0 || (n_embd != 4096 && n_embd != 5120)) return R4D_NO(RAD_E_SHAPE);
    if (w->rank != 2 || w->shape[0] != n_vocab || w->shape[1] != n_embd)
        return R4D_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n_embd, &M);
    const long long y_ld = r4d_rows_pitch(y, n_vocab, &My);
    if (x_ld < 0 || y_ld < 0) return R4D_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return R4D_NO(RAD_E_SHAPE);
    if (!r4d_aligned(x->data, 16) || !r4d_aligned(w->data, 16) || x_ld % 8)
        return R4D_NO(RAD_E_ALIGN);
    return r4d_logits_gemm_bf16_cols(r4d_addr(x), r4d_addr(w), r4d_addr(y), (int)M, (int)n_embd,
                                     (int)n_vocab, (int)x_ld, (int)y_ld,
                                     (long)(uintptr_t)s) == 0 ? RAD_OK : RAD_E_DEVICE;
}
