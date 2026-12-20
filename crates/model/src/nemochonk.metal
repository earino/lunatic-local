// Native Apple Silicon Metal 4 / Metal 3 shaders for
// `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral 5 Nano / ML5).
//
// Selected at compile time via `#define OP <id>` (entry point `main0`).
// Dynamic per-step values travel in `NcFrame` (buffer 0 for dynamic ops) so
// Metal 4 `RecordedCmd` graphs replay without re-recording.
//
// M5 NAX / Metal 4 MPP compliance:
//   - Guarded by `USE_MPP && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)`.
//   - `matmul2d` requires `SUB_M % 16 == 0 || SUB_N % 16 == 0`.
//   - Cooperative tensor output coords are `(N, M)` innermost-first:
//     `coord[0]` = token `N`, `coord[1]` = output row `M`.

#include <metal_stdlib>

#ifndef USE_MPP
#define USE_MPP 0
#endif

#if USE_MPP && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__) && (OP == 10 || OP == 12)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define NC_MPP 1
#else
#define NC_MPP 0
#endif

using namespace metal;

// ============================================================================
// Shared parameter structs & LUTs
// ============================================================================

struct NcFrame {
    int base_pos;
    int num_tokens;
    int tok_slot;
    int save_ckpts;
    int topk;
    int max_seq_kv;
    int num_splits;
    int pad0;
};

// 256-entry exact E4M3FN -> FP32 table (1 KiB, stays pinned in constant cache).
constant float NC_E4M3_LUT[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, NAN,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, -NAN,
};

inline float nc_e2m1_fast(uint n) {
    uint m = n & 7u;
    uint mag = select((m & 1u) * 0x3F000000u, (m + 252u) << 22u, m >= 2u);
    return as_type<float>(((n & 8u) << 28u) | mag);
}

inline float nc_mxfp4_dot8_w(float4 wl, float4 wh, float4 a, float4 b) {
    float s0 = fma(wl.x, a.x, fma(wl.y, a.y, fma(wl.z, a.z, wl.w * a.w)));
    float s1 = fma(wh.x, b.x, fma(wh.y, b.y, fma(wh.z, b.z, wh.w * b.w)));
    return s0 + s1;
}

inline float nc_mxfp4_dot8(uint wd, float4 a, float4 b) {
    float4 wl = float4(nc_e2m1_fast(wd), nc_e2m1_fast(wd >> 4u), nc_e2m1_fast(wd >> 8u), nc_e2m1_fast(wd >> 12u));
    float4 wh = float4(nc_e2m1_fast(wd >> 16u), nc_e2m1_fast(wd >> 20u), nc_e2m1_fast(wd >> 24u), nc_e2m1_fast(wd >> 28u));
    return nc_mxfp4_dot8_w(wl, wh, a, b);
}

inline float nc_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort nc_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return ushort((u >> 16) | 0x0040u);
        return ushort(u >> 16);
    }
    uint lsb = (u >> 16) & 1u;
    return ushort((u + 0x7FFFu + lsb) >> 16);
}

inline float nc_round_bf16(float x) {
    return nc_bf16_to_f32(nc_f32_to_bf16(x));
}

inline float nc_e8m0_to_f32(uchar c) {
    uint b = uint(c) << 23;
    b = (c == 0u) ? 0x00400000u : b;
    b = (c == 255u) ? 0x7FC00000u : b;
    return as_type<float>(b);
}

inline uchar nc_e4m3_from_f32(float x) {
    if (isnan(x)) return 0x7Fu;
    uint u = as_type<uint>(x);
    uchar s = uchar((u >> 24) & 0x80u);
    float a = fabs(x);
    if (a >= 448.0f) return s | 0x7Eu;
    if (a < 0.015625f) {
        float q = a * 512.0f;
        uint m = uint(rint(q));
        return (m >= 8u) ? (s | 0x08u) : (s | uchar(m));
    }
    uint bits = as_type<uint>(a);
    int e = int((bits >> 23) & 0xFFu) - 120; // -127 + 7
    uint mant23 = bits & 0x7FFFFFu;
    uint mant3 = mant23 >> 20;
    uint rem = mant23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant3 & 1u) != 0u)) {
        mant3 += 1u;
        if (mant3 == 8u) {
            mant3 = 0u;
            e += 1;
        }
    }
    if (e > 15 || (e == 15 && mant3 > 6u)) return s | 0x7Eu;
    return s | uchar((e << 3) | mant3);
}

inline void nc_upward_pow2_scale(float amax, float floor_val, float fp8_max,
                                 thread float& scale_out, thread float& inv_out, thread uchar& exp_out) {
    float a = fmax(amax, floor_val);
    float raw = a / fp8_max;
    uint bits = (as_type<uint>(raw) + 0x007FFFFFu) & 0x7F800000u;
    uint exp = (bits >> 23) & 0xFFu;
    if (exp > 254u) exp = 254u;
    exp_out = uchar(exp);
    scale_out = (exp == 0u) ? 0.0f : as_type<float>(exp << 23);
    inv_out = (scale_out == 0.0f) ? 0.0f : (1.0f / scale_out);
}

inline float nc_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float nc_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float nc_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float nc_clamped_relu2_f32(float x, float scale) {
    if (x <= 0.0f) return 0.0f;
    float t = (x >= 10.0f * scale) ? 1.0f : tanh(x / scale);
    float c = nc_round_bf16(scale * t);
    return nc_round_bf16(c * c);
}

inline ushort nc_float_to_ord_u16(float x) {
    if (x == 0.0f) x = 0.0f;
    ushort b = nc_f32_to_bf16(x);
    return (b & 0x8000u) ? ushort(~b) : ushort(b | 0x8000u);
}

inline float nc_tg_sum(float val, threadgroup float* smem, uint tid, uint threads) {
    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    uint n_warps = threads >> 5u;
    val = simd_sum(val);
    if (lane == 0u) smem[wid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < n_warps) ? smem[tid] : 0.0f;
    if (wid == 0u) {
        tot = simd_sum(tot);
        if (lane == 0u) smem[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float nc_tg_max(float val, threadgroup float* smem, uint tid, uint threads) {
    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    uint n_warps = threads >> 5u;
    val = simd_max(val);
    if (lane == 0u) smem[wid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (tid < n_warps) ? smem[tid] : -INFINITY;
    if (wid == 0u) {
        tot = simd_max(tot);
        if (lane == 0u) smem[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

// ============================================================================
// OP 1: embed_init_wide
// bufs: [0] frame, [1] tokens (int32), [2] embed_w (bf16), [3] streams_out (bf16)
// push: dim, num_residuals, vocab_size, tok_offset
// ============================================================================
#if OP == 1
struct P1 { int dim; int num_residuals; int vocab_size; int tok_offset; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const int* tokens [[buffer(1)]],
    device const ushort* embed_w [[buffer(2)]],
    device ushort* streams_out [[buffer(3)]],
    constant P1& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 nt_v [[threads_per_threadgroup]]
) {
    uint nt = nt_v.x;
    int t = int(tg.x);
    if (t >= frame.num_tokens) return;
    int tok = tokens[p.tok_offset + t];
    if (tok < 0 || tok >= p.vocab_size) tok = 0;
    device const ushort* src = embed_w + long(tok) * p.dim;
    device ushort* dst = streams_out + long(t) * p.num_residuals * p.dim;
    for (int c = int(tid); c < p.dim; c += int(nt)) {
        ushort v = src[c];
        for (int s = 0; s < p.num_residuals; ++s) {
            dst[s * p.dim + c] = v;
        }
    }
}

// ============================================================================
// OP 2: wide_write_read_rmsnorm
// flags: bit0=has_update, bit1=has_extra, bit2=has_out1, bit3=has_out2
// bufs: [0] frame, [1] streams, [2] update, [3] extra_update,
//       [4] write_logit, [5] ret_logit, [6] read_logit1, [7] norm_w1, [8] out1,
//       [9] read_logit2, [10] norm_w2, [11] out2
// ============================================================================
#elif OP == 2
struct P2 { int dim; int num_residuals; uint flags; float max_forget; float eps; int pad0; int pad1; int pad2; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device ushort* streams [[buffer(1)]],
    device const ushort* update [[buffer(2)]],
    device const ushort* extra_update [[buffer(3)]],
    device const ushort* write_logit [[buffer(4)]],
    device const ushort* ret_logit [[buffer(5)]],
    device const ushort* read_logit1 [[buffer(6)]],
    device const ushort* norm_w1 [[buffer(7)]],
    device ushort* out1 [[buffer(8)]],
    device const ushort* read_logit2 [[buffer(9)]],
    device const ushort* norm_w2 [[buffer(10)]],
    device ushort* out2 [[buffer(11)]],
    constant P2& p [[buffer(12)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 nt_v [[threads_per_threadgroup]]
) {
    uint nt = nt_v.x;
    int t = int(tg.x);
    if (t >= frame.num_tokens) return;
    threadgroup float sm_red[8];
    threadgroup float sm_w[4], sm_ret[4], sm_rd1[4], sm_rd2[4];
    bool has_upd = (p.flags & 1u) != 0u;
    bool has_ext = (p.flags & 2u) != 0u;
    bool has_o1 = (p.flags & 4u) != 0u;
    bool has_o2 = (p.flags & 8u) != 0u;
    int nr = p.num_residuals;
    if (int(tid) < nr) {
        int s = int(tid);
        sm_w[s] = has_upd ? nc_round_bf16(2.0f * nc_sigmoid(nc_bf16_to_f32(write_logit[s]))) : 0.0f;
        sm_ret[s] = has_upd ? nc_round_bf16(1.0f - p.max_forget * nc_sigmoid(-nc_bf16_to_f32(ret_logit[s]))) : 1.0f;
        sm_rd1[s] = has_o1 ? nc_round_bf16(nc_sigmoid(nc_bf16_to_f32(read_logit1[s]))) : 0.0f;
        sm_rd2[s] = has_o2 ? nc_round_bf16(nc_sigmoid(nc_bf16_to_f32(read_logit2[s]))) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device ushort* st_t = streams + long(t) * nr * p.dim;
    device const ushort* upd_t = update + long(t) * p.dim;
    device const ushort* ext_t = extra_update + long(t) * p.dim;

    float r_x1[16];
    float r_x2[16];
    bool reg_cache = (p.dim <= 4096 && nt == 256u);
    float sq1 = 0.0f, sq2 = 0.0f;
    if (reg_cache) {
        for (int idx = 0; idx < 16; ++idx) {
            int c = int(tid) + idx * 256;
            r_x1[idx] = 0.0f;
            r_x2[idx] = 0.0f;
            if (c < p.dim) {
                float u = 0.0f;
                if (has_upd) {
                    u = nc_bf16_to_f32(upd_t[c]);
                    if (has_ext) u = nc_round_bf16(u + nc_bf16_to_f32(ext_t[c]));
                }
                float m1 = 0.0f, m2 = 0.0f;
                for (int s = 0; s < 3; ++s) {
                    if (s < nr) {
                        float ys = nc_bf16_to_f32(st_t[s * p.dim + c]);
                        if (has_upd) {
                            ys = nc_round_bf16(ys * sm_ret[s] + u * sm_w[s]);
                            st_t[s * p.dim + c] = nc_f32_to_bf16(ys);
                        }
                        if (has_o1) m1 += sm_rd1[s] * ys;
                        if (has_o2) m2 += sm_rd2[s] * ys;
                    }
                }
                if (has_o1) { m1 = nc_round_bf16(m1); sq1 += m1 * m1; r_x1[idx] = m1; }
                if (has_o2) { m2 = nc_round_bf16(m2); sq2 += m2 * m2; r_x2[idx] = m2; }
            }
        }
    } else {
        for (int c = int(tid); c < p.dim; c += int(nt)) {
            float u = 0.0f;
            if (has_upd) {
                u = nc_bf16_to_f32(upd_t[c]);
                if (has_ext) u = nc_round_bf16(u + nc_bf16_to_f32(ext_t[c]));
            }
            float m1 = 0.0f, m2 = 0.0f;
            for (int s = 0; s < nr; ++s) {
                float ys = nc_bf16_to_f32(st_t[s * p.dim + c]);
                if (has_upd) {
                    ys = nc_round_bf16(ys * sm_ret[s] + u * sm_w[s]);
                    st_t[s * p.dim + c] = nc_f32_to_bf16(ys);
                }
                if (has_o1) m1 += sm_rd1[s] * ys;
                if (has_o2) m2 += sm_rd2[s] * ys;
            }
            if (has_o1) { m1 = nc_round_bf16(m1); sq1 += m1 * m1; }
            if (has_o2) { m2 = nc_round_bf16(m2); sq2 += m2 * m2; }
        }
    }
    if (!has_o1 && !has_o2) return;
    float rstd1 = has_o1 ? rsqrt(nc_tg_sum(sq1, sm_red, tid, nt) / float(p.dim) + p.eps) : 0.0f;
    float rstd2 = has_o2 ? rsqrt(nc_tg_sum(sq2, sm_red, tid, nt) / float(p.dim) + p.eps) : 0.0f;
    device ushort* o1_t = out1 + long(t) * p.dim;
    device ushort* o2_t = out2 + long(t) * p.dim;
    if (reg_cache) {
        for (int idx = 0; idx < 16; ++idx) {
            int c = int(tid) + idx * 256;
            if (c < p.dim) {
                if (has_o1) o1_t[c] = nc_f32_to_bf16(r_x1[idx] * rstd1 * nc_bf16_to_f32(norm_w1[c]));
                if (has_o2) o2_t[c] = nc_f32_to_bf16(r_x2[idx] * rstd2 * nc_bf16_to_f32(norm_w2[c]));
            }
        }
        return;
    }
    for (int c = int(tid); c < p.dim; c += int(nt)) {
        float m1 = 0.0f, m2 = 0.0f;
        for (int s = 0; s < nr; ++s) {
            float ys = nc_bf16_to_f32(st_t[s * p.dim + c]);
            if (has_o1) m1 += sm_rd1[s] * ys;
            if (has_o2) m2 += sm_rd2[s] * ys;
        }
        if (has_o1) o1_t[c] = nc_f32_to_bf16(nc_round_bf16(m1) * rstd1 * nc_bf16_to_f32(norm_w1[c]));
        if (has_o2) o2_t[c] = nc_f32_to_bf16(nc_round_bf16(m2) * rstd2 * nc_bf16_to_f32(norm_w2[c]));
    }
}

// ============================================================================
// OP 3: clamped_relu2_bf16
// bufs: [0] frame, [1] inp (bf16), [2] out (bf16)
// push: hidden_dim, clamp_scale
// ============================================================================
#elif OP == 3
struct P3 { int hidden_dim; float clamp_scale; int pad0; int pad1; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const ushort* inp [[buffer(1)]],
    device ushort* out [[buffer(2)]],
    constant P3& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint gsz [[threads_per_grid]]
) {
    int n_elems = frame.num_tokens * p.hidden_dim;
    for (int i = int(gid); i < n_elems; i += int(gsz)) {
        out[i] = nc_f32_to_bf16(nc_clamped_relu2_f32(nc_bf16_to_f32(inp[i]), p.clamp_scale));
    }
}

// ============================================================================
// OP 4: layernorm_bf16
// bufs: [0] frame, [1] inp (bf16), [2] weight (bf16), [3] bias (bf16), [4] out (bf16)
// push: dim, eps
// ============================================================================
#elif OP == 4
struct P4 { int dim; float eps; int pad0; int pad1; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const ushort* inp [[buffer(1)]],
    device const ushort* weight [[buffer(2)]],
    device const ushort* bias [[buffer(3)]],
    device ushort* out [[buffer(4)]],
    constant P4& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 nt_v [[threads_per_threadgroup]]
) {
    uint nt = nt_v.x;
    int r = int(tg.x);
    if (r >= frame.num_tokens) return;
    threadgroup float sm_red[8];
    device const ushort* row = inp + long(r) * p.dim;
    device ushort* dst = out + long(r) * p.dim;
    float s1 = 0.0f;
    for (int c = int(tid); c < p.dim; c += int(nt)) s1 += nc_bf16_to_f32(row[c]);
    float mean = nc_tg_sum(s1, sm_red, tid, nt) / float(p.dim);
    float s2 = 0.0f;
    for (int c = int(tid); c < p.dim; c += int(nt)) {
        float d = nc_bf16_to_f32(row[c]) - mean;
        s2 += d * d;
    }
    float rstd = rsqrt(nc_tg_sum(s2, sm_red, tid, nt) / float(p.dim) + p.eps);
    for (int c = int(tid); c < p.dim; c += int(nt)) {
        float v = (nc_bf16_to_f32(row[c]) - mean) * rstd * nc_bf16_to_f32(weight[c]) + nc_bf16_to_f32(bias[c]);
        dst[c] = nc_f32_to_bf16(v);
    }
}

// ============================================================================
// OP 5: mtp_fuse_norm_cat
// bufs: [0] frame, [1] tok_ids (int32), [2] embed_w (bf16), [3] hidden_in (bf16),
//       [4] norm_e_w (bf16), [5] norm_h_w (bf16), [6] cat_out (bf16)
// push: dim, eps, vocab_size, pad0
// ============================================================================
#elif OP == 5
struct P5 { int dim; float eps; int vocab_size; int pad0; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const int* tok_ids [[buffer(1)]],
    device const ushort* embed_w [[buffer(2)]],
    device const ushort* hidden_in [[buffer(3)]],
    device const ushort* norm_e_w [[buffer(4)]],
    device const ushort* norm_h_w [[buffer(5)]],
    device ushort* cat_out [[buffer(6)]],
    constant P5& p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 nt_v [[threads_per_threadgroup]]
) {
    uint nt = nt_v.x;
    int t = int(tg.x);
    if (t >= frame.num_tokens) return;
    threadgroup float sm_red[8];
    int tid_tok = tok_ids[frame.tok_slot + t];
    if (tid_tok < 0 || tid_tok >= p.vocab_size) tid_tok = 0;
    device const ushort* emb = embed_w + long(tid_tok) * p.dim;
    device const ushort* hid = hidden_in + long(t) * p.dim;
    device ushort* dst = cat_out + long(t) * (2 * p.dim);
    float sq_e = 0.0f, sq_h = 0.0f;
    for (int c = int(tid); c < p.dim; c += int(nt)) {
        float ve = nc_bf16_to_f32(emb[c]);
        float vh = nc_bf16_to_f32(hid[c]);
        sq_e += ve * ve;
        sq_h += vh * vh;
    }
    float rstd_e = rsqrt(nc_tg_sum(sq_e, sm_red, tid, nt) / float(p.dim) + p.eps);
    float rstd_h = rsqrt(nc_tg_sum(sq_h, sm_red, tid, nt) / float(p.dim) + p.eps);
    for (int c = int(tid); c < p.dim; c += int(nt)) {
        dst[c] = nc_f32_to_bf16(nc_bf16_to_f32(emb[c]) * rstd_e * nc_bf16_to_f32(norm_e_w[c]));
        dst[p.dim + c] = nc_f32_to_bf16(nc_bf16_to_f32(hid[c]) * rstd_h * nc_bf16_to_f32(norm_h_w[c]));
    }
}

// ============================================================================
// OP 6: plain_add_rmsnorm
// flags: bit0=has_add1, bit1=has_add2
// bufs: [0] frame, [1] residual (bf16), [2] add1 (bf16), [3] add2 (bf16),
//       [4] norm_w (bf16), [5] normed_out (bf16)
// push: dim, flags, eps, pad0
// ============================================================================
#elif OP == 6
struct P6 { int dim; uint flags; float eps; int pad0; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device ushort* residual [[buffer(1)]],
    device const ushort* add1 [[buffer(2)]],
    device const ushort* add2 [[buffer(3)]],
    device const ushort* norm_w [[buffer(4)]],
    device ushort* normed_out [[buffer(5)]],
    constant P6& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 nt_v [[threads_per_threadgroup]]
) {
    uint nt = nt_v.x;
    int t = int(tg.x);
    if (t >= frame.num_tokens) return;
    threadgroup float sm_red[8];
    bool has1 = (p.flags & 1u) != 0u;
    bool has2 = (p.flags & 2u) != 0u;
    device ushort* res = residual + long(t) * p.dim;
    device const ushort* a1 = add1 + long(t) * p.dim;
    device const ushort* a2 = add2 + long(t) * p.dim;
    device ushort* dst = normed_out + long(t) * p.dim;
    float sq = 0.0f;
    for (int c = int(tid); c < p.dim; c += int(nt)) {
        float v = nc_bf16_to_f32(res[c]);
        if (has1) v = nc_round_bf16(v + nc_bf16_to_f32(a1[c]));
        if (has2) v = nc_round_bf16(v + nc_bf16_to_f32(a2[c]));
        if (has1 || has2) res[c] = nc_f32_to_bf16(v);
        sq += v * v;
    }
    float rstd = rsqrt(nc_tg_sum(sq, sm_red, tid, nt) / float(p.dim) + p.eps);
    for (int c = int(tid); c < p.dim; c += int(nt)) {
        dst[c] = nc_f32_to_bf16(nc_bf16_to_f32(res[c]) * rstd * nc_bf16_to_f32(norm_w[c]));
    }
}

// ============================================================================
// OP 7: argmax_stage1 (256 TGs x 256 threads over [vocab_size] F32 logits)
// bufs: [0] frame, [1] logits (f32), [2] part_val (f32), [3] part_idx (u32)
// push: vocab_size, row_offset, pad0, pad1
// ============================================================================
#elif OP == 7
struct P7 { int vocab_size; int row_offset; int pad0; int pad1; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const float* logits [[buffer(1)]],
    device float* part_val [[buffer(2)]],
    device uint* part_idx [[buffer(3)]],
    constant P7& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint3 gdim [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 nt_v [[threads_per_threadgroup]]
) {
    uint nt = nt_v.x;
    int row = p.row_offset;
    device const float* src = logits + long(row) * p.vocab_size;
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    uint start = tg.x * nt + tid;
    uint stride = gdim.x * nt;
    for (uint i = start; i < uint(p.vocab_size); i += stride) {
        float v = src[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8];
    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    uint nw = nt >> 5u;
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(best_v, off);
        uint oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float wv = (lane < nw) ? sm_v[lane] : -INFINITY;
        uint wi = (lane < nw) ? sm_i[lane] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(wv, off);
            uint oi = simd_shuffle_xor(wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0u) {
            part_val[tg.x] = wv;
            part_idx[tg.x] = wi;
        }
    }
}

// ============================================================================
// OP 8: argmax_stage2 (1 TG x 256 threads)
// bufs: [0] part_val (f32), [1] part_idx (u32), [2] out_tok (u32)
// push: n_parts, out_slot, pad0, pad1
// ============================================================================
#elif OP == 8
struct P8 { int n_parts; int out_slot; int pad0; int pad1; };
kernel void main0(
    device const float* part_val [[buffer(0)]],
    device const uint* part_idx [[buffer(1)]],
    device uint* out_tok [[buffer(2)]],
    constant P8& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]]
) {
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (int i = int(tid); i < p.n_parts; i += int(nt)) {
        float v = part_val[i];
        uint idx = part_idx[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    threadgroup float sm_v[8];
    threadgroup uint sm_i[8];
    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    uint nw = nt >> 5u;
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(best_v, off);
        uint oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wid == 0u) {
        float wv = (lane < nw) ? sm_v[lane] : -INFINITY;
        uint wi = (lane < nw) ? sm_i[lane] : 0xFFFFFFFFu;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(wv, off);
            uint oi = simd_shuffle_xor(wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0u) out_tok[p.out_slot] = (wi == 0xFFFFFFFFu) ? 0u : wi;
    }
}

// ============================================================================
// OP 9: mxfp8_gemv (high-bandwidth M = 1..4; BF16 x MXFP8 -> BF16 or F32)
// Each simdgroup (32 lanes) owns 2 output rows -> 8 rows per 128-thread TG.
// Each lane loads 16 bytes (uint4 = 16 E4M3 weights) per iteration -> 512 B/iter
// coalesced across the simdgroup! Weight row is loaded ONCE for all M <= 4 tokens.
// bufs: [0] frame, [1] x (bf16 [M, K]), [2] w_e4m3 (u8 [N, K]), [3] w_ue8m0 (u8 [N, K/32]),
//       [4] out_bf16 (ushort [M, N]), [5] out_f32 (float [M, N])
// push: out_dim, in_dim, out_is_f32, x_row_offset
// ============================================================================
#elif OP == 9
struct P9 { int out_dim; int in_dim; int out_is_f32; int x_row_offset; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const ushort* x [[buffer(1)]],
    device const uchar* w_e4m3 [[buffer(2)]],
    device const uchar* w_ue8m0 [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    device float* out_f32 [[buffer(5)]],
    constant P9& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint wid = tid >> 5u;  // 0..3
    uint lane = tid & 31u; // 0..31
    int m_tot = frame.num_tokens;
    int K = p.in_dim;
    int N = p.out_dim;
    int k16 = K >> 4;
    int k32 = K >> 5;
    int row0 = int(tg.x) * 8 + int(wid) * 2;

    if (m_tot <= 0 || row0 >= N) return;
    int n_rows = (row0 + 1 < N) ? 2 : 1;
    int m_run = min(m_tot, 4);

    float acc[2][4];
    for (int r = 0; r < 2; ++r)
        for (int t = 0; t < 4; ++t) acc[r][t] = 0.0f;

    device const ushort* x_base = x + long(p.x_row_offset) * K;
    device const uint4* w0 = reinterpret_cast<device const uint4*>(w_e4m3 + long(row0) * K);
    device const uchar* s0 = w_ue8m0 + long(row0) * k32;
    device const uint4* w1 = (n_rows > 1) ? reinterpret_cast<device const uint4*>(w_e4m3 + long(row0 + 1) * K) : w0;
    device const uchar* s1 = (n_rows > 1) ? (w_ue8m0 + long(row0 + 1) * k32) : s0;

    // Unified M = 1..4 path: exact same FP32 reduction order for plain M=1 and MTP verify.
    for (int g = int(lane); g < k16; g += 32) {
        int col = g * 16;
        int sg = g >> 1;
        uint4 q0 = w0[g];
        float sc0 = nc_e8m0_to_f32(s0[sg]);
        uchar4 q0_0 = as_type<uchar4>(q0.x), q0_1 = as_type<uchar4>(q0.y);
        uchar4 q0_2 = as_type<uchar4>(q0.z), q0_3 = as_type<uchar4>(q0.w);

        float fv0[16];
        fv0[0] = NC_E4M3_LUT[q0_0.x]; fv0[1] = NC_E4M3_LUT[q0_0.y]; fv0[2] = NC_E4M3_LUT[q0_0.z]; fv0[3] = NC_E4M3_LUT[q0_0.w];
        fv0[4] = NC_E4M3_LUT[q0_1.x]; fv0[5] = NC_E4M3_LUT[q0_1.y]; fv0[6] = NC_E4M3_LUT[q0_1.z]; fv0[7] = NC_E4M3_LUT[q0_1.w];
        fv0[8] = NC_E4M3_LUT[q0_2.x]; fv0[9] = NC_E4M3_LUT[q0_2.y]; fv0[10] = NC_E4M3_LUT[q0_2.z]; fv0[11] = NC_E4M3_LUT[q0_2.w];
        fv0[12] = NC_E4M3_LUT[q0_3.x]; fv0[13] = NC_E4M3_LUT[q0_3.y]; fv0[14] = NC_E4M3_LUT[q0_3.z]; fv0[15] = NC_E4M3_LUT[q0_3.w];

        float fv1[16];
        float sc1 = 0.0f;
        if (n_rows > 1) {
            uint4 q1 = w1[g];
            sc1 = nc_e8m0_to_f32(s1[sg]);
            uchar4 q1_0 = as_type<uchar4>(q1.x), q1_1 = as_type<uchar4>(q1.y);
            uchar4 q1_2 = as_type<uchar4>(q1.z), q1_3 = as_type<uchar4>(q1.w);
            fv1[0] = NC_E4M3_LUT[q1_0.x]; fv1[1] = NC_E4M3_LUT[q1_0.y]; fv1[2] = NC_E4M3_LUT[q1_0.z]; fv1[3] = NC_E4M3_LUT[q1_0.w];
            fv1[4] = NC_E4M3_LUT[q1_1.x]; fv1[5] = NC_E4M3_LUT[q1_1.y]; fv1[6] = NC_E4M3_LUT[q1_1.z]; fv1[7] = NC_E4M3_LUT[q1_1.w];
            fv1[8] = NC_E4M3_LUT[q1_2.x]; fv1[9] = NC_E4M3_LUT[q1_2.y]; fv1[10] = NC_E4M3_LUT[q1_2.z]; fv1[11] = NC_E4M3_LUT[q1_2.w];
            fv1[12] = NC_E4M3_LUT[q1_3.x]; fv1[13] = NC_E4M3_LUT[q1_3.y]; fv1[14] = NC_E4M3_LUT[q1_3.z]; fv1[15] = NC_E4M3_LUT[q1_3.w];
        }

        for (int t = 0; t < m_run; ++t) {
            device const ushort* xt = x_base + long(t) * K + col;
            uint4 x0 = *reinterpret_cast<device const uint4*>(xt);
            uint4 x1 = *reinterpret_cast<device const uint4*>(xt + 8);
            float xv[16];
            xv[0] = nc_bf16_to_f32(ushort(x0.x & 0xFFFFu)); xv[1] = nc_bf16_to_f32(ushort(x0.x >> 16u));
            xv[2] = nc_bf16_to_f32(ushort(x0.y & 0xFFFFu)); xv[3] = nc_bf16_to_f32(ushort(x0.y >> 16u));
            xv[4] = nc_bf16_to_f32(ushort(x0.z & 0xFFFFu)); xv[5] = nc_bf16_to_f32(ushort(x0.z >> 16u));
            xv[6] = nc_bf16_to_f32(ushort(x0.w & 0xFFFFu)); xv[7] = nc_bf16_to_f32(ushort(x0.w >> 16u));
            xv[8] = nc_bf16_to_f32(ushort(x1.x & 0xFFFFu)); xv[9] = nc_bf16_to_f32(ushort(x1.x >> 16u));
            xv[10] = nc_bf16_to_f32(ushort(x1.y & 0xFFFFu)); xv[11] = nc_bf16_to_f32(ushort(x1.y >> 16u));
            xv[12] = nc_bf16_to_f32(ushort(x1.z & 0xFFFFu)); xv[13] = nc_bf16_to_f32(ushort(x1.z >> 16u));
            xv[14] = nc_bf16_to_f32(ushort(x1.w & 0xFFFFu)); xv[15] = nc_bf16_to_f32(ushort(x1.w >> 16u));
            float d0 = 0.0f, d1 = 0.0f;
            for (int j = 0; j < 16; ++j) {
                d0 = fma(fv0[j], xv[j], d0);
                if (n_rows > 1) d1 = fma(fv1[j], xv[j], d1);
            }
            acc[0][t] = fma(d0, sc0, acc[0][t]);
            if (n_rows > 1) acc[1][t] = fma(d1, sc1, acc[1][t]);
        }
    }

    for (int r = 0; r < n_rows; ++r) {
        for (int t = 0; t < m_run; ++t) {
            float sum = simd_sum(acc[r][t]);
            if (lane == 0u) {
                long oi = long(t) * N + (row0 + r);
                if (p.out_is_f32 != 0) out_f32[oi] = sum;
                else out_bf16[oi] = nc_f32_to_bf16(sum);
            }
        }
    }
}

// ============================================================================
// OP 10: mxfp8_gemm (tiled prefill GEMM: BM=32 tokens x BN=32 out rows x BK=32)
// Uses Metal 4 MPP matmul2d (when NC_MPP=1, SUB_M=16, SUB_N=16) or 2x2 simdgroup_float8x8.
// Vectorized uint2 (E4M3) and uint4 (BF16) global loads.
// bufs: [0] frame, [1] x (bf16 [M, K]), [2] w_e4m3 (u8 [N, K]), [3] w_ue8m0 (u8 [N, K/32]),
//       [4] out_bf16 (ushort [M, N]), [5] out_f32 (float [M, N])
// push: out_dim, in_dim, out_is_f32, x_row_offset
// ============================================================================
#elif OP == 10
struct P10 { int out_dim; int in_dim; int out_is_f32; int x_row_offset; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const ushort* x [[buffer(1)]],
    device const uchar* w_e4m3 [[buffer(2)]],
    device const uchar* w_ue8m0 [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    device float* out_f32 [[buffer(5)]],
    constant P10& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    // 128 threads = 4 simdgroups in 2x2 layout; each SG computes 16 tokens x 16 out rows.
    constexpr uint BM = 32u, BN = 32u, BK = 32u;
    threadgroup float sw[BN * BK];
    threadgroup float sx[BM * BK];
    int m_tot = frame.num_tokens;
    int K = p.in_dim;
    int N = p.out_dim;
    int k32 = K >> 5;
    uint m_base = tg.y * BM;
    uint n_base = tg.x * BN;
    uint sg_m = (sg >> 1u) * 16u;
    uint sg_n = (sg & 1u) * 16u;

#if NC_MPP
    constexpr int M_T = 16, N_T = 16, K_T = 32;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        M_T, N_T, K_T, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using Tile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
    auto acc = op.get_destination_cooperative_tensor<Tile, Tile, float>();
    #pragma unroll
    for (uint16_t j = 0; j < acc.get_capacity(); ++j)
        if (acc.is_valid_element(j)) acc[j] = 0.0f;
#else
    simdgroup_float8x8 acc[2][2];
    for (uint a = 0; a < 2u; ++a)
        for (uint b = 0; b < 2u; ++b)
            acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

    uint r_idx = tid >> 2u;       // 0..31
    uint c_off = (tid & 3u) * 8u; // 0, 8, 16, 24
    bool aligned_k = ((K & 7) == 0);
    for (int k0 = 0; k0 < K; k0 += int(BK)) {
        int kb = k0 >> 5;
        uint wn = n_base + r_idx;
        threadgroup float* dw = sw + r_idx * BK + c_off;
        if (wn < uint(N)) {
            float sc = nc_e8m0_to_f32(w_ue8m0[long(wn) * k32 + kb]);
            device const uchar* wp = w_e4m3 + long(wn) * K + k0 + c_off;
            if (aligned_k && k0 + int(c_off) + 8 <= K) {
                uint2 v = *reinterpret_cast<device const uint2*>(wp);
                uchar4 lo = as_type<uchar4>(v.x);
                uchar4 hi = as_type<uchar4>(v.y);
                dw[0] = NC_E4M3_LUT[lo.x] * sc; dw[1] = NC_E4M3_LUT[lo.y] * sc;
                dw[2] = NC_E4M3_LUT[lo.z] * sc; dw[3] = NC_E4M3_LUT[lo.w] * sc;
                dw[4] = NC_E4M3_LUT[hi.x] * sc; dw[5] = NC_E4M3_LUT[hi.y] * sc;
                dw[6] = NC_E4M3_LUT[hi.z] * sc; dw[7] = NC_E4M3_LUT[hi.w] * sc;
            } else {
                for (uint j = 0; j < 8u; ++j)
                    dw[j] = (k0 + int(c_off + j) < K) ? (NC_E4M3_LUT[wp[j]] * sc) : 0.0f;
            }
        } else {
            for (uint j = 0; j < 8u; ++j) dw[j] = 0.0f;
        }
        uint xm = m_base + r_idx;
        threadgroup float* dx = sx + r_idx * BK + c_off;
        if (xm < uint(m_tot)) {
            device const ushort* xp = x + long(p.x_row_offset + int(xm)) * K + k0 + c_off;
            if (aligned_k && k0 + int(c_off) + 8 <= K) {
                uint4 v = *reinterpret_cast<device const uint4*>(xp);
                dx[0] = nc_bf16_to_f32(ushort(v.x & 0xFFFFu)); dx[1] = nc_bf16_to_f32(ushort(v.x >> 16u));
                dx[2] = nc_bf16_to_f32(ushort(v.y & 0xFFFFu)); dx[3] = nc_bf16_to_f32(ushort(v.y >> 16u));
                dx[4] = nc_bf16_to_f32(ushort(v.z & 0xFFFFu)); dx[5] = nc_bf16_to_f32(ushort(v.z >> 16u));
                dx[6] = nc_bf16_to_f32(ushort(v.w & 0xFFFFu)); dx[7] = nc_bf16_to_f32(ushort(v.w >> 16u));
            } else {
                for (uint j = 0; j < 8u; ++j)
                    dx[j] = (k0 + int(c_off + j) < K) ? nc_bf16_to_f32(xp[j]) : 0.0f;
            }
        } else {
            for (uint j = 0; j < 8u; ++j) dx[j] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if NC_MPP
        auto weights = Tile(sw + sg_n * BK, dextents<int32_t, 2>(K_T, M_T), array<int32_t, 2>{1, K_T});
        auto inputs = Tile(sx + sg_m * BK, dextents<int32_t, 2>(K_T, N_T), array<int32_t, 2>{1, K_T});
        op.run(weights, inputs, acc);
#else
        for (uint ks = 0; ks < BK; ks += 8u) {
            simdgroup_float8x8 mx[2], mw[2];
            for (uint a = 0; a < 2u; ++a)
                simdgroup_load(mx[a], sx + (sg_m + a * 8u) * BK + ks, BK);
            for (uint b = 0; b < 2u; ++b)
                simdgroup_load(mw[b], sw + (sg_n + b * 8u) * BK + ks, BK, ulong2(0), true);
            for (uint a = 0; a < 2u; ++a)
                for (uint b = 0; b < 2u; ++b)
                    simdgroup_multiply_accumulate(acc[a][b], mx[a], mw[b], acc[a][b]);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if NC_MPP
    #pragma unroll
    for (uint16_t j = 0; j < acc.get_capacity(); ++j) {
        if (acc.is_valid_element(j)) {
            auto coord = acc.get_multidimensional_index(j);
            uint t = m_base + sg_m + uint(coord[0]);
            uint row = n_base + sg_n + uint(coord[1]);
            if (t < uint(m_tot) && row < uint(N)) {
                long oi = long(t) * N + row;
                if (p.out_is_f32 != 0) out_f32[oi] = acc[j];
                else out_bf16[oi] = nc_f32_to_bf16(acc[j]);
            }
        }
    }
#else
    threadgroup float* stg = sw + sg * 256u;
    for (uint a = 0; a < 2u; ++a) {
        for (uint b = 0; b < 2u; ++b) {
            simdgroup_store(acc[a][b], stg + (a * 8u) * 16u + b * 8u, 16u);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 256u; i += 32u) {
        uint lm = i >> 4u;
        uint ln = i & 15u;
        uint t = m_base + sg_m + lm;
        uint row = n_base + sg_n + ln;
        if (t < uint(m_tot) && row < uint(N)) {
            long oi = long(t) * N + row;
            float v = stg[i];
            if (p.out_is_f32 != 0) out_f32[oi] = v;
            else out_bf16[oi] = nc_f32_to_bf16(v);
        }
    }
#endif
}

// ============================================================================
// OP 11: bf16_gemv (high-bandwidth M = 1..4; BF16 x BF16 -> BF16 or F32)
// Each simdgroup handles 2 output rows (8 rows per 128-thread TG).
// bufs: [0] frame, [1] x (bf16 [M, K]), [2] w (bf16 [N, K]),
//       [3] out_bf16 (ushort [M, N]), [4] out_f32 (float [M, N])
// push: out_dim, in_dim, out_is_f32, x_row_offset
// ============================================================================
#elif OP == 11
struct P11 { int out_dim; int in_dim; int out_is_f32; int x_row_offset; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const ushort* x [[buffer(1)]],
    device const ushort* w [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant P11& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint wid = tid >> 5u;
    uint lane = tid & 31u;
    int m_tot = frame.num_tokens;
    int K = p.in_dim;
    int N = p.out_dim;
    int row0 = int(tg.x) * 8 + int(wid) * 2;
    if (m_tot <= 0 || row0 >= N) return;
    int n_rows = (row0 + 1 < N) ? 2 : 1;
    int m_run = min(m_tot, 4);

    float acc[2][4];
    for (int r = 0; r < 2; ++r)
        for (int t = 0; t < 4; ++t) acc[r][t] = 0.0f;

    device const ushort* x_base = x + long(p.x_row_offset) * K;
    device const ushort* w0 = w + long(row0) * K;
    device const ushort* w1 = (n_rows > 1) ? (w + long(row0 + 1) * K) : w0;
    int k8 = ((K & 7) == 0) ? (K >> 3) : 0;

    for (int g = int(lane); g < k8; g += 32) {
        int col = g * 8;
        uint4 q0 = *reinterpret_cast<device const uint4*>(w0 + col);
        float fv0[8];
        fv0[0] = nc_bf16_to_f32(ushort(q0.x & 0xFFFFu)); fv0[1] = nc_bf16_to_f32(ushort(q0.x >> 16u));
        fv0[2] = nc_bf16_to_f32(ushort(q0.y & 0xFFFFu)); fv0[3] = nc_bf16_to_f32(ushort(q0.y >> 16u));
        fv0[4] = nc_bf16_to_f32(ushort(q0.z & 0xFFFFu)); fv0[5] = nc_bf16_to_f32(ushort(q0.z >> 16u));
        fv0[6] = nc_bf16_to_f32(ushort(q0.w & 0xFFFFu)); fv0[7] = nc_bf16_to_f32(ushort(q0.w >> 16u));

        float fv1[8];
        if (n_rows > 1) {
            uint4 q1 = *reinterpret_cast<device const uint4*>(w1 + col);
            fv1[0] = nc_bf16_to_f32(ushort(q1.x & 0xFFFFu)); fv1[1] = nc_bf16_to_f32(ushort(q1.x >> 16u));
            fv1[2] = nc_bf16_to_f32(ushort(q1.y & 0xFFFFu)); fv1[3] = nc_bf16_to_f32(ushort(q1.y >> 16u));
            fv1[4] = nc_bf16_to_f32(ushort(q1.z & 0xFFFFu)); fv1[5] = nc_bf16_to_f32(ushort(q1.z >> 16u));
            fv1[6] = nc_bf16_to_f32(ushort(q1.w & 0xFFFFu)); fv1[7] = nc_bf16_to_f32(ushort(q1.w >> 16u));
        }

        for (int t = 0; t < m_run; ++t) {
            uint4 xq = *reinterpret_cast<device const uint4*>(x_base + long(t) * K + col);
            float xv[8];
            xv[0] = nc_bf16_to_f32(ushort(xq.x & 0xFFFFu)); xv[1] = nc_bf16_to_f32(ushort(xq.x >> 16u));
            xv[2] = nc_bf16_to_f32(ushort(xq.y & 0xFFFFu)); xv[3] = nc_bf16_to_f32(ushort(xq.y >> 16u));
            xv[4] = nc_bf16_to_f32(ushort(xq.z & 0xFFFFu)); xv[5] = nc_bf16_to_f32(ushort(xq.z >> 16u));
            xv[6] = nc_bf16_to_f32(ushort(xq.w & 0xFFFFu)); xv[7] = nc_bf16_to_f32(ushort(xq.w >> 16u));
            for (int j = 0; j < 8; ++j) {
                acc[0][t] = fma(fv0[j], xv[j], acc[0][t]);
                if (n_rows > 1) acc[1][t] = fma(fv1[j], xv[j], acc[1][t]);
            }
        }
    }
    for (int col = k8 * 8 + int(lane); col < K; col += 32) {
        float wv0 = nc_bf16_to_f32(w0[col]);
        float wv1 = (n_rows > 1) ? nc_bf16_to_f32(w1[col]) : 0.0f;
        for (int t = 0; t < m_run; ++t) {
            float xv = nc_bf16_to_f32(x_base[long(t) * K + col]);
            acc[0][t] = fma(wv0, xv, acc[0][t]);
            if (n_rows > 1) acc[1][t] = fma(wv1, xv, acc[1][t]);
        }
    }
    for (int r = 0; r < n_rows; ++r) {
        for (int t = 0; t < m_run; ++t) {
            float sum = simd_sum(acc[r][t]);
            if (lane == 0u) {
                long oi = long(t) * N + (row0 + r);
                if (p.out_is_f32 != 0) out_f32[oi] = sum;
                else out_bf16[oi] = nc_f32_to_bf16(sum);
            }
        }
    }
}

// ============================================================================
// OP 12: bf16_gemm (tiled prefill GEMM: BM=32 x BN=32 x BK=32)
// Uses Metal 4 MPP matmul2d (NC_MPP=1, SUB_M=16, SUB_N=16) or 2x2 simdgroup_float8x8.
// Vectorized uint4 (BF16) global loads.
// bufs: [0] frame, [1] x (bf16 [M, K]), [2] w (bf16 [N, K]),
//       [3] out_bf16 (ushort [M, N]), [4] out_f32 (float [M, N])
// push: out_dim, in_dim, out_is_f32, x_row_offset
// ============================================================================
#elif OP == 12
struct P12 { int out_dim; int in_dim; int out_is_f32; int x_row_offset; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const ushort* x [[buffer(1)]],
    device const ushort* w [[buffer(2)]],
    device ushort* out_bf16 [[buffer(3)]],
    device float* out_f32 [[buffer(4)]],
    constant P12& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 32u, BN = 32u, BK = 32u;
    threadgroup float sw[BN * BK];
    threadgroup float sx[BM * BK];
    int m_tot = frame.num_tokens;
    int K = p.in_dim;
    int N = p.out_dim;
    uint m_base = tg.y * BM;
    uint n_base = tg.x * BN;
    uint sg_m = (sg >> 1u) * 16u;
    uint sg_n = (sg & 1u) * 16u;

#if NC_MPP
    constexpr int M_T = 16, N_T = 16, K_T = 32;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        M_T, N_T, K_T, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using Tile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
    auto acc = op.get_destination_cooperative_tensor<Tile, Tile, float>();
    #pragma unroll
    for (uint16_t j = 0; j < acc.get_capacity(); ++j)
        if (acc.is_valid_element(j)) acc[j] = 0.0f;
#else
    simdgroup_float8x8 acc[2][2];
    for (uint a = 0; a < 2u; ++a)
        for (uint b = 0; b < 2u; ++b)
            acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

    uint r_idx = tid >> 2u;
    uint c_off = (tid & 3u) * 8u;
    bool aligned_k = ((K & 7) == 0);
    for (int k0 = 0; k0 < K; k0 += int(BK)) {
        uint wn = n_base + r_idx;
        threadgroup float* dw = sw + r_idx * BK + c_off;
        if (wn < uint(N)) {
            device const ushort* wp = w + long(wn) * K + k0 + c_off;
            if (aligned_k && k0 + int(c_off) + 8 <= K) {
                uint4 v = *reinterpret_cast<device const uint4*>(wp);
                dw[0] = nc_bf16_to_f32(ushort(v.x & 0xFFFFu)); dw[1] = nc_bf16_to_f32(ushort(v.x >> 16u));
                dw[2] = nc_bf16_to_f32(ushort(v.y & 0xFFFFu)); dw[3] = nc_bf16_to_f32(ushort(v.y >> 16u));
                dw[4] = nc_bf16_to_f32(ushort(v.z & 0xFFFFu)); dw[5] = nc_bf16_to_f32(ushort(v.z >> 16u));
                dw[6] = nc_bf16_to_f32(ushort(v.w & 0xFFFFu)); dw[7] = nc_bf16_to_f32(ushort(v.w >> 16u));
            } else {
                for (uint j = 0; j < 8u; ++j)
                    dw[j] = (k0 + int(c_off + j) < K) ? nc_bf16_to_f32(wp[j]) : 0.0f;
            }
        } else {
            for (uint j = 0; j < 8u; ++j) dw[j] = 0.0f;
        }
        uint xm = m_base + r_idx;
        threadgroup float* dx = sx + r_idx * BK + c_off;
        if (xm < uint(m_tot)) {
            device const ushort* xp = x + long(p.x_row_offset + int(xm)) * K + k0 + c_off;
            if (aligned_k && k0 + int(c_off) + 8 <= K) {
                uint4 v = *reinterpret_cast<device const uint4*>(xp);
                dx[0] = nc_bf16_to_f32(ushort(v.x & 0xFFFFu)); dx[1] = nc_bf16_to_f32(ushort(v.x >> 16u));
                dx[2] = nc_bf16_to_f32(ushort(v.y & 0xFFFFu)); dx[3] = nc_bf16_to_f32(ushort(v.y >> 16u));
                dx[4] = nc_bf16_to_f32(ushort(v.z & 0xFFFFu)); dx[5] = nc_bf16_to_f32(ushort(v.z >> 16u));
                dx[6] = nc_bf16_to_f32(ushort(v.w & 0xFFFFu)); dx[7] = nc_bf16_to_f32(ushort(v.w >> 16u));
            } else {
                for (uint j = 0; j < 8u; ++j)
                    dx[j] = (k0 + int(c_off + j) < K) ? nc_bf16_to_f32(xp[j]) : 0.0f;
            }
        } else {
            for (uint j = 0; j < 8u; ++j) dx[j] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

#if NC_MPP
        auto weights = Tile(sw + sg_n * BK, dextents<int32_t, 2>(K_T, M_T), array<int32_t, 2>{1, K_T});
        auto inputs = Tile(sx + sg_m * BK, dextents<int32_t, 2>(K_T, N_T), array<int32_t, 2>{1, K_T});
        op.run(weights, inputs, acc);
#else
        for (uint ks = 0; ks < BK; ks += 8u) {
            simdgroup_float8x8 mx[2], mw[2];
            for (uint a = 0; a < 2u; ++a)
                simdgroup_load(mx[a], sx + (sg_m + a * 8u) * BK + ks, BK);
            for (uint b = 0; b < 2u; ++b)
                simdgroup_load(mw[b], sw + (sg_n + b * 8u) * BK + ks, BK, ulong2(0), true);
            for (uint a = 0; a < 2u; ++a)
                for (uint b = 0; b < 2u; ++b)
                    simdgroup_multiply_accumulate(acc[a][b], mx[a], mw[b], acc[a][b]);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if NC_MPP
    #pragma unroll
    for (uint16_t j = 0; j < acc.get_capacity(); ++j) {
        if (acc.is_valid_element(j)) {
            auto coord = acc.get_multidimensional_index(j);
            uint t = m_base + sg_m + uint(coord[0]);
            uint row = n_base + sg_n + uint(coord[1]);
            if (t < uint(m_tot) && row < uint(N)) {
                long oi = long(t) * N + row;
                if (p.out_is_f32 != 0) out_f32[oi] = acc[j];
                else out_bf16[oi] = nc_f32_to_bf16(acc[j]);
            }
        }
    }
#else
    threadgroup float* stg = sw + sg * 256u;
    for (uint a = 0; a < 2u; ++a)
        for (uint b = 0; b < 2u; ++b)
            simdgroup_store(acc[a][b], stg + (a * 8u) * 16u + b * 8u, 16u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 256u; i += 32u) {
        uint lm = i >> 4u;
        uint ln = i & 15u;
        uint t = m_base + sg_m + lm;
        uint row = n_base + sg_n + ln;
        if (t < uint(m_tot) && row < uint(N)) {
            long oi = long(t) * N + row;
            float v = stg[i];
            if (p.out_is_f32 != 0) out_f32[oi] = v;
            else out_bf16[oi] = nc_f32_to_bf16(v);
        }
    }
#endif
}

// ============================================================================
// OP 13: gdp_causal_conv1d (kw=4 depthwise + SiLU + conv_ckpts)
// bufs: [0] frame, [1] proj_all (bf16), [2] conv_w (bf16 [conv_dim, 4]),
//       [3] conv_state (bf16 [conv_dim, 3]), [4] qkv_out (bf16 [M, conv_dim]),
//       [5] conv_ckpts (bf16 [M_ckpt, conv_dim, 3])
// push: conv_dim, proj_stride, pad0, pad1
// ============================================================================
#elif OP == 13
struct P13 { int conv_dim; int proj_stride; int pad0; int pad1; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const ushort* proj_all [[buffer(1)]],
    device const ushort* conv_w [[buffer(2)]],
    device ushort* conv_state [[buffer(3)]],
    device ushort* qkv_out [[buffer(4)]],
    device ushort* conv_ckpts [[buffer(5)]],
    constant P13& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    int c = int(gid);
    if (c >= p.conv_dim) return;
    float w0 = nc_bf16_to_f32(conv_w[c * 4 + 0]);
    float w1 = nc_bf16_to_f32(conv_w[c * 4 + 1]);
    float w2 = nc_bf16_to_f32(conv_w[c * 4 + 2]);
    float w3 = nc_bf16_to_f32(conv_w[c * 4 + 3]);
    device ushort* st = conv_state + long(c) * 3;
    float h0 = nc_bf16_to_f32(st[0]);
    float h1 = nc_bf16_to_f32(st[1]);
    float h2 = nc_bf16_to_f32(st[2]);
    int n_tok = frame.num_tokens;
    bool save = (frame.save_ckpts != 0);
    for (int t = 0; t < n_tok; ++t) {
        float x = nc_bf16_to_f32(proj_all[long(t) * p.proj_stride + c]);
        float acc = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
        qkv_out[long(t) * p.conv_dim + c] = nc_f32_to_bf16(nc_silu(acc));
        h0 = h1; h1 = h2; h2 = x;
        if (save && t + 1 < n_tok) {
            device ushort* ck = conv_ckpts + (long(t) * p.conv_dim + c) * 3;
            ck[0] = nc_f32_to_bf16(h0);
            ck[1] = nc_f32_to_bf16(h1);
            ck[2] = nc_f32_to_bf16(h2);
        }
    }
    st[0] = nc_f32_to_bf16(h0);
    st[1] = nc_f32_to_bf16(h1);
    st[2] = nc_f32_to_bf16(h2);
}

// ============================================================================
// OP 14: gdp_prep_tokens (grid = [n_heads, num_tokens], block = 128)
// bufs: [0] frame, [1] qkv_conv (bf16), [2] proj_all (bf16), [3] a_log (bf16),
//       [4] dt_bias (bf16), [5] prep_qk (f32), [6] prep_gb (f32)
// push: n_heads, proj_stride, pad0, pad1
// ============================================================================
#elif OP == 14
struct P14 { int n_heads; int proj_stride; int pad0; int pad1; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const ushort* qkv_conv [[buffer(1)]],
    device const ushort* proj_all [[buffer(2)]],
    device const ushort* a_log [[buffer(3)]],
    device const ushort* dt_bias [[buffer(4)]],
    device float* prep_qk [[buffer(5)]],
    device float* prep_gb [[buffer(6)]],
    constant P14& p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tg.x);
    int t = int(tg.y);
    int H = p.n_heads;
    if (h >= H || t >= frame.num_tokens) return;
    constexpr int K = 128, V = 64, U = 3;
    int q_dim = H * K;
    int k_tot = H * U * K;
    int v_tot = H * U * V;
    int conv_dim = q_dim + k_tot + v_tot;
    int o_dim = H * V;
    threadgroup float sm_red[4];

    device const ushort* qkv_t = qkv_conv + long(t) * conv_dim;
    device const ushort* prj_t = proj_all + long(t) * p.proj_stride + conv_dim;
    device float* qk_dst = prep_qk + (long(t) * H + h) * (4 * K);

    for (int u = 0; u < U; ++u) {
        float kv = nc_bf16_to_f32(qkv_t[q_dim + (h * U + u) * K + int(tid)]);
        float k_sq = nc_tg_sum(kv * kv, sm_red, tid, 128u);
        qk_dst[u * K + int(tid)] = kv * rsqrt(k_sq + 1e-6f);
    }
    float qv = nc_bf16_to_f32(qkv_t[h * K + int(tid)]);
    float q_sq = nc_tg_sum(qv * qv, sm_red, tid, 128u);
    qk_dst[3 * K + int(tid)] = qv * rsqrt(q_sq + 1e-6f) * 0.08838834764831845f; // 1 / sqrt(128)

    if (tid == 0u) {
        float a_exp = exp(nc_bf16_to_f32(a_log[h]));
        float dt_b = nc_bf16_to_f32(dt_bias[h]);
        float dec_raw = nc_bf16_to_f32(prj_t[o_dim + h]);
        device float* gb_dst = prep_gb + (long(t) * H + h) * 4;
        gb_dst[0] = exp(-a_exp * nc_softplus(dec_raw + dt_b));
        gb_dst[1] = 2.0f * nc_sigmoid(nc_bf16_to_f32(prj_t[o_dim + H + h * U + 0]));
        gb_dst[2] = 2.0f * nc_sigmoid(nc_bf16_to_f32(prj_t[o_dim + H + h * U + 1]));
        gb_dst[3] = 2.0f * nc_sigmoid(nc_bf16_to_f32(prj_t[o_dim + H + h * U + 2]));
    }
}

// ============================================================================
// OP 15: gdp_h3_recur_s8 (grid = [n_heads, 8], block = 32 = 1 simdgroup)
// State layout matches CUDA coalesced `[H, 8, 32, 32]` F32!
// Decay `g` applied ONLY on `u == 0`!
// bufs: [0] frame, [1] qkv_conv (bf16), [2] proj_all (bf16), [3] prep_qk (f32),
//       [4] prep_gb (f32), [5] gdp_state (f32), [6] o_raw_f32 (f32), [7] state_ckpts (f32)
// push: n_heads, proj_stride, pad0, pad1
// ============================================================================
#elif OP == 15
struct P15 { int n_heads; int proj_stride; int pad0; int pad1; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const ushort* qkv_conv [[buffer(1)]],
    device const ushort* proj_all [[buffer(2)]],
    device const float* prep_qk [[buffer(3)]],
    device const float* prep_gb [[buffer(4)]],
    device float* gdp_state [[buffer(5)]],
    device float* o_raw_f32 [[buffer(6)]],
    device float* state_ckpts [[buffer(7)]],
    constant P15& p [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    int h = int(tg.x);
    int v_slice = int(tg.y);
    int H = p.n_heads;
    if (h >= H) return;
    constexpr int K = 128, V = 64, U = 3;
    int q_dim = H * K;
    int k_tot = H * U * K;
    int v_tot = H * U * V;
    int conv_dim = q_dim + k_tot + v_tot;
    int o_dim = H * V;
    int vi = v_slice * 8 + int(lane >> 2u);
    int sub4 = int(lane & 3u);

    threadgroup float sm_vec[128];
    float s[32];
    device float* st_base = gdp_state + long((h * 8 + v_slice) * 32) * 32;
    for (int j = 0; j < 32; ++j) s[j] = st_base[j * 32 + int(lane)];

    int n_tok = frame.num_tokens;
    bool save = (frame.save_ckpts != 0);
    for (int t = 0; t < n_tok; ++t) {
        device const ushort* qkv_t = qkv_conv + long(t) * conv_dim;
        device const float* qk_t = prep_qk + (long(t) * H + h) * (4 * K);
        device const float* gb_t = prep_gb + (long(t) * H + h) * 4;
        float g = gb_t[0];

        for (int u = 0; u < U; ++u) {
            reinterpret_cast<threadgroup float4*>(sm_vec)[lane] =
                reinterpret_cast<device const float4*>(qk_t + u * K)[lane];
            simdgroup_barrier(mem_flags::mem_threadgroup);
            float beta = gb_t[1 + u];
            float v_val = nc_bf16_to_f32(qkv_t[q_dim + k_tot + (h * U + u) * V + vi]);
            float dot_part = 0.0f;
            if (u == 0) {
                for (int j = 0; j < 32; ++j) {
                    float sj = s[j] * g;
                    s[j] = sj;
                    dot_part = fma(sj, sm_vec[4 * j + sub4], dot_part);
                }
            } else {
                for (int j = 0; j < 32; ++j)
                    dot_part = fma(s[j], sm_vec[4 * j + sub4], dot_part);
            }
            dot_part += simd_shuffle_xor(dot_part, 1u);
            dot_part += simd_shuffle_xor(dot_part, 2u);
            float delta = beta * (v_val - dot_part);
            for (int j = 0; j < 32; ++j) s[j] = fma(delta, sm_vec[4 * j + sub4], s[j]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        reinterpret_cast<threadgroup float4*>(sm_vec)[lane] =
            reinterpret_cast<device const float4*>(qk_t + 3 * K)[lane];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float o_part = 0.0f;
        for (int j = 0; j < 32; ++j) o_part = fma(s[j], sm_vec[4 * j + sub4], o_part);
        o_part += simd_shuffle_xor(o_part, 1u);
        o_part += simd_shuffle_xor(o_part, 2u);
        if (sub4 == 0) {
            device const ushort* prj_t = proj_all + long(t) * p.proj_stride + conv_dim;
            float gate_v = nc_bf16_to_f32(prj_t[h * V + vi]);
            o_raw_f32[long(t) * o_dim + h * V + vi] = o_part * nc_silu(gate_v);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (save && t + 1 < n_tok) {
            long slice_stride = long(H) * 8 * 32 * 32;
            device float* ck_base = state_ckpts + long(t) * slice_stride + long((h * 8 + v_slice) * 32) * 32;
            for (int j = 0; j < 32; ++j) ck_base[j * 32 + int(lane)] = s[j];
        }
    }
    for (int j = 0; j < 32; ++j) st_base[j * 32 + int(lane)] = s[j];
}

// ============================================================================
// OP 16: gdp_gated_rmsnorm (grid = [num_tokens], block = 256)
// bufs: [0] frame, [1] o_raw_f32 (f32), [2] o_norm_w (bf16), [3] out (bf16)
// push: n_heads, eps, pad0, pad1
// ============================================================================
#elif OP == 16
struct P16 { int n_heads; float eps; int pad0; int pad1; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const float* o_raw_f32 [[buffer(1)]],
    device const ushort* o_norm_w [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant P16& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int t = int(tg.x);
    if (t >= frame.num_tokens) return;
    int wid = int(tid >> 5u);
    int lane = int(tid & 31u);
    constexpr int V = 64;
    int o_dim = p.n_heads * V;
    device const float* src_t = o_raw_f32 + long(t) * o_dim;
    device ushort* dst_t = out + long(t) * o_dim;
    for (int h = wid; h < p.n_heads; h += 8) {
        float x0 = src_t[h * V + 2 * lane];
        float x1 = src_t[h * V + 2 * lane + 1];
        float sq = simd_sum(x0 * x0 + x1 * x1);
        float rstd = rsqrt(sq * (1.0f / 64.0f) + p.eps);
        float w0 = nc_bf16_to_f32(o_norm_w[h * V + 2 * lane]);
        float w1 = nc_bf16_to_f32(o_norm_w[h * V + 2 * lane + 1]);
        dst_t[h * V + 2 * lane] = nc_f32_to_bf16(x0 * rstd * w0);
        dst_t[h * V + 2 * lane + 1] = nc_f32_to_bf16(x1 * rstd * w1);
    }
}

// ============================================================================
// OP 17: dsa_kv_indexer_write (grid = [num_tokens], block = 256)
// bufs: [0] frame, [1] qkv (bf16), [2] iq_bf16 (bf16), [3] ik_weights_bf16 (bf16),
//       [4] k_norm_w (bf16), [5] k_norm_b (bf16), [6] kv_cache (u8),
//       [7] idx_cache (u8), [8] iq_fp8_out (u8), [9] iw_scaled_out (f32)
// push: n_heads, head_dim, dsa_n_heads, dsa_head_dim, fp8_kv_cache, eps, pad0, pad1
// ============================================================================
#elif OP == 17
struct P17 { int n_heads; int head_dim; int dsa_n_heads; int dsa_head_dim; int fp8_kv_cache; float eps; int pad0; int pad1; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const ushort* qkv [[buffer(1)]],
    device const ushort* iq_bf16 [[buffer(2)]],
    device const ushort* ik_weights_bf16 [[buffer(3)]],
    device const ushort* k_norm_w [[buffer(4)]],
    device const ushort* k_norm_b [[buffer(5)]],
    device uchar* kv_cache [[buffer(6)]],
    device uchar* idx_cache [[buffer(7)]],
    device uchar* iq_fp8_out [[buffer(8)]],
    device float* iw_scaled_out [[buffer(9)]],
    constant P17& p [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int m = int(tg.x);
    if (m >= frame.num_tokens) return;
    int slot = frame.base_pos + m;
    threadgroup float sm_red[8];
    threadgroup float sm_ik[128];
    int qkv_stride = (p.n_heads + 2) * p.head_dim;
    device const ushort* k_src = qkv + long(m) * qkv_stride + p.n_heads * p.head_dim;
    device const ushort* v_src = k_src + p.head_dim;

    // 1. MQA KV cache write
    if (p.fp8_kv_cache != 0) {
        // 528 B/tok for head_dim=256: [K_e4m3(256), V_e4m3(256), 4*f32 scales]
        int hd = p.head_dim;
        int row_bytes = 2 * hd + 16;
        device uchar* row = kv_cache + long(slot) * row_bytes;
        device float* scales = reinterpret_cast<device float*>(row + 2 * hd);
        int half_d = hd >> 1;
        for (int grp = 0; grp < 4; ++grp) {
            device const ushort* g_src = (grp < 2) ? (k_src + grp * half_d) : (v_src + (grp - 2) * half_d);
            float lmax = 0.0f;
            for (int i = int(tid); i < half_d; i += 256)
                lmax = fmax(lmax, fabs(nc_bf16_to_f32(g_src[i])));
            float gmax = nc_tg_max(lmax, sm_red, tid, 256u);
            float sc, inv; uchar exp_u;
            nc_upward_pow2_scale(gmax, 0.0f, 448.0f, sc, inv, exp_u);
            for (int i = int(tid); i < half_d; i += 256) {
                float v = clamp(nc_bf16_to_f32(g_src[i]) * inv, -448.0f, 448.0f);
                row[grp * half_d + i] = nc_e4m3_from_f32(v);
            }
            if (tid == 0u) scales[grp] = sc;
        }
    } else {
        device ushort* row = reinterpret_cast<device ushort*>(kv_cache) + long(slot) * (2 * p.head_dim);
        for (int i = int(tid); i < p.head_dim; i += 256) {
            row[i] = k_src[i];
            row[p.head_dim + i] = v_src[i];
        }
    }

    // 2. Indexer key LayerNorm + FP8 cache write (`D + 4` B/tok, 132 B for D=128)
    int D = p.dsa_head_dim;
    int H = p.dsa_n_heads;
    if (D <= 0 || H <= 0) return;
    device const ushort* ikw = ik_weights_bf16 + long(m) * (D + H);
    float ik_val = (int(tid) < D) ? nc_bf16_to_f32(ikw[tid]) : 0.0f;
    float ik_mean = nc_tg_sum(ik_val, sm_red, tid, 256u) / float(D);
    float ik_diff = (int(tid) < D) ? (ik_val - ik_mean) : 0.0f;
    float ik_rstd = rsqrt(nc_tg_sum(ik_diff * ik_diff, sm_red, tid, 256u) / float(D) + p.eps);
    float ik_normed = 0.0f;
    if (int(tid) < D) {
        ik_normed = nc_round_bf16(ik_diff * ik_rstd * nc_bf16_to_f32(k_norm_w[tid]) + nc_bf16_to_f32(k_norm_b[tid]));
        sm_ik[tid] = ik_normed;
    }
    float ik_amax = nc_tg_max((int(tid) < D) ? fabs(ik_normed) : 0.0f, sm_red, tid, 256u);
    if (int(tid) < D) {
        float ks, kinv; uchar kexp;
        nc_upward_pow2_scale(ik_amax, 1e-10f, 448.0f, ks, kinv, kexp);
        device uchar* idx_row = idx_cache + long(slot) * (D + 4);
        idx_row[tid] = nc_e4m3_from_f32(clamp(sm_ik[tid] * kinv, -448.0f, 448.0f));
        if (tid == 0u) *reinterpret_cast<device float*>(idx_row + D) = ks;
    }

    // 3. Indexer Q per-head FP8 quant + weights_scaled
    for (int ih = 0; ih < H; ++ih) {
        device const ushort* qh = iq_bf16 + (long(m) * H + ih) * D;
        float qv = (int(tid) < D) ? nc_bf16_to_f32(qh[tid]) : 0.0f;
        float qmax = nc_tg_max((int(tid) < D) ? fabs(qv) : 0.0f, sm_red, tid, 256u);
        float qs, qinv; uchar qexp;
        nc_upward_pow2_scale(qmax, 1e-10f, 448.0f, qs, qinv, qexp);
        if (int(tid) < D) {
            iq_fp8_out[(long(m) * H + ih) * D + int(tid)] = nc_e4m3_from_f32(clamp(qv * qinv, -448.0f, 448.0f));
        }
        if (tid == 0u) {
            float w_raw = nc_bf16_to_f32(ikw[D + ih]);
            iw_scaled_out[long(m) * H + ih] = w_raw * qs * rsqrt(float(D * H));
        }
    }
}

// ============================================================================
// OP 18: dsa_indexer_scores_u16 (grid = [ceil(max_seq_kv / 128), strip_m], block = 128)
// bufs: [0] frame, [1] iq_fp8 (u8), [2] iw_scaled (f32), [3] idx_cache (u8), [4] scores_u16 (u16)
// push: dsa_n_heads, dsa_head_dim, m_offset, m_strip
// ============================================================================
#elif OP == 18
struct P18 { int dsa_n_heads; int dsa_head_dim; int m_offset; int m_strip; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const uchar* iq_fp8 [[buffer(1)]],
    device const float* iw_scaled [[buffer(2)]],
    device const uchar* idx_cache [[buffer(3)]],
    device ushort* scores_u16 [[buffer(4)]],
    constant P18& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int m_local = int(tg.y);
    int m_lim = (p.m_strip > 0) ? min(p.m_strip, frame.num_tokens - p.m_offset) : frame.num_tokens;
    if (m_local >= m_lim) return;
    int m = p.m_offset + m_local;
    int max_seq_kv = frame.max_seq_kv;
    int max_causal = frame.base_pos + m;
    // OP 19 bypasses scores completely when all causal positions fit in topk.
    if (max_causal + 1 <= frame.topk) return;
    int s = int(tg.x) * 128 + int(tid);
    // Entire inactive threadgroup past causal boundary: skip Q/W load!
    if (int(tg.x) * 128 > max_causal) {
        if (s < max_seq_kv) scores_u16[long(m_local) * max_seq_kv + s] = 0x007Fu;
        return;
    }
    int H = p.dsa_n_heads;
    int D = p.dsa_head_dim;
    threadgroup float sm_q[4 * 128];
    threadgroup float sm_w[4];
    device const uchar* q_base = iq_fp8 + long(m) * (H * D);
    for (int i = int(tid); i < H * D; i += 128) sm_q[i] = NC_E4M3_LUT[q_base[i]];
    if (int(tid) < H) sm_w[tid] = iw_scaled[long(m) * H + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (s >= max_seq_kv) return;
    if (s > max_causal) {
        scores_u16[long(m_local) * max_seq_kv + s] = 0x007Fu;
        return;
    }
    device const uchar* k_row = idx_cache + long(s) * (D + 4);
    float ks = *reinterpret_cast<device const float*>(k_row + D);
    float total = 0.0f;
    if (H == 4 && D == 128) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (int g = 0; g < 32; ++g) {
            uint kw = *reinterpret_cast<device const uint*>(k_row + g * 4);
            float k0 = NC_E4M3_LUT[kw & 0xFFu];
            float k1 = NC_E4M3_LUT[(kw >> 8u) & 0xFFu];
            float k2 = NC_E4M3_LUT[(kw >> 16u) & 0xFFu];
            float k3 = NC_E4M3_LUT[(kw >> 24u) & 0xFFu];
            int o = g * 4;
            d0 += sm_q[o] * k0 + sm_q[o + 1] * k1 + sm_q[o + 2] * k2 + sm_q[o + 3] * k3;
            d1 += sm_q[128 + o] * k0 + sm_q[128 + o + 1] * k1 + sm_q[128 + o + 2] * k2 + sm_q[128 + o + 3] * k3;
            d2 += sm_q[256 + o] * k0 + sm_q[256 + o + 1] * k1 + sm_q[256 + o + 2] * k2 + sm_q[256 + o + 3] * k3;
            d3 += sm_q[384 + o] * k0 + sm_q[384 + o + 1] * k1 + sm_q[384 + o + 2] * k2 + sm_q[384 + o + 3] * k3;
        }
        total = sm_w[0] * fmax(d0, 0.0f) + sm_w[1] * fmax(d1, 0.0f)
              + sm_w[2] * fmax(d2, 0.0f) + sm_w[3] * fmax(d3, 0.0f);
    } else {
        for (int h = 0; h < H; ++h) {
            float dot = 0.0f;
            for (int c = 0; c < D; ++c) dot = fma(sm_q[h * D + c], NC_E4M3_LUT[k_row[c]], dot);
            total += sm_w[h] * fmax(dot, 0.0f);
        }
    }
    scores_u16[long(m_local) * max_seq_kv + s] = nc_float_to_ord_u16(ks * total);
}

// ============================================================================
// OP 19: dsa_topk_select_u16 (grid = [strip_m], block = 256)
// Exact 2-pass MSB->LSB 256-bin radix selector over ord16 with deterministic
// ascending-index tie-break (matches CPU/CUDA verbatim!).
// bufs: [0] frame, [1] scores_u16 (u16), [2] topk_out (int32)
// push: m_offset, m_strip, pad0, pad1
// ============================================================================
#elif OP == 19
struct P19 { int m_offset; int m_strip; int pad0; int pad1; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const ushort* scores_u16 [[buffer(1)]],
    device int* topk_out [[buffer(2)]],
    constant P19& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int m_local = int(tg.x);
    int m_lim = (p.m_strip > 0) ? min(p.m_strip, frame.num_tokens - p.m_offset) : frame.num_tokens;
    if (m_local >= m_lim) return;
    int m = p.m_offset + m_local;
    int topk = frame.topk;
    int valid_len = frame.base_pos + m + 1;
    device int* dst = topk_out + long(m) * topk;

    if (valid_len <= topk) {
        for (int i = int(tid); i < topk; i += 256) dst[i] = (i < valid_len) ? i : -1;
        return;
    }

    device const ushort* sc = scores_u16 + long(m_local) * frame.max_seq_kv;
    threadgroup atomic_uint sm_hist[256];
    threadgroup ushort sm_prefix;
    threadgroup int sm_rem_k;
    threadgroup atomic_uint sm_write_cnt;
    threadgroup uint sm_warp_cnt[8];

    if (tid == 0u) { sm_prefix = 0u; sm_rem_k = topk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int pass = 0; pass < 2; ++pass) {
        atomic_store_explicit(&sm_hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int shift = 8 - pass * 8;
        ushort mask = (pass == 0) ? 0u : 0xFF00u;
        ushort want = sm_prefix;
        for (int i = int(tid); i < valid_len; i += 256) {
            ushort ord = sc[i];
            if ((ord & mask) == want) {
                atomic_fetch_add_explicit(&sm_hist[(ord >> shift) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int rem = sm_rem_k;
            ushort chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                int c = int(atomic_load_explicit(&sm_hist[b], memory_order_relaxed));
                if (c >= rem) { chosen = ushort(b); break; }
                rem -= c;
            }
            sm_prefix |= ushort(chosen << shift);
            sm_rem_k = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Deterministic ascending-index emit: first ord > thresh, then ord == thresh.
    uint wid = tid >> 5u;
    uint lane = tid & 31u;
    ushort thresh = sm_prefix;
    threadgroup int sm_run;
    if (tid == 0u) sm_run = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int pass_eq = 0; pass_eq < 2 && sm_run < topk; ++pass_eq) {
        for (int base_i = 0; base_i < valid_len && sm_run < topk; base_i += 256) {
            int i = base_i + int(tid);
            bool match = (i < valid_len) && (pass_eq == 0 ? (sc[i] > thresh) : (sc[i] == thresh));
            simd_vote v = simd_ballot(match);
            uint mask_w = uint(static_cast<simd_vote::vote_t>(v));
            if (lane == 0u) sm_warp_cnt[wid] = uint(popcount(mask_w));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                int run = sm_run;
                for (uint w = 0; w < 8u; ++w) {
                    int c = int(sm_warp_cnt[w]);
                    sm_warp_cnt[w] = uint(run);
                    run += c;
                }
                sm_run = run;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (match) {
                uint below = (lane == 0u) ? 0u : ((1u << lane) - 1u);
                int pos = int(sm_warp_cnt[wid]) + int(popcount(mask_w & below));
                if (pos < topk) dst[pos] = i;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    (void)sm_write_cnt;
}

// ============================================================================
// OP 20: dsa_sparse_mqa (16-head fused online-softmax MQA, zero RoPE!)
// grid = [1, num_tokens, num_splits], block = 128 (4 simdgroups x 32 lanes).
// Loads each selected KV row ONCE across all Q heads!
// Supports arbitrary head_dim (64/128/256) and n_heads <= 16.
// bufs: [0] frame, [1] qkv (bf16), [2] kv_cache (u8), [3] topk_indices (int32),
//       [4] attn_out (bf16), [5] split_acc (f32), [6] split_lse (f32)
// push: n_heads, head_dim, fp8_kv_cache, pad0
// ============================================================================
#elif OP == 20
struct P20 { int n_heads; int head_dim; int fp8_kv_cache; int pad0; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const ushort* qkv [[buffer(1)]],
    device const uchar* kv_cache [[buffer(2)]],
    device const int* topk_indices [[buffer(3)]],
    device ushort* attn_out [[buffer(4)]],
    device float* split_acc [[buffer(5)]],
    device float* split_lse [[buffer(6)]],
    constant P20& p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int m = int(tg.y);
    int sp = int(tg.z);
    int n_splits = max(frame.num_splits, 1);
    if (m >= frame.num_tokens || sp >= n_splits) return;

    int H = p.n_heads;
    int HD = p.head_dim;
    int qkv_stride = (H + 2) * HD;
    int topk = frame.topk;
    int valid_len = frame.base_pos + m + 1;
    int n_sel = min(valid_len, topk);
    int j_start = (n_sel * sp) / n_splits;
    int j_end = (n_sel * (sp + 1)) / n_splits;
    float sm_scale = rsqrt(float(HD));

    // Each thread holds one head `h`? Better: 1 simdgroup processes 4 heads? No, 128 threads = 4 warps;
    // store shared K[256] and V[256], and assign each lane `h = tid >> 3` (16 heads) and `8` dims? Wait:
    // For HD=256 and 16 heads: 16*256 = 4096 floats -> 32 floats/thread across 128 threads!
    // Even simpler & zero-spill: 4 simdgroups share KV load in threadgroup memory; each SG handles
    // 4 Q heads (for H=16) sequentially or with `d_lane = lane * 8` (256 dims -> 32 lanes!).
    // With 16 heads and 4 SGs: each SG handles `ceil(H/4)` heads (4 heads each), each lane owns
    // `e = HD / 32` dims (8 dims for HD=256) in registers!
    uint wid = tid >> 5u;
    uint lane = tid & 31u;
    int e_per_lane = HD >> 5; // 8 for HD=256, 4 for HD=128, 2 for HD=64
    int d0 = int(lane) * e_per_lane;
    int half_d = HD >> 1;

    int h_per_sg = (H + 3) >> 2;
    float q[4][8];
    float acc[4][8];
    float m_max[4];
    float l_sum[4];
    for (int hi = 0; hi < 4; ++hi) {
        m_max[hi] = -INFINITY;
        l_sum[hi] = 0.0f;
        int h = int(wid) * h_per_sg + hi;
        for (int i = 0; i < 8; ++i) {
            acc[hi][i] = 0.0f;
            q[hi][i] = (h < H && i < e_per_lane)
                ? (nc_bf16_to_f32(qkv[long(m) * qkv_stride + h * HD + d0 + i]) * sm_scale)
                : 0.0f;
        }
    }

    threadgroup float sm_k[256];
    threadgroup float sm_v[256];
    device const int* idx_row = topk_indices + long(m) * topk;
    int fp8_row_bytes = 2 * HD + 16;

    for (int j = j_start; j < j_end; ++j) {
        int kv_idx = idx_row[j];
        if (kv_idx < 0 || kv_idx >= valid_len) continue;
        // Cooperatively load & dequantize 1 KV row into threadgroup memory ONCE for all H heads!
        if (p.fp8_kv_cache != 0) {
            device const uchar* row = kv_cache + long(kv_idx) * fp8_row_bytes;
            device const float* sc = reinterpret_cast<device const float*>(row + 2 * HD);
            for (int d = int(tid); d < HD; d += 128) {
                int gh = (d >= half_d) ? 1 : 0;
                sm_k[d] = NC_E4M3_LUT[row[d]] * sc[gh];
                sm_v[d] = NC_E4M3_LUT[row[HD + d]] * sc[2 + gh];
            }
        } else {
            device const ushort* row = reinterpret_cast<device const ushort*>(kv_cache) + long(kv_idx) * (2 * HD);
            for (int d = int(tid); d < HD; d += 128) {
                sm_k[d] = nc_bf16_to_f32(row[d]);
                sm_v[d] = nc_bf16_to_f32(row[HD + d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv_k[8], kv_v[8];
        for (int i = 0; i < e_per_lane; ++i) {
            kv_k[i] = sm_k[d0 + i];
            kv_v[i] = sm_v[d0 + i];
        }
        for (int hi = 0; hi < h_per_sg; ++hi) {
            int h = int(wid) * h_per_sg + hi;
            if (h >= H) break;
            float dot = 0.0f;
            for (int i = 0; i < e_per_lane; ++i) dot = fma(q[hi][i], kv_k[i], dot);
            dot = simd_sum(dot);
            float new_max = fmax(m_max[hi], dot);
            float alpha = (m_max[hi] == -INFINITY) ? 0.0f : exp(m_max[hi] - new_max);
            float pv = exp(dot - new_max);
            l_sum[hi] = l_sum[hi] * alpha + pv;
            for (int i = 0; i < e_per_lane; ++i) acc[hi][i] = fma(pv, kv_v[i], acc[hi][i] * alpha);
            m_max[hi] = new_max;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int hi = 0; hi < h_per_sg; ++hi) {
        int h = int(wid) * h_per_sg + hi;
        if (h >= H) break;
        if (n_splits == 1) {
            float inv_l = (l_sum[hi] > 0.0f) ? (1.0f / l_sum[hi]) : 0.0f;
            device ushort* dst = attn_out + (long(m) * H + h) * HD;
            for (int i = 0; i < e_per_lane; ++i) dst[d0 + i] = nc_f32_to_bf16(acc[hi][i] * inv_l);
        } else {
            long sp_idx = (long(m) * H + h) * n_splits + sp;
            device float* acc_dst = split_acc + sp_idx * HD;
            for (int i = 0; i < e_per_lane; ++i) acc_dst[d0 + i] = acc[hi][i];
            if (lane == 0u) {
                split_lse[sp_idx * 2 + 0] = m_max[hi];
                split_lse[sp_idx * 2 + 1] = l_sum[hi];
            }
        }
    }
}

// ============================================================================
// OP 21: dsa_sparse_mqa_merge (grid = [n_heads, num_tokens], block = 128)
// bufs: [0] frame, [1] split_acc (f32), [2] split_lse (f32), [3] attn_out (bf16)
// push: n_heads, head_dim, pad0, pad1
// ============================================================================
#elif OP == 21
struct P21 { int n_heads; int head_dim; int pad0; int pad1; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const float* split_acc [[buffer(1)]],
    device const float* split_lse [[buffer(2)]],
    device ushort* attn_out [[buffer(3)]],
    constant P21& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int h = int(tg.x);
    int m = int(tg.y);
    int n_splits = frame.num_splits;
    if (h >= p.n_heads || m >= frame.num_tokens || n_splits <= 1) return;
    int HD = p.head_dim;
    long base_idx = (long(m) * p.n_heads + h) * n_splits;
    device const float* lse = split_lse + base_idx * 2;
    device const float* acc = split_acc + base_idx * HD;
    float g_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) g_max = fmax(g_max, lse[s * 2 + 0]);
    float tot_l = 0.0f;
    if (g_max > -INFINITY) {
        for (int s = 0; s < n_splits; ++s) {
            float ls = lse[s * 2 + 1];
            if (ls > 0.0f) tot_l += ls * exp(lse[s * 2 + 0] - g_max);
        }
    }
    float inv_l = (tot_l > 0.0f) ? (1.0f / tot_l) : 0.0f;
    device ushort* dst = attn_out + (long(m) * p.n_heads + h) * HD;
    for (int d = int(tid); d < HD; d += 128) {
        float tot = 0.0f;
        if (g_max > -INFINITY) {
            for (int s = 0; s < n_splits; ++s) {
                float ls = lse[s * 2 + 1];
                if (ls > 0.0f) tot = fma(acc[s * HD + d], exp(lse[s * 2 + 0] - g_max), tot);
            }
        }
        dst[d] = nc_f32_to_bf16(tot * inv_l);
    }
}

// ============================================================================
// OP 22: moe_router_topk (grid = [num_tokens], block = 256)
// bufs: [0] frame, [1] gate_and_down (bf16), [2] router_biases (f32),
//       [3] z_out (f32), [4] top_ids (int32), [5] top_weights (f32)
// push: num_experts, latent_dim, top_k, routed_scale
// ============================================================================
#elif OP == 22
struct P22 { int num_experts; int latent_dim; int top_k; float routed_scale; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const ushort* gate_and_down [[buffer(1)]],
    device const float* router_biases [[buffer(2)]],
    device float* z_out [[buffer(3)]],
    device int* top_ids [[buffer(4)]],
    device float* top_weights [[buffer(5)]],
    constant P22& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int t = int(tg.x);
    if (t >= frame.num_tokens) return;
    device const ushort* gd = gate_and_down + long(t) * (p.num_experts + p.latent_dim);
    device const ushort* z_src = gd + p.num_experts;
    device float* z_dst = z_out + long(t) * p.latent_dim;
    for (int i = int(tid); i < p.latent_dim; i += 256) z_dst[i] = nc_bf16_to_f32(z_src[i]);

    threadgroup float sm_score[512];
    threadgroup float sm_key[512];
    threadgroup float sm_best_val[8];
    threadgroup int sm_best_idx[8];
    threadgroup float sm_sel_scores[16];

    for (int e = int(tid); e < p.num_experts; e += 256) {
        float raw = nc_bf16_to_f32(gd[e]);
        float s = isfinite(raw) ? nc_sigmoid(raw) : 0.0f;
        float raw_key = s + router_biases[e];
        sm_score[e] = s;
        sm_key[e] = isfinite(raw_key) ? raw_key : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device int* ids_out = top_ids + long(t) * p.top_k;
    device float* wts_out = top_weights + long(t) * p.top_k;
    uint lane = tid & 31u;
    uint wid = tid >> 5u;

    for (int k = 0; k < p.top_k; ++k) {
        float best_v = -INFINITY;
        int best_e = 0x7FFFFFFF;
        for (int e = int(tid); e < p.num_experts; e += 256) {
            float v = sm_key[e];
            if (v > best_v || (v == best_v && e < best_e)) { best_v = v; best_e = e; }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_xor(best_v, off);
            int oe = simd_shuffle_xor(best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) { best_v = ov; best_e = oe; }
        }
        if (lane == 0u) { sm_best_val[wid] = best_v; sm_best_idx[wid] = best_e; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0u) {
            float wv = (lane < 8u) ? sm_best_val[lane] : -INFINITY;
            int we = (lane < 8u) ? sm_best_idx[lane] : 0x7FFFFFFF;
            for (uint off = 4u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_xor(wv, off);
                int oe = simd_shuffle_xor(we, off);
                if (ov > wv || (ov == wv && oe < we)) { wv = ov; we = oe; }
            }
            if (lane == 0u) {
                if (we < 0 || we >= p.num_experts) {
                    we = 0;
                    for (int e = 0; e < p.num_experts; ++e) {
                        if (sm_key[e] != -INFINITY) { we = e; break; }
                    }
                }
                ids_out[k] = we;
                sm_sel_scores[k] = sm_score[we];
                sm_key[we] = -INFINITY;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float denom = 0.0f;
        for (int k = 0; k < p.top_k; ++k) denom += sm_sel_scores[k];
        denom = fmax(denom, 1e-20f);
        for (int k = 0; k < p.top_k; ++k) wts_out[k] = p.routed_scale * sm_sel_scores[k] / denom;
    }
}

// ============================================================================
// OP 23: moe_mxfp4_decode (grid = [ceil(out_dim/32), num_tokens * top_k], block = 128)
// 16 sub-warps x 2 consecutive output rows (32 rows/TG) x 8 lanes/row.
// Shares x loads across both output rows and breaks FMA chains via nc_mxfp4_dot8.
// bufs: [0] frame, [1] inp_f32, [2] weights_u8, [3] scales_u8, [4] top_ids (int32), [5] out_f32
// push: top_k, out_dim, in_dim, is_w1, clamp_scale, pad0, pad1, pad2
// ============================================================================
#elif OP == 23
struct P23 { int top_k; int out_dim; int in_dim; int is_w1; float clamp_scale; int pad0; int pad1; int pad2; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const float* inp_f32 [[buffer(1)]],
    device const uchar* weights_u8 [[buffer(2)]],
    device const uchar* scales_u8 [[buffer(3)]],
    device const int* top_ids [[buffer(4)]],
    device float* out_f32 [[buffer(5)]],
    constant P23& p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int pair_idx = int(tg.y);
    int total_pairs = frame.num_tokens * p.top_k;
    if (pair_idx >= total_pairs) return;
    int eid = top_ids[pair_idx];
    int tok = pair_idx / p.top_k;
    device const float* x_src = (p.is_w1 != 0)
        ? (inp_f32 + long(tok) * p.in_dim)
        : (inp_f32 + long(pair_idx) * p.in_dim);

    int row_in_cta = int(tid >> 3u);
    int sub_t = int(tid & 7u);
    int row0 = int(tg.x) * 32 + row_in_cta * 2;
    if (row0 >= p.out_dim) return;
    bool has1 = (row0 + 1 < p.out_dim);

    int k32 = p.in_dim >> 5;
    long r0_glob = long(eid) * p.out_dim + row0;
    long r1_glob = has1 ? (r0_glob + 1) : r0_glob;
    device const uint4* w0_16 = reinterpret_cast<device const uint4*>(weights_u8 + r0_glob * (p.in_dim >> 1));
    device const uint4* w1_16 = reinterpret_cast<device const uint4*>(weights_u8 + r1_glob * (p.in_dim >> 1));
    device const uchar* s0_row = scales_u8 + r0_glob * k32;
    device const uchar* s1_row = scales_u8 + r1_glob * k32;
    device const float4* x4 = reinterpret_cast<device const float4*>(x_src);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int g = sub_t; g < k32; g += 8) {
        float ws0 = nc_e8m0_to_f32(s0_row[g]);
        uint4 v0 = w0_16[g];
        float ws1 = has1 ? nc_e8m0_to_f32(s1_row[g]) : 0.0f;
        uint4 v1 = has1 ? w1_16[g] : uint4(0u);
        int x4o = g * 8;
        float sub0 = 0.0f, sub1 = 0.0f;
        float4 xa = x4[x4o + 0], xb = x4[x4o + 1];
        sub0 += nc_mxfp4_dot8(v0.x, xa, xb);
        if (has1) sub1 += nc_mxfp4_dot8(v1.x, xa, xb);
        xa = x4[x4o + 2]; xb = x4[x4o + 3];
        sub0 += nc_mxfp4_dot8(v0.y, xa, xb);
        if (has1) sub1 += nc_mxfp4_dot8(v1.y, xa, xb);
        xa = x4[x4o + 4]; xb = x4[x4o + 5];
        sub0 += nc_mxfp4_dot8(v0.z, xa, xb);
        if (has1) sub1 += nc_mxfp4_dot8(v1.z, xa, xb);
        xa = x4[x4o + 6]; xb = x4[x4o + 7];
        sub0 += nc_mxfp4_dot8(v0.w, xa, xb);
        if (has1) sub1 += nc_mxfp4_dot8(v1.w, xa, xb);
        acc0 = fma(sub0, ws0, acc0);
        if (has1) acc1 = fma(sub1, ws1, acc1);
    }
    acc0 += simd_shuffle_xor(acc0, 4u);
    acc0 += simd_shuffle_xor(acc0, 2u);
    acc0 += simd_shuffle_xor(acc0, 1u);
    if (has1) {
        acc1 += simd_shuffle_xor(acc1, 4u);
        acc1 += simd_shuffle_xor(acc1, 2u);
        acc1 += simd_shuffle_xor(acc1, 1u);
    }
    if (sub_t == 0) {
        if (p.is_w1 != 0) {
            acc0 = nc_clamped_relu2_f32(acc0, p.clamp_scale);
            if (has1) acc1 = nc_clamped_relu2_f32(acc1, p.clamp_scale);
        }
        long ob = long(pair_idx) * p.out_dim + row0;
        out_f32[ob] = acc0;
        if (has1) out_f32[ob + 1] = acc1;
    }
}

// ============================================================================
// OP 24: moe_mxfp4_pack_unique (grid = [1], block = 32)
// Deduplicates active experts across M <= 4 MTP verify tokens (up to 4 pairs/group).
// bufs: [0] frame, [1] top_ids (int32), [2] unique_eids, [3] unique_cnts,
//       [4] unique_pairs, [5] num_unique
// push: top_k, pad0, pad1, pad2
// ============================================================================
#elif OP == 24
struct P24 { int top_k; int pad0; int pad1; int pad2; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const int* top_ids [[buffer(1)]],
    device int* unique_eids [[buffer(2)]],
    device int* unique_cnts [[buffer(3)]],
    device int* unique_pairs [[buffer(4)]],
    device int* num_unique [[buffer(5)]],
    constant P24& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0u) return;
    int total = min(frame.num_tokens * p.top_k, 64);
    int n_u = 0;
    int ue[64], uc[64];
    for (int i = 0; i < total; ++i) {
        int eid = top_ids[i];
        int found = -1;
        for (int u = 0; u < n_u; ++u) {
            if (ue[u] == eid && uc[u] < 4) { found = u; break; }
        }
        if (found >= 0) {
            int c = uc[found];
            unique_pairs[found * 4 + c] = i;
            uc[found] = c + 1;
        } else {
            ue[n_u] = eid;
            uc[n_u] = 1;
            unique_pairs[n_u * 4] = i;
            n_u += 1;
        }
    }
    for (int u = 0; u < n_u; ++u) {
        unique_eids[u] = ue[u];
        unique_cnts[u] = uc[u];
    }
    num_unique[0] = n_u;
}

// ============================================================================
// OP 25: moe_mxfp4_verify_dedup (grid = [ceil(out_dim/32), total_pairs_cap], block = 128)
// Streams each unique active expert's MXFP4 weights ONCE for up to 4 pairs,
// processing 2 consecutive output rows per 8-lane sub-warp (32 rows/TG)!
// bufs: [0] frame, [1] inp_f32, [2] weights_u8, [3] scales_u8,
//       [4] unique_eids, [5] unique_cnts, [6] unique_pairs, [7] num_unique, [8] out_f32
// push: top_k, out_dim, in_dim, is_w1, clamp_scale, pad0, pad1, pad2
// ============================================================================
#elif OP == 25
struct P25 { int top_k; int out_dim; int in_dim; int is_w1; float clamp_scale; int pad0; int pad1; int pad2; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const float* inp_f32 [[buffer(1)]],
    device const uchar* weights_u8 [[buffer(2)]],
    device const uchar* scales_u8 [[buffer(3)]],
    device const int* unique_eids [[buffer(4)]],
    device const int* unique_cnts [[buffer(5)]],
    device const int* unique_pairs [[buffer(6)]],
    device const int* num_unique [[buffer(7)]],
    device float* out_f32 [[buffer(8)]],
    constant P25& p [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int u = int(tg.y);
    if (u >= num_unique[0]) return;
    int eid = unique_eids[u];
    int cnt = unique_cnts[u];
    int p0 = unique_pairs[u * 4 + 0];
    int p1 = (cnt > 1) ? unique_pairs[u * 4 + 1] : p0;
    int p2 = (cnt > 2) ? unique_pairs[u * 4 + 2] : p0;
    int p3 = (cnt > 3) ? unique_pairs[u * 4 + 3] : p0;

    int row_in_cta = int(tid >> 3u);
    int sub_t = int(tid & 7u);
    int row0 = int(tg.x) * 32 + row_in_cta * 2;
    if (row0 >= p.out_dim) return;
    bool has1 = (row0 + 1 < p.out_dim);

    device const float4* x0 = reinterpret_cast<device const float4*>(inp_f32 + long((p.is_w1 != 0) ? (p0 / p.top_k) : p0) * p.in_dim);
    device const float4* x1 = reinterpret_cast<device const float4*>(inp_f32 + long((p.is_w1 != 0) ? (p1 / p.top_k) : p1) * p.in_dim);
    device const float4* x2 = reinterpret_cast<device const float4*>(inp_f32 + long((p.is_w1 != 0) ? (p2 / p.top_k) : p2) * p.in_dim);
    device const float4* x3 = reinterpret_cast<device const float4*>(inp_f32 + long((p.is_w1 != 0) ? (p3 / p.top_k) : p3) * p.in_dim);

    int k32 = p.in_dim >> 5;
    if (cnt == 1) {
        long r0_glob = long(eid) * p.out_dim + row0;
        long r1_glob = has1 ? (r0_glob + 1) : r0_glob;
        device const uint4* w0_16 = reinterpret_cast<device const uint4*>(weights_u8 + r0_glob * (p.in_dim >> 1));
        device const uint4* w1_16 = reinterpret_cast<device const uint4*>(weights_u8 + r1_glob * (p.in_dim >> 1));
        device const uchar* s0_row = scales_u8 + r0_glob * k32;
        device const uchar* s1_row = scales_u8 + r1_glob * k32;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int g = sub_t; g < k32; g += 8) {
            float ws0 = nc_e8m0_to_f32(s0_row[g]);
            uint4 v0 = w0_16[g];
            float ws1 = has1 ? nc_e8m0_to_f32(s1_row[g]) : 0.0f;
            uint4 v1 = has1 ? w1_16[g] : uint4(0u);
            int x4o = g * 8;
            float sub0 = 0.0f, sub1 = 0.0f;
            float4 xa = x0[x4o + 0], xb = x0[x4o + 1];
            sub0 += nc_mxfp4_dot8(v0.x, xa, xb);
            if (has1) sub1 += nc_mxfp4_dot8(v1.x, xa, xb);
            xa = x0[x4o + 2]; xb = x0[x4o + 3];
            sub0 += nc_mxfp4_dot8(v0.y, xa, xb);
            if (has1) sub1 += nc_mxfp4_dot8(v1.y, xa, xb);
            xa = x0[x4o + 4]; xb = x0[x4o + 5];
            sub0 += nc_mxfp4_dot8(v0.z, xa, xb);
            if (has1) sub1 += nc_mxfp4_dot8(v1.z, xa, xb);
            xa = x0[x4o + 6]; xb = x0[x4o + 7];
            sub0 += nc_mxfp4_dot8(v0.w, xa, xb);
            if (has1) sub1 += nc_mxfp4_dot8(v1.w, xa, xb);
            acc0 = fma(sub0, ws0, acc0);
            if (has1) acc1 = fma(sub1, ws1, acc1);
        }
        for (uint off = 4u; off > 0u; off >>= 1u) {
            acc0 += simd_shuffle_xor(acc0, off);
            if (has1) acc1 += simd_shuffle_xor(acc1, off);
        }
        if (sub_t == 0) {
            if (p.is_w1 != 0) {
                acc0 = nc_clamped_relu2_f32(acc0, p.clamp_scale);
                if (has1) acc1 = nc_clamped_relu2_f32(acc1, p.clamp_scale);
            }
            long ob = long(p0) * p.out_dim + row0;
            out_f32[ob] = acc0;
            if (has1) out_f32[ob + 1] = acc1;
        }
        return;
    }

    // cnt in 2..4: loop over up to 2 output rows with scalar accumulators (zero local arrays!)
    for (int ri = 0; ri < 2; ++ri) {
        if (ri == 1 && !has1) break;
        int row = row0 + ri;
        long row_glob = long(eid) * p.out_dim + row;
        device const uint4* w_row16 = reinterpret_cast<device const uint4*>(weights_u8 + row_glob * (p.in_dim >> 1));
        device const uchar* s_row = scales_u8 + row_glob * k32;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int g = sub_t; g < k32; g += 8) {
            float ws = nc_e8m0_to_f32(s_row[g]);
            uint4 v16 = w_row16[g];
            int x4o = g * 8;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint wd = (q == 0) ? v16.x : ((q == 1) ? v16.y : ((q == 2) ? v16.z : v16.w));
                float4 wl = float4(nc_e2m1_fast(wd), nc_e2m1_fast(wd >> 4u), nc_e2m1_fast(wd >> 8u), nc_e2m1_fast(wd >> 12u));
                float4 wh = float4(nc_e2m1_fast(wd >> 16u), nc_e2m1_fast(wd >> 20u), nc_e2m1_fast(wd >> 24u), nc_e2m1_fast(wd >> 28u));
                s0 += nc_mxfp4_dot8_w(wl, wh, x0[x4o + q * 2], x0[x4o + q * 2 + 1]);
                s1 += nc_mxfp4_dot8_w(wl, wh, x1[x4o + q * 2], x1[x4o + q * 2 + 1]);
                if (cnt > 2) s2 += nc_mxfp4_dot8_w(wl, wh, x2[x4o + q * 2], x2[x4o + q * 2 + 1]);
                if (cnt > 3) s3 += nc_mxfp4_dot8_w(wl, wh, x3[x4o + q * 2], x3[x4o + q * 2 + 1]);
            }
            acc0 = fma(s0, ws, acc0);
            acc1 = fma(s1, ws, acc1);
            if (cnt > 2) acc2 = fma(s2, ws, acc2);
            if (cnt > 3) acc3 = fma(s3, ws, acc3);
        }
        for (uint off = 4u; off > 0u; off >>= 1u) {
            acc0 += simd_shuffle_xor(acc0, off);
            acc1 += simd_shuffle_xor(acc1, off);
            if (cnt > 2) acc2 += simd_shuffle_xor(acc2, off);
            if (cnt > 3) acc3 += simd_shuffle_xor(acc3, off);
        }
        if (sub_t == 0) {
            if (p.is_w1 != 0) {
                acc0 = nc_clamped_relu2_f32(acc0, p.clamp_scale);
                acc1 = nc_clamped_relu2_f32(acc1, p.clamp_scale);
                if (cnt > 2) acc2 = nc_clamped_relu2_f32(acc2, p.clamp_scale);
                if (cnt > 3) acc3 = nc_clamped_relu2_f32(acc3, p.clamp_scale);
            }
            out_f32[long(p0) * p.out_dim + row] = acc0;
            out_f32[long(p1) * p.out_dim + row] = acc1;
            if (cnt > 2) out_f32[long(p2) * p.out_dim + row] = acc2;
            if (cnt > 3) out_f32[long(p3) * p.out_dim + row] = acc3;
        }
    }
}

// ============================================================================
// OP 26: moe_mxfp4_grouped_prefill (grid = [ceil(out_dim/32), max_tiles], block = 128)
// Tile size = 16 routed pairs sharing one expert.
//   - valid_m == 1 or 2: zero-spill 2-row-per-sub-warp streaming fast paths.
//   - valid_m in 3..16: BM=16, BN=32, BK=32 simdgroup_float8x8 tensor-core path
//     (4 SGs x 8 rows x 16 tokens, 6 KiB TG mem, only 2 matrix accumulators/thread).
// bufs: [0] frame, [1] inp_f32, [2] weights_u8, [3] scales_u8,
//       [4] sorted_pairs, [5] expert_offsets, [6] tile_map (int2: x=eid, y=start_off),
//       [7] num_tiles, [8] out_f32
// push: top_k, out_dim, in_dim, is_w1, clamp_scale, pad0, pad1, pad2
// ============================================================================
#elif OP == 26
struct P26 { int top_k; int out_dim; int in_dim; int is_w1; float clamp_scale; int pad0; int pad1; int pad2; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const float* inp_f32 [[buffer(1)]],
    device const uchar* weights_u8 [[buffer(2)]],
    device const uchar* scales_u8 [[buffer(3)]],
    device const int* sorted_pairs [[buffer(4)]],
    device const int* expert_offsets [[buffer(5)]],
    device const int2* tile_map [[buffer(6)]],
    device const int* num_tiles [[buffer(7)]],
    device float* out_f32 [[buffer(8)]],
    constant P26& p [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    int tile_idx = int(tg.y);
    if (tile_idx >= num_tiles[0]) return;
    int2 desc = tile_map[tile_idx];
    int eid = desc.x;
    int start_off = desc.y;
    int end_off = expert_offsets[eid + 1];
    int valid_m = min(end_off - start_off, 16);
    if (valid_m <= 0) return;

    threadgroup int sm_pids[16];
    threadgroup int sm_act_rows[16];
    if (int(tid) < valid_m) {
        int pid = sorted_pairs[start_off + int(tid)];
        sm_pids[tid] = pid;
        sm_act_rows[tid] = (p.is_w1 != 0) ? (pid / p.top_k) : pid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int k32 = p.in_dim >> 5;
    int in_d4 = p.in_dim >> 2;
    device const float4* x4_base = reinterpret_cast<device const float4*>(inp_f32);

    // Fast path: valid_m == 1 (streaming x loads, 2 output rows per 8-lane sub-warp).
    if (valid_m == 1) {
        int row_in_cta = int(tid >> 3u);
        int sub_t = int(tid & 7u);
        int row0 = int(tg.x) * 32 + row_in_cta * 2;
        if (row0 >= p.out_dim) return;
        bool has1 = (row0 + 1 < p.out_dim);
        int pid0 = sm_pids[0];
        device const float4* x0 = x4_base + long(sm_act_rows[0]) * in_d4;
        long r0_glob = long(eid) * p.out_dim + row0;
        long r1_glob = has1 ? (r0_glob + 1) : r0_glob;
        device const uint4* w0_16 = reinterpret_cast<device const uint4*>(weights_u8 + r0_glob * (p.in_dim >> 1));
        device const uint4* w1_16 = reinterpret_cast<device const uint4*>(weights_u8 + r1_glob * (p.in_dim >> 1));
        device const uchar* s0_row = scales_u8 + r0_glob * k32;
        device const uchar* s1_row = scales_u8 + r1_glob * k32;

        float acc0 = 0.0f, acc1 = 0.0f;
        for (int kb = sub_t; kb < k32; kb += 8) {
            float ws0 = nc_e8m0_to_f32(s0_row[kb]);
            uint4 v0 = w0_16[kb];
            float ws1 = has1 ? nc_e8m0_to_f32(s1_row[kb]) : 0.0f;
            uint4 v1 = has1 ? w1_16[kb] : uint4(0u);
            int x4o = kb * 8;
            float sub0 = 0.0f, sub1 = 0.0f;
            float4 xa = x0[x4o + 0], xb = x0[x4o + 1];
            sub0 += nc_mxfp4_dot8(v0.x, xa, xb);
            if (has1) sub1 += nc_mxfp4_dot8(v1.x, xa, xb);
            xa = x0[x4o + 2]; xb = x0[x4o + 3];
            sub0 += nc_mxfp4_dot8(v0.y, xa, xb);
            if (has1) sub1 += nc_mxfp4_dot8(v1.y, xa, xb);
            xa = x0[x4o + 4]; xb = x0[x4o + 5];
            sub0 += nc_mxfp4_dot8(v0.z, xa, xb);
            if (has1) sub1 += nc_mxfp4_dot8(v1.z, xa, xb);
            xa = x0[x4o + 6]; xb = x0[x4o + 7];
            sub0 += nc_mxfp4_dot8(v0.w, xa, xb);
            if (has1) sub1 += nc_mxfp4_dot8(v1.w, xa, xb);
            acc0 = fma(sub0, ws0, acc0);
            if (has1) acc1 = fma(sub1, ws1, acc1);
        }
        for (uint off = 4u; off > 0u; off >>= 1u) {
            acc0 += simd_shuffle_xor(acc0, off);
            if (has1) acc1 += simd_shuffle_xor(acc1, off);
        }
        if (sub_t == 0 && pid0 >= 0) {
            if (p.is_w1 != 0) {
                acc0 = nc_clamped_relu2_f32(acc0, p.clamp_scale);
                if (has1) acc1 = nc_clamped_relu2_f32(acc1, p.clamp_scale);
            }
            long ob = long(pid0) * p.out_dim + row0;
            out_f32[ob] = acc0;
            if (has1) out_f32[ob + 1] = acc1;
        }
        return;
    }

    // Fast path: valid_m == 2 (2 output rows in lockstep sharing both x0 and x1 loads).
    if (valid_m == 2) {
        int row_in_cta = int(tid >> 3u);
        int sub_t = int(tid & 7u);
        int row0 = int(tg.x) * 32 + row_in_cta * 2;
        if (row0 >= p.out_dim) return;
        bool has1 = (row0 + 1 < p.out_dim);
        int pid0 = sm_pids[0], pid1 = sm_pids[1];
        device const float4* x0 = x4_base + long(sm_act_rows[0]) * in_d4;
        device const float4* x1 = x4_base + long(sm_act_rows[1]) * in_d4;
        long r0_glob = long(eid) * p.out_dim + row0;
        long r1_glob = has1 ? (r0_glob + 1) : r0_glob;
        device const uint4* w0_16 = reinterpret_cast<device const uint4*>(weights_u8 + r0_glob * (p.in_dim >> 1));
        device const uint4* w1_16 = reinterpret_cast<device const uint4*>(weights_u8 + r1_glob * (p.in_dim >> 1));
        device const uchar* s0_row = scales_u8 + r0_glob * k32;
        device const uchar* s1_row = scales_u8 + r1_glob * k32;

        float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
        for (int kb = sub_t; kb < k32; kb += 8) {
            float ws0 = nc_e8m0_to_f32(s0_row[kb]);
            uint4 v0 = w0_16[kb];
            float ws1 = has1 ? nc_e8m0_to_f32(s1_row[kb]) : 0.0f;
            uint4 v1 = has1 ? w1_16[kb] : uint4(0u);
            int x4o = kb * 8;
            float s00 = 0.0f, s01 = 0.0f, s10 = 0.0f, s11 = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float4 a0 = x0[x4o + q * 2], b0 = x0[x4o + q * 2 + 1];
                float4 a1 = x1[x4o + q * 2], b1 = x1[x4o + q * 2 + 1];
                uint wd0 = (q == 0) ? v0.x : ((q == 1) ? v0.y : ((q == 2) ? v0.z : v0.w));
                float4 wl0 = float4(nc_e2m1_fast(wd0), nc_e2m1_fast(wd0 >> 4u), nc_e2m1_fast(wd0 >> 8u), nc_e2m1_fast(wd0 >> 12u));
                float4 wh0 = float4(nc_e2m1_fast(wd0 >> 16u), nc_e2m1_fast(wd0 >> 20u), nc_e2m1_fast(wd0 >> 24u), nc_e2m1_fast(wd0 >> 28u));
                s00 += dot(wl0, a0) + dot(wh0, b0);
                s01 += dot(wl0, a1) + dot(wh0, b1);
                if (has1) {
                    uint wd1 = (q == 0) ? v1.x : ((q == 1) ? v1.y : ((q == 2) ? v1.z : v1.w));
                    float4 wl1 = float4(nc_e2m1_fast(wd1), nc_e2m1_fast(wd1 >> 4u), nc_e2m1_fast(wd1 >> 8u), nc_e2m1_fast(wd1 >> 12u));
                    float4 wh1 = float4(nc_e2m1_fast(wd1 >> 16u), nc_e2m1_fast(wd1 >> 20u), nc_e2m1_fast(wd1 >> 24u), nc_e2m1_fast(wd1 >> 28u));
                    s10 += dot(wl1, a0) + dot(wh1, b0);
                    s11 += dot(wl1, a1) + dot(wh1, b1);
                }
            }
            acc00 = fma(s00, ws0, acc00);
            acc01 = fma(s01, ws0, acc01);
            if (has1) {
                acc10 = fma(s10, ws1, acc10);
                acc11 = fma(s11, ws1, acc11);
            }
        }
        for (uint off = 4u; off > 0u; off >>= 1u) {
            acc00 += simd_shuffle_xor(acc00, off);
            acc01 += simd_shuffle_xor(acc01, off);
            if (has1) {
                acc10 += simd_shuffle_xor(acc10, off);
                acc11 += simd_shuffle_xor(acc11, off);
            }
        }
        if (sub_t == 0) {
            if (p.is_w1 != 0) {
                acc00 = nc_clamped_relu2_f32(acc00, p.clamp_scale);
                acc01 = nc_clamped_relu2_f32(acc01, p.clamp_scale);
                if (has1) {
                    acc10 = nc_clamped_relu2_f32(acc10, p.clamp_scale);
                    acc11 = nc_clamped_relu2_f32(acc11, p.clamp_scale);
                }
            }
            if (pid0 >= 0) {
                long ob0 = long(pid0) * p.out_dim + row0;
                out_f32[ob0] = acc00;
                if (has1) out_f32[ob0 + 1] = acc10;
            }
            if (pid1 >= 0) {
                long ob1 = long(pid1) * p.out_dim + row0;
                out_f32[ob1] = acc01;
                if (has1) out_f32[ob1 + 1] = acc11;
            }
        }
        return;
    }

    // Tensor-core simdgroup_float8x8 path for valid_m in 3..16:
    // BM=16 tokens x BN=32 output rows x BK=32 (6 KiB TG mem, 2 matrix tiles/SG).
    constexpr uint BK = 32u;
    threadgroup float sw[32u * BK]; // 4 KiB
    threadgroup float sx[16u * BK]; // 2 KiB
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r_w = tid >> 2u;   // 0..31 output rows in tile
    uint q_w = tid & 3u;    // 0..3 (8 nibbles = 4 bytes = 1 uint per thread)
    int row_w = int(tg.x) * 32 + int(r_w);
    bool valid_rw = (row_w < p.out_dim);
    long rw_glob = long(eid) * p.out_dim + row_w;
    device const uint* w_u32 = reinterpret_cast<device const uint*>(weights_u8 + rw_glob * (p.in_dim >> 1));
    device const uchar* s_u8 = scales_u8 + rw_glob * k32;

    uint t_x = tid >> 3u;   // 0..15 token slot in tile
    uint c_x = tid & 7u;    // 0..7 float4 within BK=32
    bool valid_tx = (int(t_x) < valid_m);
    device const float4* x_row = valid_tx ? (x4_base + long(sm_act_rows[t_x]) * in_d4) : x4_base;

    uint sg_n = sg * 8u;
    for (int kb = 0; kb < k32; ++kb) {
        threadgroup float* dw = sw + r_w * BK + q_w * 8u;
        if (valid_rw) {
            float ws = nc_e8m0_to_f32(s_u8[kb]);
            uint wd = w_u32[kb * 4 + int(q_w)];
            dw[0] = nc_e2m1_fast(wd) * ws;
            dw[1] = nc_e2m1_fast(wd >> 4u) * ws;
            dw[2] = nc_e2m1_fast(wd >> 8u) * ws;
            dw[3] = nc_e2m1_fast(wd >> 12u) * ws;
            dw[4] = nc_e2m1_fast(wd >> 16u) * ws;
            dw[5] = nc_e2m1_fast(wd >> 20u) * ws;
            dw[6] = nc_e2m1_fast(wd >> 24u) * ws;
            dw[7] = nc_e2m1_fast(wd >> 28u) * ws;
        } else {
            for (uint j = 0; j < 8u; ++j) dw[j] = 0.0f;
        }
        threadgroup float* dx = sx + t_x * BK + c_x * 4u;
        if (valid_tx) {
            float4 xv = x_row[kb * 8 + int(c_x)];
            dx[0] = xv.x; dx[1] = xv.y; dx[2] = xv.z; dx[3] = xv.w;
        } else {
            dx[0] = 0.0f; dx[1] = 0.0f; dx[2] = 0.0f; dx[3] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < BK; ks += 8u) {
            simdgroup_float8x8 mx0, mx1, mw;
            simdgroup_load(mx0, sx + 0u * BK + ks, BK);
            simdgroup_load(mx1, sx + 8u * BK + ks, BK);
            simdgroup_load(mw, sw + sg_n * BK + ks, BK, ulong2(0), true);
            simdgroup_multiply_accumulate(acc0, mx0, mw, acc0);
            simdgroup_multiply_accumulate(acc1, mx1, mw, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* stg = sw + sg * 128u;
    simdgroup_store(acc0, stg, 8u);
    simdgroup_store(acc1, stg + 64u, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < 128u; i += 32u) {
        int t = int(i >> 3u);
        int ln = int(i & 7u);
        int row = int(tg.x) * 32 + int(sg_n) + ln;
        if (t < valid_m && row < p.out_dim && sm_pids[t] >= 0) {
            float v = stg[i];
            if (p.is_w1 != 0) v = nc_clamped_relu2_f32(v, p.clamp_scale);
            out_f32[long(sm_pids[t]) * p.out_dim + row] = v;
        }
    }
}

// ============================================================================
// OP 27: moe_reduce_rmsnorm (grid = [num_tokens], block = 128)
// bufs: [0] frame, [1] partials_f32, [2] top_weights, [3] norm_w (bf16), [4] out_bf16
// push: top_k, latent_dim, eps, pad0
// ============================================================================
#elif OP == 27
struct P27 { int top_k; int latent_dim; float eps; int pad0; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const float* partials_f32 [[buffer(1)]],
    device const float* top_weights [[buffer(2)]],
    device const ushort* norm_w [[buffer(3)]],
    device ushort* out_bf16 [[buffer(4)]],
    constant P27& p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int t = int(tg.x);
    if (t >= frame.num_tokens) return;
    threadgroup float sm_red[4];
    threadgroup float sm_wt[16];
    if (int(tid) < p.top_k) sm_wt[tid] = top_weights[long(t) * p.top_k + int(tid)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* p_base = partials_f32 + long(t) * p.top_k * p.latent_dim;
    device ushort* dst = out_bf16 + long(t) * p.latent_dim;
    float sq = 0.0f;
    for (int d = int(tid); d < p.latent_dim; d += 128) {
        float acc = 0.0f;
        for (int k = 0; k < p.top_k; ++k) acc = fma(sm_wt[k], p_base[k * p.latent_dim + d], acc);
        float y = nc_round_bf16(acc);
        dst[d] = nc_f32_to_bf16(y);
        sq += y * y;
    }
    float rstd = rsqrt(nc_tg_sum(sq, sm_red, tid, 128u) / float(p.latent_dim) + p.eps);
    for (int d = int(tid); d < p.latent_dim; d += 128) {
        dst[d] = nc_f32_to_bf16(nc_bf16_to_f32(dst[d]) * rstd * nc_bf16_to_f32(norm_w[d]));
    }
}

// ============================================================================
// OP 28: moe_build_expert_tiles (grid = [1], block = 256)
// Builds histogram, prefix offsets, sorted_pairs, and 16-pair tile_map on GPU.
// bufs: [0] frame, [1] top_ids, [2] expert_offsets, [3] sorted_pairs, [4] tile_map, [5] num_tiles
// push: num_experts, top_k, pad0, pad1
// ============================================================================
#elif OP == 28
struct P28 { int num_experts; int top_k; int pad0; int pad1; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device const int* top_ids [[buffer(1)]],
    device int* expert_offsets [[buffer(2)]],
    device int* sorted_pairs [[buffer(3)]],
    device int2* tile_map [[buffer(4)]],
    device int* num_tiles [[buffer(5)]],
    constant P28& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_int sm_cnt[512];
    threadgroup atomic_int sm_off[512];
    threadgroup int sm_tile_off[512];
    int total_pairs = frame.num_tokens * p.top_k;
    for (int e = int(tid); e < p.num_experts; e += 256) {
        atomic_store_explicit(&sm_cnt[e], 0, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < total_pairs; i += 256) {
        int eid = top_ids[i];
        if (eid >= 0 && eid < p.num_experts) {
            atomic_fetch_add_explicit(&sm_cnt[eid], 1, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int run = 0, tiles = 0;
        for (int e = 0; e < p.num_experts; ++e) {
            int c = atomic_load_explicit(&sm_cnt[e], memory_order_relaxed);
            expert_offsets[e] = run;
            atomic_store_explicit(&sm_off[e], run, memory_order_relaxed);
            sm_tile_off[e] = tiles;
            run += c;
            tiles += (c + 15) >> 4;
        }
        expert_offsets[p.num_experts] = run;
        num_tiles[0] = tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (int e = int(tid); e < p.num_experts; e += 256) {
        int c = atomic_load_explicit(&sm_cnt[e], memory_order_relaxed);
        int bo = expert_offsets[e];
        int to = sm_tile_off[e];
        int nt_e = (c + 15) >> 4;
        for (int ti = 0; ti < nt_e; ++ti) tile_map[to + ti] = int2(e, bo + ti * 16);
    }
    for (int i = int(tid); i < total_pairs; i += 256) {
        int eid = top_ids[i];
        if (eid >= 0 && eid < p.num_experts) {
            int pos = atomic_fetch_add_explicit(&sm_off[eid], 1, memory_order_relaxed);
            sorted_pairs[pos] = i;
        }
    }
}

// ============================================================================
// OP 29: dsa_seed_synthetic (grid = [num_tokens], block = 128)
// bufs: [0] frame, [1] kv_cache (u8), [2] idx_cache (u8)
// push: head_dim, dsa_head_dim, fp8_kv_cache, pad0
// ============================================================================
#elif OP == 29
struct P29 { int head_dim; int dsa_head_dim; int fp8_kv_cache; int pad0; };
kernel void main0(
    constant NcFrame& frame [[buffer(0)]],
    device uchar* kv_cache [[buffer(1)]],
    device uchar* idx_cache [[buffer(2)]],
    constant P29& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    int s = int(tg.x);
    if (s >= frame.num_tokens) return;
    uint h = uint(s) * 2654435761u ^ uint(tid) * 2246822519u;
    int D = p.dsa_head_dim;
    device uchar* idx_row = idx_cache + long(s) * (D + 4);
    if (int(tid) < D) idx_row[tid] = uchar((0x30u + (h & 0x1Fu)) | ((h >> 8u) & 0x80u));
    if (tid == 0u) *reinterpret_cast<device float*>(idx_row + D) = 0.0625f;

    if (p.fp8_kv_cache != 0) {
        device uchar* kv_row = kv_cache + long(s) * (2 * p.head_dim + 16);
        for (int i = int(tid); i < 2 * p.head_dim; i += 128) {
            kv_row[i] = uchar(0x30u + ((h >> ((i >> 7) & 15)) & 0x1Fu));
        }
        if (tid < 4u) reinterpret_cast<device float*>(kv_row + 2 * p.head_dim)[tid] = 0.0625f;
    } else {
        device ushort* kv_row = reinterpret_cast<device ushort*>(kv_cache) + long(s) * (2 * p.head_dim);
        float v = float(int(h & 63u) - 32) * 0.015625f;
        for (int i = int(tid); i < 2 * p.head_dim; i += 128) {
            kv_row[i] = nc_f32_to_bf16((i & 1) == 0 ? v : -v);
        }
    }
}

#else
#error "Unknown OP in nemochonk.metal"
#endif
