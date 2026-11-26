#include "sol_attn.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPStream.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <tuple>

namespace dcu_sol_attn {

constexpr int HEAD_DIM = 128;
constexpr int BLOCK_M = 64;
constexpr int BLOCK_N = 64;
constexpr int LDS_K_STRIDE = 136;
constexpr int LDS_VT_STRIDE = 72;

using i32x4 = int __attribute__((ext_vector_type(4)));
using f32x4 = float __attribute__((ext_vector_type(4)));
using f32x2 = float __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t u) {
    uint32_t i = static_cast<uint32_t>(u) << 16;
    float f;
    memcpy(&f, &i, 4);
    return f;
}

template <typename T_IO>
__device__ __forceinline__ void load_pair_f32(uint32_t u, float& f0, float& f1);

template <>
__device__ __forceinline__ void load_pair_f32<__hip_bfloat16>(uint32_t u, float& f0, float& f1) {
    f0 = bf16_u16_to_f32(static_cast<uint16_t>(u & 0xFFFFu));
    f1 = bf16_u16_to_f32(static_cast<uint16_t>(u >> 16));
}

template <>
__device__ __forceinline__ void load_pair_f32<__half>(uint32_t u, float& f0, float& f1) {
    __half2 h2;
    memcpy(&h2, &u, 4);
    float2 f2 = __half22float2(h2);
    f0 = f2.x;
    f1 = f2.y;
}

template <typename T_IO>
__device__ __forceinline__ T_IO f32_to_io(float val);

template <>
__device__ __forceinline__ __hip_bfloat16 f32_to_io<__hip_bfloat16>(float val) {
    uint32_t u;
    memcpy(&u, &val, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    uint16_t bits = static_cast<uint16_t>(u >> 16);
    __hip_bfloat16 b;
    memcpy(&b, &bits, 2);
    return b;
}

template <>
__device__ __forceinline__ __half f32_to_io<__half>(float val) {
    return __float2half(val);
}

template <typename T_IO>
__device__ __forceinline__ float io_to_f32(T_IO val);

template <>
__device__ __forceinline__ float io_to_f32<__hip_bfloat16>(__hip_bfloat16 val) {
    uint16_t bits;
    memcpy(&bits, &val, 2);
    return bf16_u16_to_f32(bits);
}

template <>
__device__ __forceinline__ float io_to_f32<__half>(__half val) {
    return __half2float(val);
}

__device__ __forceinline__ i32x4 mma_i8_16x16x32(int64_t a, int64_t b, i32x4 c) {
#if defined(__gfx936__) || defined(__gfx928__)
    return __builtin_amdgcn_mmac_i32_16x16x32i8(a, b, c);
#else
    return c;
#endif
}

__device__ __forceinline__ uint32_t cvt_pk_u8(float x, uint32_t idx, uint32_t old) {
    return __builtin_amdgcn_cvt_pk_u8_f32(x, idx, old);
}

template <typename T_IO>
__global__ void __launch_bounds__(256) v_stats_stage1_kernel(
    const T_IO* __restrict__ v_ptr,
    float* __restrict__ part_ptr,
    int T, int H, int split_t,
    int64_t sv_b, int64_t sv_t, int64_t sv_h)
{
    const int bh = blockIdx.x;
    const int sp = blockIdx.y;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x;
    const int warp = tid >> 6;
    const int lane = tid & 63;
    const int c0 = lane * 2;

    const T_IO* vb = v_ptr + b * sv_b + h * sv_h + c0;
    const int t_per = (T + split_t - 1) / split_t;
    const int t0 = sp * t_per;
    const int t1 = min(T, t0 + t_per);

    float vs0 = 0.0f, vs1 = 0.0f;
    float mn0 = 1e30f, mn1 = 1e30f, mx0 = -1e30f, mx1 = -1e30f;
    for (int t = t0 + warp; t < t1; t += 4) {
        uint32_t vu = *reinterpret_cast<const uint32_t*>(&vb[static_cast<int64_t>(t) * sv_t]);
        float vf0, vf1;
        load_pair_f32<T_IO>(vu, vf0, vf1);
        vs0 += vf0;
        vs1 += vf1;
        mn0 = fminf(mn0, vf0);
        mn1 = fminf(mn1, vf1);
        mx0 = fmaxf(mx0, vf0);
        mx1 = fmaxf(mx1, vf1);
    }

    __shared__ float smem[4][3][HEAD_DIM];
    smem[warp][0][c0] = vs0; smem[warp][0][c0 + 1] = vs1;
    smem[warp][1][c0] = mn0; smem[warp][1][c0 + 1] = mn1;
    smem[warp][2][c0] = mx0; smem[warp][2][c0 + 1] = mx1;
    __syncthreads();

    if (tid < HEAD_DIM) {
        const int d = tid;
        float* out = part_ptr + (static_cast<int64_t>(bh) * split_t + sp) * (3 * HEAD_DIM) + d;
        out[0 * HEAD_DIM] = smem[0][0][d] + smem[1][0][d] + smem[2][0][d] + smem[3][0][d];
        out[1 * HEAD_DIM] = fminf(fminf(smem[0][1][d], smem[1][1][d]), fminf(smem[2][1][d], smem[3][1][d]));
        out[2 * HEAD_DIM] = fmaxf(fmaxf(smem[0][2][d], smem[1][2][d]), fmaxf(smem[2][2][d], smem[3][2][d]));
    }
}

__global__ void __launch_bounds__(128) v_stats_stage2_kernel(
    const float* __restrict__ part_ptr,
    float* __restrict__ vmean_ptr,
    float* __restrict__ vs_ptr,
    int T, int split_t)
{
    const int bh = blockIdx.x;
    const int d = threadIdx.x;
    const float* base = part_ptr + static_cast<int64_t>(bh) * split_t * (3 * HEAD_DIM) + d;

    float vs = 0.0f, vmin = 1e30f, vmax = -1e30f;
    for (int sp = 0; sp < split_t; ++sp) {
        const float* p = base + sp * (3 * HEAD_DIM);
        vs += p[0 * HEAD_DIM];
        vmin = fminf(vmin, p[1 * HEAD_DIM]);
        vmax = fmaxf(vmax, p[2 * HEAD_DIM]);
    }

    const float vm = vs / static_cast<float>(T);
    const float amax = fmaxf(fmaxf(vmax - vm, vm - vmin), 1e-6f);
    vmean_ptr[bh * HEAD_DIM + d] = vm;
    vs_ptr[bh * HEAD_DIM + d] = amax / 127.0f;
}

template <typename T_IO>
__global__ void __launch_bounds__(512) quantize_qk64_kernel(
    const T_IO* __restrict__ x_ptr,
    int8_t* __restrict__ q_ptr,
    float* __restrict__ scale_ptr,
    int T, int H, int n_blocks,
    int64_t sx_b, int64_t sx_t, int64_t sx_h)
{
    const int blk = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x;
    const int warp = tid >> 6;
    const int lane = tid & 63;
    const int c0 = lane * 2;
    const int t0 = blk * 64;
    constexpr int STEPS = 8; // 64 / 8

    const T_IO* base_x = x_ptr + b * sx_b + h * sx_h + c0;
    uint32_t raw[STEPS];
    float local_max = 0.0f;
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        const int gt = t0 + s * 8 + warp;
        uint32_t u = 0;
        if (gt < T) {
            u = *reinterpret_cast<const uint32_t*>(&base_x[static_cast<int64_t>(gt) * sx_t]);
            float f0, f1;
            load_pair_f32<T_IO>(u, f0, f1);
            local_max = fmaxf(local_max, fmaxf(fabsf(f0), fabsf(f1)));
        }
        raw[s] = u;
    }

    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 64));
    }
    __shared__ float smem_max[8];
    if (lane == 0) smem_max[warp] = local_max;
    __syncthreads();
    if (tid < 8) {
        float w = smem_max[tid];
        w = fmaxf(w, __shfl_xor(w, 1, 64));
        w = fmaxf(w, __shfl_xor(w, 2, 64));
        w = fmaxf(w, __shfl_xor(w, 4, 64));
        smem_max[0] = w;
    }
    __syncthreads();

    const float amax = fmaxf(smem_max[0], 1e-6f);
    const float inv_scale = 127.0f / amax;
    if (tid == 0) scale_ptr[bh * n_blocks + blk] = amax / 127.0f;

    int8_t* base_q = q_ptr + static_cast<int64_t>(bh) * T * HEAD_DIM + c0;
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        const int gt = t0 + s * 8 + warp;
        if (gt < T) {
            float f0, f1;
            load_pair_f32<T_IO>(raw[s], f0, f1);
            int q0 = max(-127, min(127, __float2int_rn(f0 * inv_scale)));
            int q1 = max(-127, min(127, __float2int_rn(f1 * inv_scale)));
            uint16_t pk = static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                          (static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
            *reinterpret_cast<uint16_t*>(&base_q[static_cast<int64_t>(gt) * HEAD_DIM]) = pk;
        }
    }
}

template <typename T_IO>
__global__ void __launch_bounds__(512) quantize_v64_tiled_kernel(
    const T_IO* __restrict__ v_ptr,
    const float* __restrict__ vmean_ptr,
    const float* __restrict__ vs_ptr,
    int8_t* __restrict__ vt_ptr,
    int T, int H, int n_blocks,
    int64_t sv_b, int64_t sv_t, int64_t sv_h)
{
    const int blk = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x;
    const int warp = tid >> 6;
    const int lane = tid & 63;
    const int c0 = lane * 2;
    const int t0 = blk * BLOCK_N;

    const float2 vm = *reinterpret_cast<const float2*>(&vmean_ptr[bh * HEAD_DIM + c0]);
    const float2 vs = *reinterpret_cast<const float2*>(&vs_ptr[bh * HEAD_DIM + c0]);
    const float iv0 = 1.0f / vs.x;
    const float iv1 = 1.0f / vs.y;

    alignas(16) __shared__ int8_t smem_vt[HEAD_DIM * LDS_VT_STRIDE];
    const T_IO* v_base = v_ptr + b * sv_b + h * sv_h + c0;

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int r = s * 8 + warp;
        const int gt = t0 + r;
        int8_t q0 = 0, q1 = 0;
        if (gt < T) {
            uint32_t u = *reinterpret_cast<const uint32_t*>(&v_base[static_cast<int64_t>(gt) * sv_t]);
            float f0, f1;
            load_pair_f32<T_IO>(u, f0, f1);
            q0 = static_cast<int8_t>(max(-127, min(127, __float2int_rn((f0 - vm.x) * iv0))));
            q1 = static_cast<int8_t>(max(-127, min(127, __float2int_rn((f1 - vm.y) * iv1))));
        }
        smem_vt[(c0 + 0) * LDS_VT_STRIDE + r] = q0;
        smem_vt[(c0 + 1) * LDS_VT_STRIDE + r] = q1;
    }
    __syncthreads();

    int8_t* out_blk = vt_ptr + (static_cast<int64_t>(bh) * n_blocks + blk) * (HEAD_DIM * BLOCK_N);
    const int od = tid >> 2;
    const int n_off = (tid & 3) << 4;
    *reinterpret_cast<int4*>(&out_blk[od * BLOCK_N + n_off]) =
        *reinterpret_cast<const int4*>(&smem_vt[od * LDS_VT_STRIDE + n_off]);
}

__global__ void __launch_bounds__(256) quantize_tail_means_kernel(
    const float* __restrict__ km_ptr,
    const float* __restrict__ vm_ptr,
    const float* __restrict__ vmean_ptr,
    const float* __restrict__ vs_ptr,
    int8_t* __restrict__ km_i8_ptr,
    float* __restrict__ kms_ptr,
    int8_t* __restrict__ vmt_i8_ptr,
    int n_blocks,
    int n_tail_blocks)
{
    const int blk = blockIdx.x; // 64-block chunk of n_blocks
    const int bh = blockIdx.y;
    const int tid = threadIdx.x; // 256 threads
    const int warp = tid >> 6;   // 0..3
    const int lane = tid & 63;   // 0..63
    const int c0 = lane * 2;
    const int t0 = blk * 64;

    const float2 vm_mean = *reinterpret_cast<const float2*>(&vmean_ptr[bh * HEAD_DIM + c0]);
    const float2 vs = *reinterpret_cast<const float2*>(&vs_ptr[bh * HEAD_DIM + c0]);
    const float iv0 = 1.0f / vs.x;
    const float iv1 = 1.0f / vs.y;

    const float* km_base = km_ptr + static_cast<int64_t>(bh) * n_blocks * HEAD_DIM + c0;
    const float* vm_base = vm_ptr + static_cast<int64_t>(bh) * n_blocks * HEAD_DIM + c0;

    float k_vals[16][2];
    float local_max = 0.0f;
    alignas(16) __shared__ int8_t smem_vmt[HEAD_DIM * LDS_VT_STRIDE];

    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int r = s * 4 + warp;
        const int gt = t0 + r;
        int8_t vq0 = 0, vq1 = 0;
        if (gt < n_blocks) {
            float2 kf = *reinterpret_cast<const float2*>(&km_base[static_cast<int64_t>(gt) * HEAD_DIM]);
            float2 vf = *reinterpret_cast<const float2*>(&vm_base[static_cast<int64_t>(gt) * HEAD_DIM]);
            k_vals[s][0] = kf.x;
            k_vals[s][1] = kf.y;
            local_max = fmaxf(local_max, fmaxf(fabsf(kf.x), fabsf(kf.y)));
            vq0 = static_cast<int8_t>(max(-127, min(127, __float2int_rn((vf.x - vm_mean.x) * iv0))));
            vq1 = static_cast<int8_t>(max(-127, min(127, __float2int_rn((vf.y - vm_mean.y) * iv1))));
        } else {
            k_vals[s][0] = 0.0f;
            k_vals[s][1] = 0.0f;
        }
        smem_vmt[(c0 + 0) * LDS_VT_STRIDE + r] = vq0;
        smem_vmt[(c0 + 1) * LDS_VT_STRIDE + r] = vq1;
    }

    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, off, 64));
    }
    __shared__ float smem_max[4];
    if (lane == 0) smem_max[warp] = local_max;
    __syncthreads();
    if (tid < 4) {
        float w = smem_max[tid];
        w = fmaxf(w, __shfl_xor(w, 1, 64));
        w = fmaxf(w, __shfl_xor(w, 2, 64));
        smem_max[0] = w;
    }
    __syncthreads();

    const float amax = fmaxf(smem_max[0], 1e-6f);
    const float inv_kscale = 127.0f / amax;
    if (tid == 0) kms_ptr[bh * n_tail_blocks + blk] = amax / 127.0f;

    int8_t* km_out_base = km_i8_ptr + static_cast<int64_t>(bh) * n_blocks * HEAD_DIM + c0;
    #pragma unroll
    for (int s = 0; s < 16; ++s) {
        const int r = s * 4 + warp;
        const int gt = t0 + r;
        if (gt < n_blocks) {
            int q0 = max(-127, min(127, __float2int_rn(k_vals[s][0] * inv_kscale)));
            int q1 = max(-127, min(127, __float2int_rn(k_vals[s][1] * inv_kscale)));
            uint16_t pk = static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                          (static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
            *reinterpret_cast<uint16_t*>(&km_out_base[static_cast<int64_t>(gt) * HEAD_DIM]) = pk;
        }
    }

    int8_t* vmt_blk = vmt_i8_ptr + (static_cast<int64_t>(bh) * n_tail_blocks + blk) * (HEAD_DIM * BLOCK_N);
    for (int i = tid; i < HEAD_DIM * 4; i += 256) {
        int od = i >> 2;
        int n_off = (i & 3) << 4;
        *reinterpret_cast<int4*>(&vmt_blk[od * BLOCK_N + n_off]) =
            *reinterpret_cast<const int4*>(&smem_vmt[od * LDS_VT_STRIDE + n_off]);
    }
}

template <typename T_IO>
__global__ void __launch_bounds__(256, 2) sol_attn_int8_kernel(
    const int8_t* __restrict__ q_i8_ptr,
    const int8_t* __restrict__ k_i8_ptr,
    const int8_t* __restrict__ vt_i8_ptr,
    const float* __restrict__ qs_ptr,
    const float* __restrict__ ks_ptr,
    const float* __restrict__ vs_ptr,
    const float* __restrict__ vmean_ptr,
    T_IO* __restrict__ out_ptr,
    const T_IO* __restrict__ sink_out_ptr,
    const float* __restrict__ sink_lse_ptr,
    const int32_t* __restrict__ lengths_ptr,
    const int32_t* __restrict__ routed_idx_ptr,
    const int32_t* __restrict__ routed_cnt_ptr,
    const uint8_t* __restrict__ exact_mask_ptr,
    const int8_t* __restrict__ km_i8_ptr,
    const int8_t* __restrict__ vmt_i8_ptr,
    const float* __restrict__ kms_ptr,
    const float* __restrict__ log2_len_ptr,
    const float* __restrict__ kb_ptr,
    int T, int n_blocks, int n_tail_blocks, int H,
    int sink_kv0, int sink_kv1, int sink_q0, int sink_q1,
    float log2s, int max_routed,
    int64_t stride_ob, int64_t stride_ot, int64_t stride_oh,
    int64_t stride_sob, int64_t stride_sot, int64_t stride_soh,
    int64_t stride_lseb, int64_t stride_lseh, int64_t stride_lset,
    int64_t stride_kbb,
    bool use_tail, bool has_key_bias, bool skip_sink_q, bool has_sink_init
) {
    const int qi = blockIdx.x;
    const int bh = blockIdx.y;
    const bool is_sink_q = (qi >= sink_q0) && (qi < sink_q1);
    if (skip_sink_q && is_sink_q) return;

    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int lane_r = lane & 15;
    const int lane_g = lane >> 4;
    const int qr = qi * BLOCK_M + warp_id * 16 + lane_r;
    const bool q_valid = (qr < T);

    const int8_t* q_base = q_i8_ptr + static_cast<int64_t>(bh) * T * HEAD_DIM;
    const int8_t* k_base = k_i8_ptr + static_cast<int64_t>(bh) * T * HEAD_DIM;
    const int8_t* vt_bh = vt_i8_ptr + static_cast<int64_t>(bh) * n_blocks * (HEAD_DIM * BLOCK_N);
    T_IO* o_base = out_ptr + static_cast<int64_t>(b) * stride_ob + static_cast<int64_t>(h) * stride_oh;

    int64_t q0 = q_valid ? *reinterpret_cast<const int64_t*>(&q_base[static_cast<int64_t>(qr) * HEAD_DIM + 0 * 32 + lane_g * 8]) : 0;
    int64_t q1 = q_valid ? *reinterpret_cast<const int64_t*>(&q_base[static_cast<int64_t>(qr) * HEAD_DIM + 1 * 32 + lane_g * 8]) : 0;
    int64_t q2 = q_valid ? *reinterpret_cast<const int64_t*>(&q_base[static_cast<int64_t>(qr) * HEAD_DIM + 2 * 32 + lane_g * 8]) : 0;
    int64_t q3 = q_valid ? *reinterpret_cast<const int64_t*>(&q_base[static_cast<int64_t>(qr) * HEAD_DIM + 3 * 32 + lane_g * 8]) : 0;

    const float q_scale_log2 = qs_ptr[bh * n_blocks + qi] * log2s;
    const float* ks_base = ks_ptr + bh * n_blocks;
    const float* vs_bh = vs_ptr + bh * HEAD_DIM;
    const float* vm_bh = vmean_ptr + bh * HEAD_DIM;

    const bool g_hi = (lane_g >= 2);
    const bool g_odd = (lane_g & 1) != 0;
    const uint32_t sel_keep = g_hi ? (g_odd ? 0x03020706u : 0x01000504u) : (g_odd ? 0x07060302u : 0x05040100u);
    const uint32_t sel_send = g_hi ? (g_odd ? 0x01000504u : 0x03020706u) : (g_odd ? 0x05040100u : 0x07060302u);
    const uint32_t sel_lo = g_odd ? 0x02060004u : 0x06020400u;
    const uint32_t sel_hi = g_odd ? 0x03070105u : 0x07030501u;

    alignas(16) __shared__ int8_t lds_k[BLOCK_N * LDS_K_STRIDE];
    alignas(16) __shared__ int8_t lds_vt[HEAD_DIM * LDS_VT_STRIDE];

    f32x4 o0={0,0,0,0}, o1={0,0,0,0}, o2={0,0,0,0}, o3={0,0,0,0};
    f32x4 o4={0,0,0,0}, o5={0,0,0,0}, o6={0,0,0,0}, o7={0,0,0,0};
    i32x4 pv0={0,0,0,0}, pv1={0,0,0,0}, pv2={0,0,0,0}, pv3={0,0,0,0};
    i32x4 pv4={0,0,0,0}, pv5={0,0,0,0}, pv6={0,0,0,0}, pv7={0,0,0,0};
    float m_i = -1e30f;
    float l_i = 0.0f;

    if (has_sink_init && q_valid) {
        const float* lse_base = sink_lse_ptr + static_cast<int64_t>(b) * stride_lseb + static_cast<int64_t>(h) * stride_lseh;
        m_i = lse_base[static_cast<int64_t>(qr) * stride_lset] * 1.4426950408889634f;
        l_i = 126.0f;
        const T_IO* so_base = sink_out_ptr + static_cast<int64_t>(b) * stride_sob + static_cast<int64_t>(h) * stride_soh;
        const T_IO* so_row = so_base + static_cast<int64_t>(qr) * stride_sot;
        f32x4* oarr[8] = {&o0, &o1, &o2, &o3, &o4, &o5, &o6, &o7};
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d = dt * 16 + lane_g;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int dc = d + e * 4;
                (*oarr[dt])[e] = (io_to_f32<T_IO>(so_row[dc]) - vm_bh[dc]) / vs_bh[dc] * 126.0f;
            }
        }
    }

    const int n_sink_kv = sink_kv1 - sink_kv0;
    const int64_t row_slot = static_cast<int64_t>(bh) * n_blocks + qi;
    const int total_exact = (!skip_sink_q && is_sink_q)
        ? n_blocks
        : (n_sink_kv + routed_cnt_ptr[row_slot]);
    const int32_t* routed_row_ptr = routed_idx_ptr + row_slot * max_routed;

    auto get_kj = [&](int idx) __attribute__((always_inline)) -> int {
        if (!skip_sink_q && is_sink_q) return idx;
        if (idx < n_sink_kv) return sink_kv0 + idx;
        return routed_row_ptr[idx - n_sink_kv];
    };

    int4 kp0, kp1, vp0, vp1;
    auto issue_pref_exact = [&](int kj) __attribute__((always_inline)) {
        const int kv_s = kj * BLOCK_N;
        const int8_t* vt_blk = vt_bh + static_cast<int64_t>(kj) * (HEAD_DIM * BLOCK_N);
        const int lin0 = tid, lin1 = 256 + tid;
        const int kr0 = kv_s + (lin0 >> 3), kr1 = kv_s + (lin1 >> 3);
        kp0 = (kr0 < T) ? *reinterpret_cast<const int4*>(&k_base[static_cast<int64_t>(kr0) * HEAD_DIM + ((lin0 & 7) << 4)]) : int4{0,0,0,0};
        kp1 = (kr1 < T) ? *reinterpret_cast<const int4*>(&k_base[static_cast<int64_t>(kr1) * HEAD_DIM + ((lin1 & 7) << 4)]) : int4{0,0,0,0};
        vp0 = *reinterpret_cast<const int4*>(&vt_blk[(lin0 >> 2) * 64 + ((lin0 & 3) << 4)]);
        vp1 = *reinterpret_cast<const int4*>(&vt_blk[(lin1 >> 2) * 64 + ((lin1 & 3) << 4)]);
    };
    auto store_pref = [&]() __attribute__((always_inline)) {
        const int lin0 = tid, lin1 = 256 + tid;
        *reinterpret_cast<int4*>(&lds_k[(lin0 >> 3) * LDS_K_STRIDE + ((lin0 & 7) << 4)]) = kp0;
        *reinterpret_cast<int4*>(&lds_k[(lin1 >> 3) * LDS_K_STRIDE + ((lin1 & 7) << 4)]) = kp1;
        *reinterpret_cast<int4*>(&lds_vt[(lin0 >> 2) * LDS_VT_STRIDE + ((lin0 & 3) << 4)]) = vp0;
        *reinterpret_cast<int4*>(&lds_vt[(lin1 >> 2) * LDS_VT_STRIDE + ((lin1 & 3) << 4)]) = vp1;
    };

    auto run_int8_block_step = [&](float qk_scale, int valid_len, const float* block_bias_ptr, const uint8_t* exact_mask_blk, int p_start, bool is_tail_step, auto&& next_pref_fn) __attribute__((always_inline)) {
        i32x4 s0={0,0,0,0}, s1={0,0,0,0}, s2={0,0,0,0}, s3={0,0,0,0};
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int k_col = kc * 32 + lane_g * 8;
            const int64_t kf0 = *reinterpret_cast<const int64_t*>(&lds_k[(0 * 16 + lane_r) * LDS_K_STRIDE + k_col]);
            const int64_t kf1 = *reinterpret_cast<const int64_t*>(&lds_k[(1 * 16 + lane_r) * LDS_K_STRIDE + k_col]);
            const int64_t kf2 = *reinterpret_cast<const int64_t*>(&lds_k[(2 * 16 + lane_r) * LDS_K_STRIDE + k_col]);
            const int64_t kf3 = *reinterpret_cast<const int64_t*>(&lds_k[(3 * 16 + lane_r) * LDS_K_STRIDE + k_col]);
            const int64_t qa = (kc == 0) ? q0 : (kc == 1) ? q1 : (kc == 2) ? q2 : q3;
            s0 = mma_i8_16x16x32(qa, kf0, s0);
            s1 = mma_i8_16x16x32(qa, kf1, s1);
            s2 = mma_i8_16x16x32(qa, kf2, s2);
            s3 = mma_i8_16x16x32(qa, kf3, s3);
        }

        float fs0[4], fs1[4], fs2[4], fs3[4];
        auto prep_s = [&](const i32x4& t, float fs[4], int base) __attribute__((always_inline)) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int col = base + lane_g + e * 4;
                if (is_tail_step) {
                    int blk_idx = p_start + col;
                    if (blk_idx >= n_blocks || exact_mask_blk[blk_idx] != 0) {
                        fs[e] = -1e30f;
                    } else {
                        fs[e] = static_cast<float>(t[e]) * qk_scale + log2_len_ptr[blk_idx];
                    }
                } else {
                    if (col >= valid_len) {
                        fs[e] = -1e30f;
                    } else {
                        float val = static_cast<float>(t[e]) * qk_scale;
                        if (has_key_bias) val += block_bias_ptr[col];
                        fs[e] = val;
                    }
                }
            }
        };
        prep_s(s0, fs0, 0); prep_s(s1, fs1, 16); prep_s(s2, fs2, 32); prep_s(s3, fs3, 48);

        auto fmax4 = [](const float a[4]) __attribute__((always_inline)) -> float {
            return fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3]));
        };
        float m_blk = fmaxf(fmaxf(fmax4(fs0), fmax4(fs1)), fmaxf(fmax4(fs2), fmax4(fs3)));
        m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 16, 64));
        m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 32, 64));

        const bool nm = (m_blk > m_i);
        if (__any(nm)) {
            const float a = nm ? __builtin_exp2f(m_i - m_blk) : 1.0f;
            m_i = nm ? m_blk : m_i;
            l_i *= a;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                o0[e] = (o0[e] + static_cast<float>(pv0[e])) * a; pv0[e] = 0;
                o1[e] = (o1[e] + static_cast<float>(pv1[e])) * a; pv1[e] = 0;
                o2[e] = (o2[e] + static_cast<float>(pv2[e])) * a; pv2[e] = 0;
                o3[e] = (o3[e] + static_cast<float>(pv3[e])) * a; pv3[e] = 0;
                o4[e] = (o4[e] + static_cast<float>(pv4[e])) * a; pv4[e] = 0;
                o5[e] = (o5[e] + static_cast<float>(pv5[e])) * a; pv5[e] = 0;
                o6[e] = (o6[e] + static_cast<float>(pv6[e])) * a; pv6[e] = 0;
                o7[e] = (o7[e] + static_cast<float>(pv7[e])) * a; pv7[e] = 0;
            }
        }

        const float b2 = 6.9772799f - m_i;
        float lb = 0.0f;
        auto quant_pair = [&](const float fa[4], const float fb[4], uint32_t& pk0, uint32_t& pk1) __attribute__((always_inline)) {
            float e0 = (fa[0] > -1e20f) ? __builtin_exp2f(fa[0] + b2) : 0.0f;
            float e1 = (fa[1] > -1e20f) ? __builtin_exp2f(fa[1] + b2) : 0.0f;
            float e2 = (fa[2] > -1e20f) ? __builtin_exp2f(fa[2] + b2) : 0.0f;
            float e3 = (fa[3] > -1e20f) ? __builtin_exp2f(fa[3] + b2) : 0.0f;
            float e4 = (fb[0] > -1e20f) ? __builtin_exp2f(fb[0] + b2) : 0.0f;
            float e5 = (fb[1] > -1e20f) ? __builtin_exp2f(fb[1] + b2) : 0.0f;
            float e6 = (fb[2] > -1e20f) ? __builtin_exp2f(fb[2] + b2) : 0.0f;
            float e7 = (fb[3] > -1e20f) ? __builtin_exp2f(fb[3] + b2) : 0.0f;
            lb += (e0 + e1 + e2 + e3 + e4 + e5 + e6 + e7);
            pk0 = cvt_pk_u8(e0, 0, 0); pk0 = cvt_pk_u8(e1, 1, pk0); pk0 = cvt_pk_u8(e2, 2, pk0); pk0 = cvt_pk_u8(e3, 3, pk0);
            pk1 = cvt_pk_u8(e4, 0, 0); pk1 = cvt_pk_u8(e5, 1, pk1); pk1 = cvt_pk_u8(e6, 2, pk1); pk1 = cvt_pk_u8(e7, 3, pk1);
        };
        uint32_t p0, p1, p2, p3;
        quant_pair(fs0, fs1, p0, p1);
        quant_pair(fs2, fs3, p2, p3);

        uint32_t ms0 = g_hi ? p1 : p0, ms1 = g_hi ? p3 : p2;
        uint32_t f32_0 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(g_hi ? p0 : p1), 32, 64));
        uint32_t f32_1 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(g_hi ? p2 : p3), 32, 64));
        uint32_t kp_0 = __builtin_amdgcn_perm(f32_0, ms0, sel_keep), sp_0 = __builtin_amdgcn_perm(f32_0, ms0, sel_send);
        uint32_t kp_1 = __builtin_amdgcn_perm(f32_1, ms1, sel_keep), sp_1 = __builtin_amdgcn_perm(f32_1, ms1, sel_send);
        uint32_t f16_0 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(sp_0), 16, 64));
        uint32_t f16_1 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(sp_1), 16, 64));

        next_pref_fn();

        int64_t pf0 = static_cast<int64_t>(__builtin_amdgcn_perm(f16_0, kp_0, sel_lo)) | (static_cast<int64_t>(__builtin_amdgcn_perm(f16_0, kp_0, sel_hi)) << 32);
        int64_t pf1 = static_cast<int64_t>(__builtin_amdgcn_perm(f16_1, kp_1, sel_lo)) | (static_cast<int64_t>(__builtin_amdgcn_perm(f16_1, kp_1, sel_hi)) << 32);

        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int nc = np * 32 + lane_g * 8;
            const int64_t pa = (np == 0) ? pf0 : pf1;
            const int64_t v0 = *reinterpret_cast<const int64_t*>(&lds_vt[(0 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v1 = *reinterpret_cast<const int64_t*>(&lds_vt[(1 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v2 = *reinterpret_cast<const int64_t*>(&lds_vt[(2 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v3 = *reinterpret_cast<const int64_t*>(&lds_vt[(3 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            pv0 = mma_i8_16x16x32(pa, v0, pv0);
            pv1 = mma_i8_16x16x32(pa, v1, pv1);
            pv2 = mma_i8_16x16x32(pa, v2, pv2);
            pv3 = mma_i8_16x16x32(pa, v3, pv3);
            const int64_t v4 = *reinterpret_cast<const int64_t*>(&lds_vt[(4 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v5 = *reinterpret_cast<const int64_t*>(&lds_vt[(5 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v6 = *reinterpret_cast<const int64_t*>(&lds_vt[(6 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v7 = *reinterpret_cast<const int64_t*>(&lds_vt[(7 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            pv4 = mma_i8_16x16x32(pa, v4, pv4);
            pv5 = mma_i8_16x16x32(pa, v5, pv5);
            pv6 = mma_i8_16x16x32(pa, v6, pv6);
            pv7 = mma_i8_16x16x32(pa, v7, pv7);
        }

        lb += __shfl_xor(lb, 16, 64);
        lb += __shfl_xor(lb, 32, 64);
        l_i += lb;
    };

    if (total_exact > 0) {
        int cur_kj = get_kj(0);
        issue_pref_exact(cur_kj);
        store_pref();
        __syncthreads();

        for (int idx = 0; idx < total_exact; ++idx) {
            int next_kj = 0;
            const int k_len = lengths_ptr[cur_kj];
            const float* bias_ptr = has_key_bias ? (kb_ptr + static_cast<int64_t>(b) * stride_kbb + static_cast<int64_t>(cur_kj) * BLOCK_N) : nullptr;

            auto next_fn = [&]() __attribute__((always_inline)) {
                if (idx + 1 < total_exact) {
                    next_kj = get_kj(idx + 1);
                    issue_pref_exact(next_kj);
                }
            };

            run_int8_block_step(q_scale_log2 * ks_base[cur_kj], k_len, bias_ptr, nullptr, 0, false, next_fn);

            if (idx + 1 < total_exact) {
                __syncthreads();
                store_pref();
                __syncthreads();
                cur_kj = next_kj;
            }
        }
        __syncthreads();
    }

    if (use_tail && !is_sink_q && n_tail_blocks > 0) {
        const int8_t* km_base = km_i8_ptr + static_cast<int64_t>(bh) * n_blocks * HEAD_DIM;
        const int8_t* vmt_bh = vmt_i8_ptr + static_cast<int64_t>(bh) * n_tail_blocks * (HEAD_DIM * BLOCK_N);
        const float* kms_bh = kms_ptr + bh * n_tail_blocks;
        const uint8_t* em_row_ptr = exact_mask_ptr + row_slot * n_blocks;

        auto issue_pref_tail = [&](int tblk) __attribute__((always_inline)) {
            const int kv_s = tblk * BLOCK_N;
            const int8_t* vmt_blk = vmt_bh + static_cast<int64_t>(tblk) * (HEAD_DIM * BLOCK_N);
            const int lin0 = tid, lin1 = 256 + tid;
            const int kr0 = kv_s + (lin0 >> 3), kr1 = kv_s + (lin1 >> 3);
            kp0 = (kr0 < n_blocks) ? *reinterpret_cast<const int4*>(&km_base[static_cast<int64_t>(kr0) * HEAD_DIM + ((lin0 & 7) << 4)]) : int4{0,0,0,0};
            kp1 = (kr1 < n_blocks) ? *reinterpret_cast<const int4*>(&km_base[static_cast<int64_t>(kr1) * HEAD_DIM + ((lin1 & 7) << 4)]) : int4{0,0,0,0};
            vp0 = *reinterpret_cast<const int4*>(&vmt_blk[(lin0 >> 2) * 64 + ((lin0 & 3) << 4)]);
            vp1 = *reinterpret_cast<const int4*>(&vmt_blk[(lin1 >> 2) * 64 + ((lin1 & 3) << 4)]);
        };

        issue_pref_tail(0);
        store_pref();
        __syncthreads();

        for (int tblk = 0; tblk < n_tail_blocks; ++tblk) {
            auto next_fn = [&]() __attribute__((always_inline)) {
                if (tblk + 1 < n_tail_blocks) {
                    issue_pref_tail(tblk + 1);
                }
            };

            run_int8_block_step(q_scale_log2 * kms_bh[tblk], BLOCK_N, nullptr, em_row_ptr, tblk * BLOCK_N, true, next_fn);

            if (tblk + 1 < n_tail_blocks) {
                __syncthreads();
                store_pref();
                __syncthreads();
            }
        }
    }

    if (q_valid) {
        const float inv_l = 1.0f / fmaxf(l_i, 1e-30f);
        f32x4* oarr[8] = {&o0, &o1, &o2, &o3, &o4, &o5, &o6, &o7};
        i32x4* parr[8] = {&pv0, &pv1, &pv2, &pv3, &pv4, &pv5, &pv6, &pv7};
        T_IO* o_row = o_base + static_cast<int64_t>(qr) * stride_ot;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d = dt * 16 + lane_g;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int dc = d + e * 4;
                const float val = ((*oarr[dt])[e] + static_cast<float>((*parr[dt])[e])) * inv_l * vs_bh[dc] + vm_bh[dc];
                o_row[dc] = f32_to_io<T_IO>(val);
            }
        }
    }
}

template <typename T_IO>
void launch_sol_attn_int8_impl(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    torch::Tensor& out,
    const torch::Tensor& sink_out,
    const torch::Tensor& sink_lse,
    const torch::Tensor& lengths,
    const torch::Tensor& routed_idx,
    const torch::Tensor& routed_cnt,
    const torch::Tensor& exact_mask,
    const torch::Tensor& km,
    const torch::Tensor& vm,
    const torch::Tensor& log2_len,
    const torch::Tensor& kb,
    int sink_kv0, int sink_kv1, int sink_q0, int sink_q1,
    float log2s, int max_routed,
    bool use_tail, bool has_key_bias, bool skip_sink_q, bool has_sink_init
) {
    const int B = static_cast<int>(q.size(0));
    const int T = static_cast<int>(q.size(1));
    const int H = static_cast<int>(q.size(2));
    const int n_blocks = static_cast<int>(lengths.numel());
    const int n_tail_blocks = (n_blocks + 63) / 64;
    const int BH = B * H;
    const int split_t = std::min(64, std::max(1, (T + 255) / 256));

    auto opts = q.options();
    auto q_i8 = torch::empty({BH, T, HEAD_DIM}, opts.dtype(torch::kInt8));
    auto k_i8 = torch::empty({BH, T, HEAD_DIM}, opts.dtype(torch::kInt8));
    auto vt_i8 = torch::empty({BH, n_blocks, HEAD_DIM, BLOCK_N}, opts.dtype(torch::kInt8));
    auto qs = torch::empty({BH, n_blocks}, opts.dtype(torch::kFloat32));
    auto ks = torch::empty({BH, n_blocks}, opts.dtype(torch::kFloat32));
    auto vs = torch::empty({BH, HEAD_DIM}, opts.dtype(torch::kFloat32));
    auto vmean = torch::empty({BH, HEAD_DIM}, opts.dtype(torch::kFloat32));
    auto part = torch::empty({BH, split_t, 3, HEAD_DIM}, opts.dtype(torch::kFloat32));

    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

    hipLaunchKernelGGL(
        (v_stats_stage1_kernel<T_IO>), dim3(BH, split_t), dim3(256), 0, stream,
        reinterpret_cast<const T_IO*>(v.data_ptr()), part.data_ptr<float>(),
        T, H, split_t, v.stride(0), v.stride(1), v.stride(2));
    hipLaunchKernelGGL(
        v_stats_stage2_kernel, dim3(BH), dim3(128), 0, stream,
        part.data_ptr<float>(), vmean.data_ptr<float>(), vs.data_ptr<float>(), T, split_t);
    hipLaunchKernelGGL(
        (quantize_qk64_kernel<T_IO>), dim3(n_blocks, BH), dim3(512), 0, stream,
        reinterpret_cast<const T_IO*>(q.data_ptr()), q_i8.data_ptr<int8_t>(), qs.data_ptr<float>(),
        T, H, n_blocks, q.stride(0), q.stride(1), q.stride(2));
    hipLaunchKernelGGL(
        (quantize_qk64_kernel<T_IO>), dim3(n_blocks, BH), dim3(512), 0, stream,
        reinterpret_cast<const T_IO*>(k.data_ptr()), k_i8.data_ptr<int8_t>(), ks.data_ptr<float>(),
        T, H, n_blocks, k.stride(0), k.stride(1), k.stride(2));
    hipLaunchKernelGGL(
        (quantize_v64_tiled_kernel<T_IO>), dim3(n_blocks, BH), dim3(512), 0, stream,
        reinterpret_cast<const T_IO*>(v.data_ptr()), vmean.data_ptr<float>(), vs.data_ptr<float>(),
        vt_i8.data_ptr<int8_t>(), T, H, n_blocks, v.stride(0), v.stride(1), v.stride(2));

    torch::Tensor km_i8, vmt_i8, kms;
    if (use_tail) {
        km_i8 = torch::empty({BH, n_blocks, HEAD_DIM}, opts.dtype(torch::kInt8));
        vmt_i8 = torch::empty({BH, n_tail_blocks, HEAD_DIM, BLOCK_N}, opts.dtype(torch::kInt8));
        kms = torch::empty({BH, n_tail_blocks}, opts.dtype(torch::kFloat32));
        hipLaunchKernelGGL(
            quantize_tail_means_kernel, dim3(n_tail_blocks, BH), dim3(256), 0, stream,
            km.data_ptr<float>(), vm.data_ptr<float>(), vmean.data_ptr<float>(), vs.data_ptr<float>(),
            km_i8.data_ptr<int8_t>(), kms.data_ptr<float>(), vmt_i8.data_ptr<int8_t>(),
            n_blocks, n_tail_blocks);
    } else {
        km_i8 = torch::empty({1}, opts.dtype(torch::kInt8));
        vmt_i8 = torch::empty({1}, opts.dtype(torch::kInt8));
        kms = torch::empty({1}, opts.dtype(torch::kFloat32));
    }

    hipLaunchKernelGGL(
        (sol_attn_int8_kernel<T_IO>), dim3(n_blocks, BH), dim3(256), 0, stream,
        q_i8.data_ptr<int8_t>(), k_i8.data_ptr<int8_t>(), vt_i8.data_ptr<int8_t>(),
        qs.data_ptr<float>(), ks.data_ptr<float>(), vs.data_ptr<float>(), vmean.data_ptr<float>(),
        reinterpret_cast<T_IO*>(out.data_ptr()),
        reinterpret_cast<const T_IO*>(sink_out.data_ptr()), sink_lse.data_ptr<float>(),
        lengths.data_ptr<int32_t>(), routed_idx.data_ptr<int32_t>(), routed_cnt.data_ptr<int32_t>(),
        exact_mask.data_ptr<uint8_t>(),
        km_i8.data_ptr<int8_t>(), vmt_i8.data_ptr<int8_t>(), kms.data_ptr<float>(),
        log2_len.data_ptr<float>(), kb.data_ptr<float>(),
        T, n_blocks, n_tail_blocks, H,
        sink_kv0, sink_kv1, sink_q0, sink_q1,
        log2s, max_routed,
        out.stride(0), out.stride(1), out.stride(2),
        sink_out.stride(0), sink_out.stride(1), sink_out.stride(2),
        sink_lse.stride(0), sink_lse.stride(1), sink_lse.stride(2),
        kb.stride(0),
        use_tail, has_key_bias, skip_sink_q, has_sink_init);
}

void launch_sol_attn_int8_kernel(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    torch::Tensor& out,
    const torch::Tensor& sink_out,
    const torch::Tensor& sink_lse,
    const torch::Tensor& lengths,
    const torch::Tensor& routed_idx,
    const torch::Tensor& routed_cnt,
    const torch::Tensor& exact_mask,
    const torch::Tensor& km,
    const torch::Tensor& vm,
    const torch::Tensor& log2_len,
    const torch::Tensor& kb,
    int sink_kv0,
    int sink_kv1,
    int sink_q0,
    int sink_q1,
    float log2s,
    int max_routed,
    bool use_tail,
    bool has_key_bias,
    bool skip_sink_q,
    bool has_sink_init
) {
    if (q.dtype() == torch::kBFloat16) {
        launch_sol_attn_int8_impl<__hip_bfloat16>(
            q, k, v, out, sink_out, sink_lse, lengths, routed_idx, routed_cnt,
            exact_mask, km, vm, log2_len, kb,
            sink_kv0, sink_kv1, sink_q0, sink_q1, log2s, max_routed,
            use_tail, has_key_bias, skip_sink_q, has_sink_init);
    } else if (q.dtype() == torch::kHalf) {
        launch_sol_attn_int8_impl<__half>(
            q, k, v, out, sink_out, sink_lse, lengths, routed_idx, routed_cnt,
            exact_mask, km, vm, log2_len, kb,
            sink_kv0, sink_kv1, sink_q0, sink_q1, log2s, max_routed,
            use_tail, has_key_bias, skip_sink_q, has_sink_init);
    } else {
        TORCH_CHECK(false, "dcu_sol_attn_int8 only supports bfloat16 and float16");
    }
}

} // namespace dcu_sol_attn
