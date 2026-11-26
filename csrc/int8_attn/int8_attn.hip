#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <c10/hip/HIPStream.h>
#include <cmath>
#include <cstdint>
#include <tuple>

namespace {

constexpr int HEAD_DIM = 128;
constexpr int BLOCK_M = 128;
constexpr int BLOCK_N = 64;
constexpr int LDS_K_STRIDE = 136;
constexpr int LDS_VT_STRIDE = 72;

using i32x4 = int __attribute__((ext_vector_type(4)));
using f32x4 = float __attribute__((ext_vector_type(4)));
using f32x2 = float __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t u) {
    union {
        uint32_t i;
        float f;
    } x;
    x.i = static_cast<uint32_t>(u) << 16;
    return x.f;
}

template <typename T_IO>
__device__ __forceinline__ void load_pair_f32(uint32_t u, float& f0, float& f1);

template <>
__device__ __forceinline__ void load_pair_f32<__hip_bfloat16>(uint32_t u, float& f0, float& f1) {
    f0 = bf16_u16_to_f32(static_cast<uint16_t>(u & 0xffffu));
    f1 = bf16_u16_to_f32(static_cast<uint16_t>(u >> 16));
}

template <>
__device__ __forceinline__ void load_pair_f32<__half>(uint32_t u, float& f0, float& f1) {
    const __half2 h2 = *reinterpret_cast<const __half2*>(&u);
    const float2 f = __half22float2(h2);
    f0 = f.x;
    f1 = f.y;
}

template <typename T_IO>
__device__ __forceinline__ T_IO f32_to_io(float x);

template <>
__device__ __forceinline__ __hip_bfloat16 f32_to_io<__hip_bfloat16>(float x) {
    return __float2bfloat16(x);
}

template <>
__device__ __forceinline__ __half f32_to_io<__half>(float x) {
    return __float2half(x);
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
__global__ void __launch_bounds__(256) kv_stats_stage1_kernel(
    const T_IO* __restrict__ k_ptr,
    const T_IO* __restrict__ v_ptr,
    float* __restrict__ part_ptr,
    int T, int H, int split_t,
    int64_t sk_b, int64_t sk_t, int64_t sk_h,
    int64_t sv_b, int64_t sv_t, int64_t sv_h)
{
    const int bh = blockIdx.x;
    const int sp = blockIdx.y;
    const int b = bh / H, h = bh % H;
    const int tid = threadIdx.x;
    const int warp = tid >> 6;
    const int lane = tid & 63;
    const int c0 = lane * 2;

    const T_IO* kb = k_ptr + b * sk_b + h * sk_h + c0;
    const T_IO* vb = v_ptr + b * sv_b + h * sv_h + c0;
    const int t_per = (T + split_t - 1) / split_t;
    const int t0 = sp * t_per;
    const int t1 = min(T, t0 + t_per);

    float ks0 = 0.0f, ks1 = 0.0f, vs0 = 0.0f, vs1 = 0.0f;
    float mn0 = 1e30f, mn1 = 1e30f, mx0 = -1e30f, mx1 = -1e30f;
    for (int t = t0 + warp; t < t1; t += 4) {
        uint32_t ku = *reinterpret_cast<const uint32_t*>(&kb[static_cast<int64_t>(t) * sk_t]);
        uint32_t vu = *reinterpret_cast<const uint32_t*>(&vb[static_cast<int64_t>(t) * sv_t]);
        float kf0, kf1, vf0, vf1;
        load_pair_f32<T_IO>(ku, kf0, kf1);
        load_pair_f32<T_IO>(vu, vf0, vf1);
        ks0 += kf0;
        ks1 += kf1;
        vs0 += vf0;
        vs1 += vf1;
        mn0 = fminf(mn0, vf0);
        mn1 = fminf(mn1, vf1);
        mx0 = fmaxf(mx0, vf0);
        mx1 = fmaxf(mx1, vf1);
    }

    __shared__ float smem[4][4][HEAD_DIM];
    smem[warp][0][c0] = ks0;
    smem[warp][0][c0 + 1] = ks1;
    smem[warp][1][c0] = vs0;
    smem[warp][1][c0 + 1] = vs1;
    smem[warp][2][c0] = mn0;
    smem[warp][2][c0 + 1] = mn1;
    smem[warp][3][c0] = mx0;
    smem[warp][3][c0 + 1] = mx1;
    __syncthreads();

    if (tid < HEAD_DIM) {
        const int d = tid;
        float* out = part_ptr + (static_cast<int64_t>(bh) * split_t + sp) * (4 * HEAD_DIM) + d;
        out[0 * HEAD_DIM] = smem[0][0][d] + smem[1][0][d] + smem[2][0][d] + smem[3][0][d];
        out[1 * HEAD_DIM] = smem[0][1][d] + smem[1][1][d] + smem[2][1][d] + smem[3][1][d];
        out[2 * HEAD_DIM] = fminf(fminf(smem[0][2][d], smem[1][2][d]), fminf(smem[2][2][d], smem[3][2][d]));
        out[3 * HEAD_DIM] = fmaxf(fmaxf(smem[0][3][d], smem[1][3][d]), fmaxf(smem[2][3][d], smem[3][3][d]));
    }
}

__global__ void __launch_bounds__(128) kv_stats_stage2_kernel(
    const float* __restrict__ part_ptr,
    float* __restrict__ kmean_ptr,
    float* __restrict__ vmean_ptr,
    float* __restrict__ vs_ptr,
    int T, int split_t)
{
    const int bh = blockIdx.x;
    const int d = threadIdx.x;
    const float* base = part_ptr + static_cast<int64_t>(bh) * split_t * (4 * HEAD_DIM) + d;

    float ks = 0.0f, vs = 0.0f, vmin = 1e30f, vmax = -1e30f;
    for (int sp = 0; sp < split_t; ++sp) {
        const float* p = base + sp * (4 * HEAD_DIM);
        ks += p[0 * HEAD_DIM];
        vs += p[1 * HEAD_DIM];
        vmin = fminf(vmin, p[2 * HEAD_DIM]);
        vmax = fmaxf(vmax, p[3 * HEAD_DIM]);
    }

    const float inv_t = 1.0f / static_cast<float>(T);
    const float km = ks * inv_t;
    const float vm = vs * inv_t;
    const float amax = fmaxf(fmaxf(vmax - vm, vm - vmin), 1e-6f);
    kmean_ptr[bh * HEAD_DIM + d] = km;
    vmean_ptr[bh * HEAD_DIM + d] = vm;
    vs_ptr[bh * HEAD_DIM + d] = amax / 127.0f;
}

template <typename T_IO, int BLOCK_LEN, bool SUB_MEAN>
__global__ void __launch_bounds__(512) quantize_qk_warp_kernel(
    const T_IO* __restrict__ x_ptr,
    const float* __restrict__ mean_ptr,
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
    const int t0 = blk * BLOCK_LEN;
    constexpr int STEPS = BLOCK_LEN / 8;

    float m0 = 0.0f, m1 = 0.0f;
    if constexpr (SUB_MEAN) {
        const float2 mv = *reinterpret_cast<const float2*>(&mean_ptr[bh * HEAD_DIM + c0]);
        m0 = mv.x;
        m1 = mv.y;
    }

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
            if constexpr (SUB_MEAN) {
                f0 -= m0;
                f1 -= m1;
            }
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
            if constexpr (SUB_MEAN) {
                f0 -= m0;
                f1 -= m1;
            }
            int q0 = max(-127, min(127, __float2int_rn(f0 * inv_scale)));
            int q1 = max(-127, min(127, __float2int_rn(f1 * inv_scale)));
            uint16_t pk = static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                          (static_cast<uint16_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
            *reinterpret_cast<uint16_t*>(&base_q[static_cast<int64_t>(gt) * HEAD_DIM]) = pk;
        }
    }
}

template <typename T_IO>
__global__ void __launch_bounds__(512) quantize_v_warp_tiled_kernel(
    const T_IO* __restrict__ v_ptr,
    const float* __restrict__ vmean_ptr,
    const float* __restrict__ vs_ptr,
    int8_t* __restrict__ vt_ptr,
    int T, int H, int n_blocks_n,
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

    int8_t* out_blk = vt_ptr + (static_cast<int64_t>(bh) * n_blocks_n + blk) * (HEAD_DIM * BLOCK_N);
    const int od = tid >> 2;
    const int n_off = (tid & 3) << 4;
    *reinterpret_cast<int4*>(&out_blk[od * BLOCK_N + n_off]) =
        *reinterpret_cast<const int4*>(&smem_vt[od * LDS_VT_STRIDE + n_off]);
}

template <typename T_IO, bool HAS_TAIL>
__global__ void __launch_bounds__(256, 1) int8_flash_attn_kernel(
    const int8_t* __restrict__ q_ptr,
    const int8_t* __restrict__ k_ptr,
    const int8_t* __restrict__ vt_ptr,
    const float* __restrict__ qs_ptr,
    const float* __restrict__ ks_ptr,
    const float* __restrict__ vs_ptr,
    const float* __restrict__ vmean_ptr,
    T_IO* __restrict__ o_ptr,
    int T, int H, int nbm, int nbn, float l2s,
    int64_t so_b, int64_t so_t, int64_t so_h)
{
    const int qi_blk = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh % H;
    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int lane_r = lane & 15;
    const int lane_g = lane >> 4;
    const int qr0 = qi_blk * BLOCK_M + warp_id * 16 + lane_r;
    const int qr1 = qr0 + 64;

    const int8_t* q_base = q_ptr + static_cast<int64_t>(bh) * T * HEAD_DIM;
    const int8_t* k_base = k_ptr + static_cast<int64_t>(bh) * T * HEAD_DIM;
    const int8_t* vt_bh = vt_ptr + static_cast<int64_t>(bh) * nbn * (HEAD_DIM * BLOCK_N);
    T_IO* o_base = o_ptr + b * so_b + h * so_h;

    const bool q0_valid = !HAS_TAIL || (qr0 < T);
    const bool q1_valid = !HAS_TAIL || (qr1 < T);
    int64_t q0_0 = q0_valid ? *reinterpret_cast<const int64_t*>(&q_base[static_cast<int64_t>(qr0) * HEAD_DIM + 0 * 32 + lane_g * 8]) : 0;
    int64_t q0_1 = q0_valid ? *reinterpret_cast<const int64_t*>(&q_base[static_cast<int64_t>(qr0) * HEAD_DIM + 1 * 32 + lane_g * 8]) : 0;
    int64_t q0_2 = q0_valid ? *reinterpret_cast<const int64_t*>(&q_base[static_cast<int64_t>(qr0) * HEAD_DIM + 2 * 32 + lane_g * 8]) : 0;
    int64_t q0_3 = q0_valid ? *reinterpret_cast<const int64_t*>(&q_base[static_cast<int64_t>(qr0) * HEAD_DIM + 3 * 32 + lane_g * 8]) : 0;
    int64_t q1_0 = q1_valid ? *reinterpret_cast<const int64_t*>(&q_base[static_cast<int64_t>(qr1) * HEAD_DIM + 0 * 32 + lane_g * 8]) : 0;
    int64_t q1_1 = q1_valid ? *reinterpret_cast<const int64_t*>(&q_base[static_cast<int64_t>(qr1) * HEAD_DIM + 1 * 32 + lane_g * 8]) : 0;
    int64_t q1_2 = q1_valid ? *reinterpret_cast<const int64_t*>(&q_base[static_cast<int64_t>(qr1) * HEAD_DIM + 2 * 32 + lane_g * 8]) : 0;
    int64_t q1_3 = q1_valid ? *reinterpret_cast<const int64_t*>(&q_base[static_cast<int64_t>(qr1) * HEAD_DIM + 3 * 32 + lane_g * 8]) : 0;

    const float q_scale_log2 = qs_ptr[bh * nbm + qi_blk] * l2s;
    const float* ks_base = ks_ptr + bh * nbn;

    const bool g_hi = (lane_g >= 2);
    const bool g_odd = (lane_g & 1) != 0;
    const uint32_t sel_keep = g_hi ? (g_odd ? 0x03020706u : 0x01000504u) : (g_odd ? 0x07060302u : 0x05040100u);
    const uint32_t sel_send = g_hi ? (g_odd ? 0x01000504u : 0x03020706u) : (g_odd ? 0x05040100u : 0x07060302u);
    const uint32_t sel_lo = g_odd ? 0x02060004u : 0x06020400u;
    const uint32_t sel_hi = g_odd ? 0x03070105u : 0x07030501u;

    alignas(16) __shared__ int8_t lds_k[BLOCK_N * LDS_K_STRIDE];
    alignas(16) __shared__ int8_t lds_vt[HEAD_DIM * LDS_VT_STRIDE];

    f32x4 o0_0={0,0,0,0}, o0_1={0,0,0,0}, o0_2={0,0,0,0}, o0_3={0,0,0,0};
    f32x4 o0_4={0,0,0,0}, o0_5={0,0,0,0}, o0_6={0,0,0,0}, o0_7={0,0,0,0};
    f32x4 o1_0={0,0,0,0}, o1_1={0,0,0,0}, o1_2={0,0,0,0}, o1_3={0,0,0,0};
    f32x4 o1_4={0,0,0,0}, o1_5={0,0,0,0}, o1_6={0,0,0,0}, o1_7={0,0,0,0};
    i32x4 pv0_0={0,0,0,0}, pv0_1={0,0,0,0}, pv0_2={0,0,0,0}, pv0_3={0,0,0,0};
    i32x4 pv0_4={0,0,0,0}, pv0_5={0,0,0,0}, pv0_6={0,0,0,0}, pv0_7={0,0,0,0};
    i32x4 pv1_0={0,0,0,0}, pv1_1={0,0,0,0}, pv1_2={0,0,0,0}, pv1_3={0,0,0,0};
    i32x4 pv1_4={0,0,0,0}, pv1_5={0,0,0,0}, pv1_6={0,0,0,0}, pv1_7={0,0,0,0};
    float m_i0 = -1e30f, l_i0 = 0.0f, m_i1 = -1e30f, l_i1 = 0.0f;

    int4 kp0, kp1, vp0, vp1;
    auto issue_pref = [&](int blk) __attribute__((always_inline)) {
        const int kv_s = blk * BLOCK_N;
        const int8_t* vt_blk = vt_bh + static_cast<int64_t>(blk) * (HEAD_DIM * BLOCK_N);
        const int lin0 = threadIdx.x, lin1 = 256 + threadIdx.x;
        const int kr0 = kv_s + (lin0 >> 3), kr1 = kv_s + (lin1 >> 3);
        kp0 = (!HAS_TAIL || kr0 < T) ? *reinterpret_cast<const int4*>(&k_base[static_cast<int64_t>(kr0) * HEAD_DIM + ((lin0 & 7) << 4)]) : int4{0,0,0,0};
        kp1 = (!HAS_TAIL || kr1 < T) ? *reinterpret_cast<const int4*>(&k_base[static_cast<int64_t>(kr1) * HEAD_DIM + ((lin1 & 7) << 4)]) : int4{0,0,0,0};
        vp0 = *reinterpret_cast<const int4*>(&vt_blk[(lin0 >> 2) * 64 + ((lin0 & 3) << 4)]);
        vp1 = *reinterpret_cast<const int4*>(&vt_blk[(lin1 >> 2) * 64 + ((lin1 & 3) << 4)]);
    };
    auto store_pref = [&]() __attribute__((always_inline)) {
        const int lin0 = threadIdx.x, lin1 = 256 + threadIdx.x;
        *reinterpret_cast<int4*>(&lds_k[(lin0 >> 3) * LDS_K_STRIDE + ((lin0 & 7) << 4)]) = kp0;
        *reinterpret_cast<int4*>(&lds_k[(lin1 >> 3) * LDS_K_STRIDE + ((lin1 & 7) << 4)]) = kp1;
        *reinterpret_cast<int4*>(&lds_vt[(lin0 >> 2) * LDS_VT_STRIDE + ((lin0 & 3) << 4)]) = vp0;
        *reinterpret_cast<int4*>(&lds_vt[(lin1 >> 2) * LDS_VT_STRIDE + ((lin1 & 3) << 4)]) = vp1;
    };

    const int tail_n = T - (nbn - 1) * BLOCK_N;
    issue_pref(0);
    store_pref();
    __syncthreads();

    for (int kj = 0; kj < nbn; ++kj) {
        const float qk_scale = q_scale_log2 * ks_base[kj];
        i32x4 s0_0={0,0,0,0}, s0_1={0,0,0,0}, s0_2={0,0,0,0}, s0_3={0,0,0,0};
        i32x4 s1_0={0,0,0,0}, s1_1={0,0,0,0}, s1_2={0,0,0,0}, s1_3={0,0,0,0};

        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int k_col = kc * 32 + lane_g * 8;
            const int64_t kf0 = *reinterpret_cast<const int64_t*>(&lds_k[(0 * 16 + lane_r) * LDS_K_STRIDE + k_col]);
            const int64_t kf1 = *reinterpret_cast<const int64_t*>(&lds_k[(1 * 16 + lane_r) * LDS_K_STRIDE + k_col]);
            const int64_t kf2 = *reinterpret_cast<const int64_t*>(&lds_k[(2 * 16 + lane_r) * LDS_K_STRIDE + k_col]);
            const int64_t kf3 = *reinterpret_cast<const int64_t*>(&lds_k[(3 * 16 + lane_r) * LDS_K_STRIDE + k_col]);
            const int64_t qa = (kc == 0) ? q0_0 : (kc == 1) ? q0_1 : (kc == 2) ? q0_2 : q0_3;
            const int64_t qb = (kc == 0) ? q1_0 : (kc == 1) ? q1_1 : (kc == 2) ? q1_2 : q1_3;
            s0_0 = mma_i8_16x16x32(qa, kf0, s0_0); s1_0 = mma_i8_16x16x32(qb, kf0, s1_0);
            s0_1 = mma_i8_16x16x32(qa, kf1, s0_1); s1_1 = mma_i8_16x16x32(qb, kf1, s1_1);
            s0_2 = mma_i8_16x16x32(qa, kf2, s0_2); s1_2 = mma_i8_16x16x32(qb, kf2, s1_2);
            s0_3 = mma_i8_16x16x32(qa, kf3, s0_3); s1_3 = mma_i8_16x16x32(qb, kf3, s1_3);
        }

        const bool has_tail = HAS_TAIL && (kj == nbn - 1 && tail_n < BLOCK_N);
        if (has_tail) {
            auto mask_s = [&](i32x4& t, int base) __attribute__((always_inline)) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (base + lane_g + e * 4 >= tail_n) t[e] = -0x3f000000;
                }
            };
            mask_s(s0_0, 0); mask_s(s0_1, 16); mask_s(s0_2, 32); mask_s(s0_3, 48);
            mask_s(s1_0, 0); mask_s(s1_1, 16); mask_s(s1_2, 32); mask_s(s1_3, 48);
        }

        auto vmax4 = [](i32x4 a) __attribute__((always_inline)) -> int {
            return max(max(a[0], a[1]), max(a[2], a[3]));
        };
        int m_i32_0 = max(max(vmax4(s0_0), vmax4(s0_1)), max(vmax4(s0_2), vmax4(s0_3)));
        int m_i32_1 = max(max(vmax4(s1_0), vmax4(s1_1)), max(vmax4(s1_2), vmax4(s1_3)));
        const int m0_x16 = __shfl_xor(m_i32_0, 16, 64), m1_x16 = __shfl_xor(m_i32_1, 16, 64);
        m_i32_0 = max(m_i32_0, m0_x16); m_i32_1 = max(m_i32_1, m1_x16);
        const int m0_x32 = __shfl_xor(m_i32_0, 32, 64), m1_x32 = __shfl_xor(m_i32_1, 32, 64);
        m_i32_0 = max(m_i32_0, m0_x32); m_i32_1 = max(m_i32_1, m1_x32);

        const float m_blk0 = static_cast<float>(m_i32_0) * qk_scale;
        const float m_blk1 = static_cast<float>(m_i32_1) * qk_scale;
        const bool nm0 = (m_blk0 > m_i0), nm1 = (m_blk1 > m_i1);

        if (__any(nm0)) {
            const float a0 = nm0 ? __builtin_exp2f(m_i0 - m_blk0) : 1.0f;
            m_i0 = nm0 ? m_blk0 : m_i0;
            l_i0 *= a0;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                o0_0[e] = (o0_0[e] + static_cast<float>(pv0_0[e])) * a0; pv0_0[e] = 0;
                o0_1[e] = (o0_1[e] + static_cast<float>(pv0_1[e])) * a0; pv0_1[e] = 0;
                o0_2[e] = (o0_2[e] + static_cast<float>(pv0_2[e])) * a0; pv0_2[e] = 0;
                o0_3[e] = (o0_3[e] + static_cast<float>(pv0_3[e])) * a0; pv0_3[e] = 0;
                o0_4[e] = (o0_4[e] + static_cast<float>(pv0_4[e])) * a0; pv0_4[e] = 0;
                o0_5[e] = (o0_5[e] + static_cast<float>(pv0_5[e])) * a0; pv0_5[e] = 0;
                o0_6[e] = (o0_6[e] + static_cast<float>(pv0_6[e])) * a0; pv0_6[e] = 0;
                o0_7[e] = (o0_7[e] + static_cast<float>(pv0_7[e])) * a0; pv0_7[e] = 0;
            }
        }
        if (__any(nm1)) {
            const float a1 = nm1 ? __builtin_exp2f(m_i1 - m_blk1) : 1.0f;
            m_i1 = nm1 ? m_blk1 : m_i1;
            l_i1 *= a1;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                o1_0[e] = (o1_0[e] + static_cast<float>(pv1_0[e])) * a1; pv1_0[e] = 0;
                o1_1[e] = (o1_1[e] + static_cast<float>(pv1_1[e])) * a1; pv1_1[e] = 0;
                o1_2[e] = (o1_2[e] + static_cast<float>(pv1_2[e])) * a1; pv1_2[e] = 0;
                o1_3[e] = (o1_3[e] + static_cast<float>(pv1_3[e])) * a1; pv1_3[e] = 0;
                o1_4[e] = (o1_4[e] + static_cast<float>(pv1_4[e])) * a1; pv1_4[e] = 0;
                o1_5[e] = (o1_5[e] + static_cast<float>(pv1_5[e])) * a1; pv1_5[e] = 0;
                o1_6[e] = (o1_6[e] + static_cast<float>(pv1_6[e])) * a1; pv1_6[e] = 0;
                o1_7[e] = (o1_7[e] + static_cast<float>(pv1_7[e])) * a1; pv1_7[e] = 0;
            }
        }

        const f32x2 qk_s2 = {qk_scale, qk_scale};
        const f32x2 b2_0 = {6.9772799f - m_i0, 6.9772799f - m_i0};
        const f32x2 b2_1 = {6.9772799f - m_i1, 6.9772799f - m_i1};
        f32x2 lb2_0 = {0.f, 0.f}, lb2_1 = {0.f, 0.f};

        auto quant_row = [&](i32x4& t0, i32x4& t1, int b0, const f32x2& bias2, f32x2& lb2, uint32_t& pk0, uint32_t& pk1) __attribute__((always_inline)) {
            f32x2 d0a = f32x2{static_cast<float>(t0[0]), static_cast<float>(t0[1])} * qk_s2 + bias2;
            f32x2 d0b = f32x2{static_cast<float>(t0[2]), static_cast<float>(t0[3])} * qk_s2 + bias2;
            f32x2 d1a = f32x2{static_cast<float>(t1[0]), static_cast<float>(t1[1])} * qk_s2 + bias2;
            f32x2 d1b = f32x2{static_cast<float>(t1[2]), static_cast<float>(t1[3])} * qk_s2 + bias2;
            float e0 = __builtin_exp2f(d0a[0]), e1 = __builtin_exp2f(d0a[1]);
            float e2 = __builtin_exp2f(d0b[0]), e3 = __builtin_exp2f(d0b[1]);
            float e4 = __builtin_exp2f(d1a[0]), e5 = __builtin_exp2f(d1a[1]);
            float e6 = __builtin_exp2f(d1b[0]), e7 = __builtin_exp2f(d1b[1]);
            if (has_tail) {
                if (b0 + lane_g + 0 >= tail_n) e0 = 0.0f;
                if (b0 + lane_g + 4 >= tail_n) e1 = 0.0f;
                if (b0 + lane_g + 8 >= tail_n) e2 = 0.0f;
                if (b0 + lane_g + 12 >= tail_n) e3 = 0.0f;
                if (b0 + 16 + lane_g + 0 >= tail_n) e4 = 0.0f;
                if (b0 + 16 + lane_g + 4 >= tail_n) e5 = 0.0f;
                if (b0 + 16 + lane_g + 8 >= tail_n) e6 = 0.0f;
                if (b0 + 16 + lane_g + 12 >= tail_n) e7 = 0.0f;
            }
            lb2 += f32x2{e0, e1}; lb2 += f32x2{e2, e3};
            lb2 += f32x2{e4, e5}; lb2 += f32x2{e6, e7};
            pk0 = cvt_pk_u8(e0, 0, 0); pk0 = cvt_pk_u8(e1, 1, pk0); pk0 = cvt_pk_u8(e2, 2, pk0); pk0 = cvt_pk_u8(e3, 3, pk0);
            pk1 = cvt_pk_u8(e4, 0, 0); pk1 = cvt_pk_u8(e5, 1, pk1); pk1 = cvt_pk_u8(e6, 2, pk1); pk1 = cvt_pk_u8(e7, 3, pk1);
        };
        uint32_t p0_0, p0_1, p0_2, p0_3, p1_0, p1_1, p1_2, p1_3;
        quant_row(s0_0, s0_1, 0,  b2_0, lb2_0, p0_0, p0_1);
        quant_row(s0_2, s0_3, 32, b2_0, lb2_0, p0_2, p0_3);
        quant_row(s1_0, s1_1, 0,  b2_1, lb2_1, p1_0, p1_1);
        quant_row(s1_2, s1_3, 32, b2_1, lb2_1, p1_2, p1_3);

        uint32_t ms0 = g_hi ? p0_1 : p0_0, ms1 = g_hi ? p0_3 : p0_2;
        uint32_t ms2 = g_hi ? p1_1 : p1_0, ms3 = g_hi ? p1_3 : p1_2;
        uint32_t f32_0 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(g_hi ? p0_0 : p0_1), 32, 64));
        uint32_t f32_1 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(g_hi ? p0_2 : p0_3), 32, 64));
        uint32_t f32_2 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(g_hi ? p1_0 : p1_1), 32, 64));
        uint32_t f32_3 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(g_hi ? p1_2 : p1_3), 32, 64));
        uint32_t kp_0 = __builtin_amdgcn_perm(f32_0, ms0, sel_keep), sp_0 = __builtin_amdgcn_perm(f32_0, ms0, sel_send);
        uint32_t kp_1 = __builtin_amdgcn_perm(f32_1, ms1, sel_keep), sp_1 = __builtin_amdgcn_perm(f32_1, ms1, sel_send);
        uint32_t kp_2 = __builtin_amdgcn_perm(f32_2, ms2, sel_keep), sp_2 = __builtin_amdgcn_perm(f32_2, ms2, sel_send);
        uint32_t kp_3 = __builtin_amdgcn_perm(f32_3, ms3, sel_keep), sp_3 = __builtin_amdgcn_perm(f32_3, ms3, sel_send);
        uint32_t f16_0 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(sp_0), 16, 64));
        uint32_t f16_1 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(sp_1), 16, 64));
        uint32_t f16_2 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(sp_2), 16, 64));
        uint32_t f16_3 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(sp_3), 16, 64));
        if (kj + 1 < nbn) issue_pref(kj + 1);
        int64_t pf0_0 = static_cast<int64_t>(__builtin_amdgcn_perm(f16_0, kp_0, sel_lo)) | (static_cast<int64_t>(__builtin_amdgcn_perm(f16_0, kp_0, sel_hi)) << 32);
        int64_t pf0_1 = static_cast<int64_t>(__builtin_amdgcn_perm(f16_1, kp_1, sel_lo)) | (static_cast<int64_t>(__builtin_amdgcn_perm(f16_1, kp_1, sel_hi)) << 32);
        int64_t pf1_0 = static_cast<int64_t>(__builtin_amdgcn_perm(f16_2, kp_2, sel_lo)) | (static_cast<int64_t>(__builtin_amdgcn_perm(f16_2, kp_2, sel_hi)) << 32);
        int64_t pf1_1 = static_cast<int64_t>(__builtin_amdgcn_perm(f16_3, kp_3, sel_lo)) | (static_cast<int64_t>(__builtin_amdgcn_perm(f16_3, kp_3, sel_hi)) << 32);

        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int nc = np * 32 + lane_g * 8;
            const int64_t pa = (np == 0) ? pf0_0 : pf0_1;
            const int64_t pb = (np == 0) ? pf1_0 : pf1_1;
            const int64_t v0 = *reinterpret_cast<const int64_t*>(&lds_vt[(0 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v1 = *reinterpret_cast<const int64_t*>(&lds_vt[(1 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v2 = *reinterpret_cast<const int64_t*>(&lds_vt[(2 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v3 = *reinterpret_cast<const int64_t*>(&lds_vt[(3 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            pv0_0 = mma_i8_16x16x32(pa, v0, pv0_0); pv1_0 = mma_i8_16x16x32(pb, v0, pv1_0);
            pv0_1 = mma_i8_16x16x32(pa, v1, pv0_1); pv1_1 = mma_i8_16x16x32(pb, v1, pv1_1);
            pv0_2 = mma_i8_16x16x32(pa, v2, pv0_2); pv1_2 = mma_i8_16x16x32(pb, v2, pv1_2);
            pv0_3 = mma_i8_16x16x32(pa, v3, pv0_3); pv1_3 = mma_i8_16x16x32(pb, v3, pv1_3);
            const int64_t v4 = *reinterpret_cast<const int64_t*>(&lds_vt[(4 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v5 = *reinterpret_cast<const int64_t*>(&lds_vt[(5 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v6 = *reinterpret_cast<const int64_t*>(&lds_vt[(6 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v7 = *reinterpret_cast<const int64_t*>(&lds_vt[(7 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            pv0_4 = mma_i8_16x16x32(pa, v4, pv0_4); pv1_4 = mma_i8_16x16x32(pb, v4, pv1_4);
            pv0_5 = mma_i8_16x16x32(pa, v5, pv0_5); pv1_5 = mma_i8_16x16x32(pb, v5, pv1_5);
            pv0_6 = mma_i8_16x16x32(pa, v6, pv0_6); pv1_6 = mma_i8_16x16x32(pb, v6, pv1_6);
            pv0_7 = mma_i8_16x16x32(pa, v7, pv0_7); pv1_7 = mma_i8_16x16x32(pb, v7, pv1_7);
        }

        float lb0 = lb2_0[0] + lb2_0[1], lb1 = lb2_1[0] + lb2_1[1];
        lb0 += __shfl_xor(lb0, 16, 64); lb0 += __shfl_xor(lb0, 32, 64);
        lb1 += __shfl_xor(lb1, 16, 64); lb1 += __shfl_xor(lb1, 32, 64);
        l_i0 += lb0;
        l_i1 += lb1;
        if (kj + 1 < nbn) {
            __syncthreads();
            store_pref();
            __syncthreads();
        }
    }

    const float* vs_bh = vs_ptr + bh * HEAD_DIM;
    const float* vm_bh = vmean_ptr + bh * HEAD_DIM;
    auto store_o = [&](int qr, float inv_l,
                       f32x4& x0, f32x4& x1, f32x4& x2, f32x4& x3, f32x4& x4, f32x4& x5, f32x4& x6, f32x4& x7,
                       i32x4& p0, i32x4& p1, i32x4& p2, i32x4& p3, i32x4& p4, i32x4& p5, i32x4& p6, i32x4& p7) __attribute__((always_inline)) {
        f32x4* oarr[8] = {&x0, &x1, &x2, &x3, &x4, &x5, &x6, &x7};
        i32x4* parr[8] = {&p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7};
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d = dt * 16 + lane_g;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int dc = d + e * 4;
                const float val = ((*oarr[dt])[e] + static_cast<float>((*parr[dt])[e])) * inv_l * vs_bh[dc] + vm_bh[dc];
                o_base[qr * so_t + dc] = f32_to_io<T_IO>(val);
            }
        }
    };
    if (q0_valid) store_o(qr0, 1.0f / fmaxf(l_i0, 1e-30f), o0_0, o0_1, o0_2, o0_3, o0_4, o0_5, o0_6, o0_7, pv0_0, pv0_1, pv0_2, pv0_3, pv0_4, pv0_5, pv0_6, pv0_7);
    if (q1_valid) store_o(qr1, 1.0f / fmaxf(l_i1, 1e-30f), o1_0, o1_1, o1_2, o1_3, o1_4, o1_5, o1_6, o1_7, pv1_0, pv1_1, pv1_2, pv1_3, pv1_4, pv1_5, pv1_6, pv1_7);
}

template <typename T_IO, bool HAS_TAIL>
__global__ void __launch_bounds__(256, 1) int8_flash_attn_fused_q_kernel(
    const T_IO* __restrict__ q_ptr,
    const int8_t* __restrict__ k_ptr,
    const int8_t* __restrict__ vt_ptr,
    const float* __restrict__ ks_ptr,
    const float* __restrict__ vs_ptr,
    const float* __restrict__ vmean_ptr,
    T_IO* __restrict__ o_ptr,
    int T, int H, int nbm, int nbn, float l2s,
    int64_t sq_b, int64_t sq_t, int64_t sq_h,
    int64_t so_b, int64_t so_t, int64_t so_h)
{
    const int qi_blk = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / H, h = bh % H;
    const int warp_id = threadIdx.x >> 6;
    const int lane = threadIdx.x & 63;
    const int lane_r = lane & 15;
    const int lane_g = lane >> 4;
    const int qr0 = qi_blk * BLOCK_M + warp_id * 16 + lane_r;
    const int qr1 = qr0 + 64;

    const T_IO* q_bh = q_ptr + b * sq_b + h * sq_h;
    const int8_t* k_base = k_ptr + static_cast<int64_t>(bh) * T * HEAD_DIM;
    const int8_t* vt_bh = vt_ptr + static_cast<int64_t>(bh) * nbn * (HEAD_DIM * BLOCK_N);
    T_IO* o_base = o_ptr + b * so_b + h * so_h;

    const bool q0_valid = !HAS_TAIL || (qr0 < T);
    const bool q1_valid = !HAS_TAIL || (qr1 < T);

    alignas(16) __shared__ int8_t lds_k[BLOCK_N * LDS_K_STRIDE];
    alignas(16) __shared__ int8_t lds_vt[HEAD_DIM * LDS_VT_STRIDE];

    float* smem_wmax = reinterpret_cast<float*>(lds_k);
    __shared__ float smem_qscale;
    __shared__ float smem_inv_scale;

    float r0_vals[4][8];
    float r1_vals[4][8];
    float lmax = 0.0f;

    auto load_q_row = [&](int qr, bool valid, float vals[4][8]) {
        if (valid) {
            const T_IO* rptr = q_bh + static_cast<int64_t>(qr) * sq_t;
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                const int c_base = kc * 32 + lane_g * 8;
                const int4 raw = *reinterpret_cast<const int4*>(&rptr[c_base]);
                float f0, f1, f2, f3, f4, f5, f6, f7;
                load_pair_f32<T_IO>(raw.x, f0, f1);
                load_pair_f32<T_IO>(raw.y, f2, f3);
                load_pair_f32<T_IO>(raw.z, f4, f5);
                load_pair_f32<T_IO>(raw.w, f6, f7);
                vals[kc][0] = f0; vals[kc][1] = f1;
                vals[kc][2] = f2; vals[kc][3] = f3;
                vals[kc][4] = f4; vals[kc][5] = f5;
                vals[kc][6] = f6; vals[kc][7] = f7;
                lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
                lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
            }
        } else {
            #pragma unroll
            for (int kc = 0; kc < 4; ++kc) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    vals[kc][e] = 0.0f;
                }
            }
        }
    };

    load_q_row(qr0, q0_valid, r0_vals);
    load_q_row(qr1, q1_valid, r1_vals);

    #pragma unroll
    for (int off = 32; off >= 1; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor(lmax, off, 64));
    }
    if (lane == 0) smem_wmax[warp_id] = lmax;
    __syncthreads();

    if (threadIdx.x == 0) {
        float gmax = fmaxf(fmaxf(smem_wmax[0], smem_wmax[1]), fmaxf(smem_wmax[2], smem_wmax[3]));
        gmax = fmaxf(gmax, 1e-6f);
        smem_qscale = gmax / 127.0f;
        smem_inv_scale = 127.0f / gmax;
    }
    __syncthreads();

    const float inv_scale = smem_inv_scale;
    const float q_scale_log2 = smem_qscale * l2s;

    auto pack_q_regs = [&](float vals[4][8], bool valid,
                           int64_t& q0, int64_t& q1, int64_t& q2, int64_t& q3) {
        if (!valid) {
            q0 = 0; q1 = 0; q2 = 0; q3 = 0;
            return;
        }
        int64_t* qarr[4] = {&q0, &q1, &q2, &q3};
        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            uint32_t pk0 = 0, pk1 = 0;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int8_t v = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vals[kc][e] * inv_scale))));
                pk0 |= (static_cast<uint32_t>(static_cast<uint8_t>(v)) << (e * 8));
            }
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int8_t v = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vals[kc][4 + e] * inv_scale))));
                pk1 |= (static_cast<uint32_t>(static_cast<uint8_t>(v)) << (e * 8));
            }
            *qarr[kc] = static_cast<int64_t>(pk0) | (static_cast<int64_t>(pk1) << 32);
        }
    };

    int64_t q0_0, q0_1, q0_2, q0_3;
    int64_t q1_0, q1_1, q1_2, q1_3;
    pack_q_regs(r0_vals, q0_valid, q0_0, q0_1, q0_2, q0_3);
    pack_q_regs(r1_vals, q1_valid, q1_0, q1_1, q1_2, q1_3);
    const float* ks_base = ks_ptr + bh * nbn;

    const bool g_hi = (lane_g >= 2);
    const bool g_odd = (lane_g & 1) != 0;
    const uint32_t sel_keep = g_hi ? (g_odd ? 0x03020706u : 0x01000504u) : (g_odd ? 0x07060302u : 0x05040100u);
    const uint32_t sel_send = g_hi ? (g_odd ? 0x01000504u : 0x03020706u) : (g_odd ? 0x05040100u : 0x07060302u);
    const uint32_t sel_lo = g_odd ? 0x02060004u : 0x06020400u;
    const uint32_t sel_hi = g_odd ? 0x03070105u : 0x07030501u;

    f32x4 o0_0={0,0,0,0}, o0_1={0,0,0,0}, o0_2={0,0,0,0}, o0_3={0,0,0,0};
    f32x4 o0_4={0,0,0,0}, o0_5={0,0,0,0}, o0_6={0,0,0,0}, o0_7={0,0,0,0};
    f32x4 o1_0={0,0,0,0}, o1_1={0,0,0,0}, o1_2={0,0,0,0}, o1_3={0,0,0,0};
    f32x4 o1_4={0,0,0,0}, o1_5={0,0,0,0}, o1_6={0,0,0,0}, o1_7={0,0,0,0};
    i32x4 pv0_0={0,0,0,0}, pv0_1={0,0,0,0}, pv0_2={0,0,0,0}, pv0_3={0,0,0,0};
    i32x4 pv0_4={0,0,0,0}, pv0_5={0,0,0,0}, pv0_6={0,0,0,0}, pv0_7={0,0,0,0};
    i32x4 pv1_0={0,0,0,0}, pv1_1={0,0,0,0}, pv1_2={0,0,0,0}, pv1_3={0,0,0,0};
    i32x4 pv1_4={0,0,0,0}, pv1_5={0,0,0,0}, pv1_6={0,0,0,0}, pv1_7={0,0,0,0};
    float m_i0 = -1e30f, l_i0 = 0.0f, m_i1 = -1e30f, l_i1 = 0.0f;

    int4 kp0, kp1, vp0, vp1;
    auto issue_pref = [&](int blk) __attribute__((always_inline)) {
        const int kv_s = blk * BLOCK_N;
        const int8_t* vt_blk = vt_bh + static_cast<int64_t>(blk) * (HEAD_DIM * BLOCK_N);
        const int lin0 = threadIdx.x, lin1 = 256 + threadIdx.x;
        const int kr0 = kv_s + (lin0 >> 3), kr1 = kv_s + (lin1 >> 3);
        kp0 = (!HAS_TAIL || kr0 < T) ? *reinterpret_cast<const int4*>(&k_base[static_cast<int64_t>(kr0) * HEAD_DIM + ((lin0 & 7) << 4)]) : int4{0,0,0,0};
        kp1 = (!HAS_TAIL || kr1 < T) ? *reinterpret_cast<const int4*>(&k_base[static_cast<int64_t>(kr1) * HEAD_DIM + ((lin1 & 7) << 4)]) : int4{0,0,0,0};
        vp0 = *reinterpret_cast<const int4*>(&vt_blk[(lin0 >> 2) * 64 + ((lin0 & 3) << 4)]);
        vp1 = *reinterpret_cast<const int4*>(&vt_blk[(lin1 >> 2) * 64 + ((lin1 & 3) << 4)]);
    };
    auto store_pref = [&]() __attribute__((always_inline)) {
        const int lin0 = threadIdx.x, lin1 = 256 + threadIdx.x;
        *reinterpret_cast<int4*>(&lds_k[(lin0 >> 3) * LDS_K_STRIDE + ((lin0 & 7) << 4)]) = kp0;
        *reinterpret_cast<int4*>(&lds_k[(lin1 >> 3) * LDS_K_STRIDE + ((lin1 & 7) << 4)]) = kp1;
        *reinterpret_cast<int4*>(&lds_vt[(lin0 >> 2) * LDS_VT_STRIDE + ((lin0 & 3) << 4)]) = vp0;
        *reinterpret_cast<int4*>(&lds_vt[(lin1 >> 2) * LDS_VT_STRIDE + ((lin1 & 3) << 4)]) = vp1;
    };

    const int tail_n = T - (nbn - 1) * BLOCK_N;
    issue_pref(0);
    store_pref();
    __syncthreads();

    for (int kj = 0; kj < nbn; ++kj) {
        const float qk_scale = q_scale_log2 * ks_base[kj];
        i32x4 s0_0={0,0,0,0}, s0_1={0,0,0,0}, s0_2={0,0,0,0}, s0_3={0,0,0,0};
        i32x4 s1_0={0,0,0,0}, s1_1={0,0,0,0}, s1_2={0,0,0,0}, s1_3={0,0,0,0};

        #pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            const int k_col = kc * 32 + lane_g * 8;
            const int64_t kf0 = *reinterpret_cast<const int64_t*>(&lds_k[(0 * 16 + lane_r) * LDS_K_STRIDE + k_col]);
            const int64_t kf1 = *reinterpret_cast<const int64_t*>(&lds_k[(1 * 16 + lane_r) * LDS_K_STRIDE + k_col]);
            const int64_t kf2 = *reinterpret_cast<const int64_t*>(&lds_k[(2 * 16 + lane_r) * LDS_K_STRIDE + k_col]);
            const int64_t kf3 = *reinterpret_cast<const int64_t*>(&lds_k[(3 * 16 + lane_r) * LDS_K_STRIDE + k_col]);
            const int64_t qa = (kc == 0) ? q0_0 : (kc == 1) ? q0_1 : (kc == 2) ? q0_2 : q0_3;
            const int64_t qb = (kc == 0) ? q1_0 : (kc == 1) ? q1_1 : (kc == 2) ? q1_2 : q1_3;
            s0_0 = mma_i8_16x16x32(qa, kf0, s0_0); s1_0 = mma_i8_16x16x32(qb, kf0, s1_0);
            s0_1 = mma_i8_16x16x32(qa, kf1, s0_1); s1_1 = mma_i8_16x16x32(qb, kf1, s1_1);
            s0_2 = mma_i8_16x16x32(qa, kf2, s0_2); s1_2 = mma_i8_16x16x32(qb, kf2, s1_2);
            s0_3 = mma_i8_16x16x32(qa, kf3, s0_3); s1_3 = mma_i8_16x16x32(qb, kf3, s1_3);
        }

        const bool has_tail = HAS_TAIL && (kj == nbn - 1 && tail_n < BLOCK_N);
        if (has_tail) {
            auto mask_s = [&](i32x4& t, int base) __attribute__((always_inline)) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    if (base + lane_g + e * 4 >= tail_n) t[e] = -0x3f000000;
                }
            };
            mask_s(s0_0, 0); mask_s(s0_1, 16); mask_s(s0_2, 32); mask_s(s0_3, 48);
            mask_s(s1_0, 0); mask_s(s1_1, 16); mask_s(s1_2, 32); mask_s(s1_3, 48);
        }

        auto vmax4 = [](i32x4 a) __attribute__((always_inline)) -> int {
            return max(max(a[0], a[1]), max(a[2], a[3]));
        };
        int m_i32_0 = max(max(vmax4(s0_0), vmax4(s0_1)), max(vmax4(s0_2), vmax4(s0_3)));
        int m_i32_1 = max(max(vmax4(s1_0), vmax4(s1_1)), max(vmax4(s1_2), vmax4(s1_3)));
        const int m0_x16 = __shfl_xor(m_i32_0, 16, 64), m1_x16 = __shfl_xor(m_i32_1, 16, 64);
        m_i32_0 = max(m_i32_0, m0_x16); m_i32_1 = max(m_i32_1, m1_x16);
        const int m0_x32 = __shfl_xor(m_i32_0, 32, 64), m1_x32 = __shfl_xor(m_i32_1, 32, 64);
        m_i32_0 = max(m_i32_0, m0_x32); m_i32_1 = max(m_i32_1, m1_x32);

        const float m_blk0 = static_cast<float>(m_i32_0) * qk_scale;
        const float m_blk1 = static_cast<float>(m_i32_1) * qk_scale;
        const bool nm0 = (m_blk0 > m_i0), nm1 = (m_blk1 > m_i1);

        if (__any(nm0)) {
            const float a0 = nm0 ? __builtin_exp2f(m_i0 - m_blk0) : 1.0f;
            m_i0 = nm0 ? m_blk0 : m_i0;
            l_i0 *= a0;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                o0_0[e] = (o0_0[e] + static_cast<float>(pv0_0[e])) * a0; pv0_0[e] = 0;
                o0_1[e] = (o0_1[e] + static_cast<float>(pv0_1[e])) * a0; pv0_1[e] = 0;
                o0_2[e] = (o0_2[e] + static_cast<float>(pv0_2[e])) * a0; pv0_2[e] = 0;
                o0_3[e] = (o0_3[e] + static_cast<float>(pv0_3[e])) * a0; pv0_3[e] = 0;
                o0_4[e] = (o0_4[e] + static_cast<float>(pv0_4[e])) * a0; pv0_4[e] = 0;
                o0_5[e] = (o0_5[e] + static_cast<float>(pv0_5[e])) * a0; pv0_5[e] = 0;
                o0_6[e] = (o0_6[e] + static_cast<float>(pv0_6[e])) * a0; pv0_6[e] = 0;
                o0_7[e] = (o0_7[e] + static_cast<float>(pv0_7[e])) * a0; pv0_7[e] = 0;
            }
        }
        if (__any(nm1)) {
            const float a1 = nm1 ? __builtin_exp2f(m_i1 - m_blk1) : 1.0f;
            m_i1 = nm1 ? m_blk1 : m_i1;
            l_i1 *= a1;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                o1_0[e] = (o1_0[e] + static_cast<float>(pv1_0[e])) * a1; pv1_0[e] = 0;
                o1_1[e] = (o1_1[e] + static_cast<float>(pv1_1[e])) * a1; pv1_1[e] = 0;
                o1_2[e] = (o1_2[e] + static_cast<float>(pv1_2[e])) * a1; pv1_2[e] = 0;
                o1_3[e] = (o1_3[e] + static_cast<float>(pv1_3[e])) * a1; pv1_3[e] = 0;
                o1_4[e] = (o1_4[e] + static_cast<float>(pv1_4[e])) * a1; pv1_4[e] = 0;
                o1_5[e] = (o1_5[e] + static_cast<float>(pv1_5[e])) * a1; pv1_5[e] = 0;
                o1_6[e] = (o1_6[e] + static_cast<float>(pv1_6[e])) * a1; pv1_6[e] = 0;
                o1_7[e] = (o1_7[e] + static_cast<float>(pv1_7[e])) * a1; pv1_7[e] = 0;
            }
        }

        const f32x2 qk_s2 = {qk_scale, qk_scale};
        const f32x2 b2_0 = {6.9772799f - m_i0, 6.9772799f - m_i0};
        const f32x2 b2_1 = {6.9772799f - m_i1, 6.9772799f - m_i1};
        f32x2 lb2_0 = {0.f, 0.f}, lb2_1 = {0.f, 0.f};

        auto quant_row = [&](i32x4& t0, i32x4& t1, int b0, const f32x2& bias2, f32x2& lb2, uint32_t& pk0, uint32_t& pk1) __attribute__((always_inline)) {
            f32x2 d0a = f32x2{static_cast<float>(t0[0]), static_cast<float>(t0[1])} * qk_s2 + bias2;
            f32x2 d0b = f32x2{static_cast<float>(t0[2]), static_cast<float>(t0[3])} * qk_s2 + bias2;
            f32x2 d1a = f32x2{static_cast<float>(t1[0]), static_cast<float>(t1[1])} * qk_s2 + bias2;
            f32x2 d1b = f32x2{static_cast<float>(t1[2]), static_cast<float>(t1[3])} * qk_s2 + bias2;
            float e0 = __builtin_exp2f(d0a[0]), e1 = __builtin_exp2f(d0a[1]);
            float e2 = __builtin_exp2f(d0b[0]), e3 = __builtin_exp2f(d0b[1]);
            float e4 = __builtin_exp2f(d1a[0]), e5 = __builtin_exp2f(d1a[1]);
            float e6 = __builtin_exp2f(d1b[0]), e7 = __builtin_exp2f(d1b[1]);
            if (has_tail) {
                if (b0 + lane_g + 0 >= tail_n) e0 = 0.0f;
                if (b0 + lane_g + 4 >= tail_n) e1 = 0.0f;
                if (b0 + lane_g + 8 >= tail_n) e2 = 0.0f;
                if (b0 + lane_g + 12 >= tail_n) e3 = 0.0f;
                if (b0 + 16 + lane_g + 0 >= tail_n) e4 = 0.0f;
                if (b0 + 16 + lane_g + 4 >= tail_n) e5 = 0.0f;
                if (b0 + 16 + lane_g + 8 >= tail_n) e6 = 0.0f;
                if (b0 + 16 + lane_g + 12 >= tail_n) e7 = 0.0f;
            }
            lb2 += f32x2{e0, e1}; lb2 += f32x2{e2, e3};
            lb2 += f32x2{e4, e5}; lb2 += f32x2{e6, e7};
            pk0 = cvt_pk_u8(e0, 0, 0); pk0 = cvt_pk_u8(e1, 1, pk0); pk0 = cvt_pk_u8(e2, 2, pk0); pk0 = cvt_pk_u8(e3, 3, pk0);
            pk1 = cvt_pk_u8(e4, 0, 0); pk1 = cvt_pk_u8(e5, 1, pk1); pk1 = cvt_pk_u8(e6, 2, pk1); pk1 = cvt_pk_u8(e7, 3, pk1);
        };
        uint32_t p0_0, p0_1, p0_2, p0_3, p1_0, p1_1, p1_2, p1_3;
        quant_row(s0_0, s0_1, 0,  b2_0, lb2_0, p0_0, p0_1);
        quant_row(s0_2, s0_3, 32, b2_0, lb2_0, p0_2, p0_3);
        quant_row(s1_0, s1_1, 0,  b2_1, lb2_1, p1_0, p1_1);
        quant_row(s1_2, s1_3, 32, b2_1, lb2_1, p1_2, p1_3);

        uint32_t ms0 = g_hi ? p0_1 : p0_0, ms1 = g_hi ? p0_3 : p0_2;
        uint32_t ms2 = g_hi ? p1_1 : p1_0, ms3 = g_hi ? p1_3 : p1_2;
        uint32_t f32_0 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(g_hi ? p0_0 : p0_1), 32, 64));
        uint32_t f32_1 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(g_hi ? p0_2 : p0_3), 32, 64));
        uint32_t f32_2 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(g_hi ? p1_0 : p1_1), 32, 64));
        uint32_t f32_3 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(g_hi ? p1_2 : p1_3), 32, 64));
        uint32_t kp_0 = __builtin_amdgcn_perm(f32_0, ms0, sel_keep), sp_0 = __builtin_amdgcn_perm(f32_0, ms0, sel_send);
        uint32_t kp_1 = __builtin_amdgcn_perm(f32_1, ms1, sel_keep), sp_1 = __builtin_amdgcn_perm(f32_1, ms1, sel_send);
        uint32_t kp_2 = __builtin_amdgcn_perm(f32_2, ms2, sel_keep), sp_2 = __builtin_amdgcn_perm(f32_2, ms2, sel_send);
        uint32_t kp_3 = __builtin_amdgcn_perm(f32_3, ms3, sel_keep), sp_3 = __builtin_amdgcn_perm(f32_3, ms3, sel_send);
        uint32_t f16_0 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(sp_0), 16, 64));
        uint32_t f16_1 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(sp_1), 16, 64));
        uint32_t f16_2 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(sp_2), 16, 64));
        uint32_t f16_3 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(sp_3), 16, 64));
        if (kj + 1 < nbn) issue_pref(kj + 1);
        int64_t pf0_0 = static_cast<int64_t>(__builtin_amdgcn_perm(f16_0, kp_0, sel_lo)) | (static_cast<int64_t>(__builtin_amdgcn_perm(f16_0, kp_0, sel_hi)) << 32);
        int64_t pf0_1 = static_cast<int64_t>(__builtin_amdgcn_perm(f16_1, kp_1, sel_lo)) | (static_cast<int64_t>(__builtin_amdgcn_perm(f16_1, kp_1, sel_hi)) << 32);
        int64_t pf1_0 = static_cast<int64_t>(__builtin_amdgcn_perm(f16_2, kp_2, sel_lo)) | (static_cast<int64_t>(__builtin_amdgcn_perm(f16_2, kp_2, sel_hi)) << 32);
        int64_t pf1_1 = static_cast<int64_t>(__builtin_amdgcn_perm(f16_3, kp_3, sel_lo)) | (static_cast<int64_t>(__builtin_amdgcn_perm(f16_3, kp_3, sel_hi)) << 32);

        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int nc = np * 32 + lane_g * 8;
            const int64_t pa = (np == 0) ? pf0_0 : pf0_1;
            const int64_t pb = (np == 0) ? pf1_0 : pf1_1;
            const int64_t v0 = *reinterpret_cast<const int64_t*>(&lds_vt[(0 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v1 = *reinterpret_cast<const int64_t*>(&lds_vt[(1 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v2 = *reinterpret_cast<const int64_t*>(&lds_vt[(2 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v3 = *reinterpret_cast<const int64_t*>(&lds_vt[(3 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            pv0_0 = mma_i8_16x16x32(pa, v0, pv0_0); pv1_0 = mma_i8_16x16x32(pb, v0, pv1_0);
            pv0_1 = mma_i8_16x16x32(pa, v1, pv0_1); pv1_1 = mma_i8_16x16x32(pb, v1, pv1_1);
            pv0_2 = mma_i8_16x16x32(pa, v2, pv0_2); pv1_2 = mma_i8_16x16x32(pb, v2, pv1_2);
            pv0_3 = mma_i8_16x16x32(pa, v3, pv0_3); pv1_3 = mma_i8_16x16x32(pb, v3, pv1_3);
            const int64_t v4 = *reinterpret_cast<const int64_t*>(&lds_vt[(4 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v5 = *reinterpret_cast<const int64_t*>(&lds_vt[(5 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v6 = *reinterpret_cast<const int64_t*>(&lds_vt[(6 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            const int64_t v7 = *reinterpret_cast<const int64_t*>(&lds_vt[(7 * 16 + lane_r) * LDS_VT_STRIDE + nc]);
            pv0_4 = mma_i8_16x16x32(pa, v4, pv0_4); pv1_4 = mma_i8_16x16x32(pb, v4, pv1_4);
            pv0_5 = mma_i8_16x16x32(pa, v5, pv0_5); pv1_5 = mma_i8_16x16x32(pb, v5, pv1_5);
            pv0_6 = mma_i8_16x16x32(pa, v6, pv0_6); pv1_6 = mma_i8_16x16x32(pb, v6, pv1_6);
            pv0_7 = mma_i8_16x16x32(pa, v7, pv0_7); pv1_7 = mma_i8_16x16x32(pb, v7, pv1_7);
        }

        float lb0 = lb2_0[0] + lb2_0[1], lb1 = lb2_1[0] + lb2_1[1];
        lb0 += __shfl_xor(lb0, 16, 64); lb0 += __shfl_xor(lb0, 32, 64);
        lb1 += __shfl_xor(lb1, 16, 64); lb1 += __shfl_xor(lb1, 32, 64);
        l_i0 += lb0;
        l_i1 += lb1;
        if (kj + 1 < nbn) {
            __syncthreads();
            store_pref();
            __syncthreads();
        }
    }

    const float* vs_bh = vs_ptr + bh * HEAD_DIM;
    const float* vm_bh = vmean_ptr + bh * HEAD_DIM;
    auto store_o = [&](int qr, float inv_l,
                       f32x4& x0, f32x4& x1, f32x4& x2, f32x4& x3, f32x4& x4, f32x4& x5, f32x4& x6, f32x4& x7,
                       i32x4& p0, i32x4& p1, i32x4& p2, i32x4& p3, i32x4& p4, i32x4& p5, i32x4& p6, i32x4& p7) __attribute__((always_inline)) {
        f32x4* oarr[8] = {&x0, &x1, &x2, &x3, &x4, &x5, &x6, &x7};
        i32x4* parr[8] = {&p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7};
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d = dt * 16 + lane_g;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int dc = d + e * 4;
                const float val = ((*oarr[dt])[e] + static_cast<float>((*parr[dt])[e])) * inv_l * vs_bh[dc] + vm_bh[dc];
                o_base[qr * so_t + dc] = f32_to_io<T_IO>(val);
            }
        }
    };
    if (q0_valid) store_o(qr0, 1.0f / fmaxf(l_i0, 1e-30f), o0_0, o0_1, o0_2, o0_3, o0_4, o0_5, o0_6, o0_7, pv0_0, pv0_1, pv0_2, pv0_3, pv0_4, pv0_5, pv0_6, pv0_7);
    if (q1_valid) store_o(qr1, 1.0f / fmaxf(l_i1, 1e-30f), o1_0, o1_1, o1_2, o1_3, o1_4, o1_5, o1_6, o1_7, pv1_0, pv1_1, pv1_2, pv1_3, pv1_4, pv1_5, pv1_6, pv1_7);
}




template <typename T_IO>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
quantize_kv_impl(const torch::Tensor& k, const torch::Tensor& v, bool is_bhsd) {
    const int B = k.size(0);
    const int T = is_bhsd ? k.size(2) : k.size(1);
    const int H = is_bhsd ? k.size(1) : k.size(2);
    const int nbn = (T + BLOCK_N - 1) / BLOCK_N;
    const int split_t = std::min(32, std::max(1, (T + 511) / 512));

    auto k_i8 = torch::empty({B * H, T, HEAD_DIM}, k.options().dtype(torch::kInt8));
    auto vt_i8 = torch::empty({B * H, nbn, HEAD_DIM, BLOCK_N}, v.options().dtype(torch::kInt8));
    auto ks = torch::empty({B * H, nbn}, k.options().dtype(torch::kFloat32));
    auto vs = torch::empty({B * H, HEAD_DIM}, v.options().dtype(torch::kFloat32));
    auto vmean = torch::empty({B * H, HEAD_DIM}, v.options().dtype(torch::kFloat32));
    auto kmean = torch::empty({B * H, HEAD_DIM}, k.options().dtype(torch::kFloat32));
    auto part = torch::empty({B * H, split_t, 4, HEAD_DIM}, v.options().dtype(torch::kFloat32));

    const int64_t sk_b = k.stride(0), sk_t = is_bhsd ? k.stride(2) : k.stride(1), sk_h = is_bhsd ? k.stride(1) : k.stride(2);
    const int64_t sv_b = v.stride(0), sv_t = is_bhsd ? v.stride(2) : v.stride(1), sv_h = is_bhsd ? v.stride(1) : v.stride(2);

    auto stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(
        (kv_stats_stage1_kernel<T_IO>), dim3(B * H, split_t), dim3(256), 0, stream,
        reinterpret_cast<const T_IO*>(k.data_ptr()),
        reinterpret_cast<const T_IO*>(v.data_ptr()),
        part.data_ptr<float>(), T, H, split_t,
        sk_b, sk_t, sk_h, sv_b, sv_t, sv_h);
    hipLaunchKernelGGL(
        kv_stats_stage2_kernel, dim3(B * H), dim3(128), 0, stream,
        part.data_ptr<float>(), kmean.data_ptr<float>(), vmean.data_ptr<float>(), vs.data_ptr<float>(),
        T, split_t);
    hipLaunchKernelGGL(
        (quantize_qk_warp_kernel<T_IO, BLOCK_N, true>), dim3(nbn, B * H), dim3(512), 0, stream,
        reinterpret_cast<const T_IO*>(k.data_ptr()), kmean.data_ptr<float>(),
        k_i8.data_ptr<int8_t>(), ks.data_ptr<float>(), T, H, nbn, sk_b, sk_t, sk_h);
    hipLaunchKernelGGL(
        (quantize_v_warp_tiled_kernel<T_IO>), dim3(nbn, B * H), dim3(512), 0, stream,
        reinterpret_cast<const T_IO*>(v.data_ptr()), vmean.data_ptr<float>(), vs.data_ptr<float>(),
        vt_i8.data_ptr<int8_t>(), T, H, nbn, sv_b, sv_t, sv_h);

    return {k_i8, vt_i8, ks, vs, vmean};
}

template <typename T_IO>
torch::Tensor launch_fused_q_attn(
    const torch::Tensor& q, const torch::Tensor& k_i8, const torch::Tensor& vt_i8,
    const torch::Tensor& ks, const torch::Tensor& vs, const torch::Tensor& vmean,
    int B, int T, int H, double scale, bool is_bhsd, const torch::TensorOptions& out_opts)
{
    const int nbm = (T + BLOCK_M - 1) / BLOCK_M;
    const int nbn = (T + BLOCK_N - 1) / BLOCK_N;
    const float l2s = static_cast<float>(scale * 1.4426950408889634);
    auto out = is_bhsd
        ? torch::empty({B, H, T, HEAD_DIM}, out_opts)
        : torch::empty({B, T, H, HEAD_DIM}, out_opts);

    const int64_t sq_b = q.stride(0);
    const int64_t sq_t = is_bhsd ? q.stride(2) : q.stride(1);
    const int64_t sq_h = is_bhsd ? q.stride(1) : q.stride(2);
    const int64_t so_b = out.stride(0);
    const int64_t so_t = is_bhsd ? out.stride(2) : out.stride(1);
    const int64_t so_h = is_bhsd ? out.stride(1) : out.stride(2);

    auto stream = c10::hip::getCurrentHIPStream().stream();
    if ((T & 127) == 0) {
        hipLaunchKernelGGL(
            (int8_flash_attn_fused_q_kernel<T_IO, false>), dim3(nbm, B * H), dim3(256), 0, stream,
            reinterpret_cast<const T_IO*>(q.data_ptr()),
            k_i8.data_ptr<int8_t>(), vt_i8.data_ptr<int8_t>(),
            ks.data_ptr<float>(), vs.data_ptr<float>(), vmean.data_ptr<float>(),
            reinterpret_cast<T_IO*>(out.data_ptr()),
            T, H, nbm, nbn, l2s, sq_b, sq_t, sq_h, so_b, so_t, so_h);
    } else {
        hipLaunchKernelGGL(
            (int8_flash_attn_fused_q_kernel<T_IO, true>), dim3(nbm, B * H), dim3(256), 0, stream,
            reinterpret_cast<const T_IO*>(q.data_ptr()),
            k_i8.data_ptr<int8_t>(), vt_i8.data_ptr<int8_t>(),
            ks.data_ptr<float>(), vs.data_ptr<float>(), vmean.data_ptr<float>(),
            reinterpret_cast<T_IO*>(out.data_ptr()),
            T, H, nbm, nbn, l2s, sq_b, sq_t, sq_h, so_b, so_t, so_h);
    }
    return out;
}

std::vector<torch::Tensor> quantize_kv(torch::Tensor k, torch::Tensor v, bool is_bhsd = false) {
    TORCH_CHECK(k.is_cuda() && v.is_cuda(), "quantize_kv expects CUDA/HIP tensors");
    TORCH_CHECK(k.dim() == 4 && v.dim() == 4, "quantize_kv expects 4D tensors");
    TORCH_CHECK(k.size(3) == HEAD_DIM && v.size(3) == HEAD_DIM, "head_dim must be 128");
    TORCH_CHECK(k.dtype() == v.dtype(), "k, v dtypes must match");

    auto kc = (k.stride(-1) == 1) ? k : k.contiguous();
    auto vc = (v.stride(-1) == 1) ? v : v.contiguous();

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> res;
    if (kc.dtype() == torch::kBFloat16) {
        res = quantize_kv_impl<__hip_bfloat16>(kc, vc, is_bhsd);
    } else if (kc.dtype() == torch::kHalf) {
        res = quantize_kv_impl<__half>(kc, vc, is_bhsd);
    } else {
        TORCH_CHECK(false, "quantize_kv only supports bfloat16 and float16");
    }
    return {
        std::get<0>(res), std::get<1>(res), std::get<2>(res),
        std::get<3>(res), std::get<4>(res)
    };
}

template <typename T_IO>
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
quantize_qkv_impl(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, bool is_bhsd) {
    const int B = q.size(0);
    const int T = is_bhsd ? q.size(2) : q.size(1);
    const int H = is_bhsd ? q.size(1) : q.size(2);
    const int nbm = (T + BLOCK_M - 1) / BLOCK_M;
    const int nbn = (T + BLOCK_N - 1) / BLOCK_N;
    const int split_t = std::min(32, std::max(1, (T + 511) / 512));

    auto q_i8 = torch::empty({B * H, T, HEAD_DIM}, q.options().dtype(torch::kInt8));
    auto k_i8 = torch::empty({B * H, T, HEAD_DIM}, k.options().dtype(torch::kInt8));
    auto vt_i8 = torch::empty({B * H, nbn, HEAD_DIM, BLOCK_N}, v.options().dtype(torch::kInt8));
    auto qs = torch::empty({B * H, nbm}, q.options().dtype(torch::kFloat32));
    auto ks = torch::empty({B * H, nbn}, k.options().dtype(torch::kFloat32));
    auto vs = torch::empty({B * H, HEAD_DIM}, v.options().dtype(torch::kFloat32));
    auto vmean = torch::empty({B * H, HEAD_DIM}, v.options().dtype(torch::kFloat32));
    auto kmean = torch::empty({B * H, HEAD_DIM}, k.options().dtype(torch::kFloat32));
    auto part = torch::empty({B * H, split_t, 4, HEAD_DIM}, v.options().dtype(torch::kFloat32));

    const int64_t sq_b = q.stride(0), sq_t = is_bhsd ? q.stride(2) : q.stride(1), sq_h = is_bhsd ? q.stride(1) : q.stride(2);
    const int64_t sk_b = k.stride(0), sk_t = is_bhsd ? k.stride(2) : k.stride(1), sk_h = is_bhsd ? k.stride(1) : k.stride(2);
    const int64_t sv_b = v.stride(0), sv_t = is_bhsd ? v.stride(2) : v.stride(1), sv_h = is_bhsd ? v.stride(1) : v.stride(2);

    auto stream = c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(
        (kv_stats_stage1_kernel<T_IO>), dim3(B * H, split_t), dim3(256), 0, stream,
        reinterpret_cast<const T_IO*>(k.data_ptr()),
        reinterpret_cast<const T_IO*>(v.data_ptr()),
        part.data_ptr<float>(), T, H, split_t,
        sk_b, sk_t, sk_h, sv_b, sv_t, sv_h);
    hipLaunchKernelGGL(
        kv_stats_stage2_kernel, dim3(B * H), dim3(128), 0, stream,
        part.data_ptr<float>(), kmean.data_ptr<float>(), vmean.data_ptr<float>(), vs.data_ptr<float>(),
        T, split_t);
    hipLaunchKernelGGL(
        (quantize_qk_warp_kernel<T_IO, BLOCK_M, false>), dim3(nbm, B * H), dim3(512), 0, stream,
        reinterpret_cast<const T_IO*>(q.data_ptr()), nullptr,
        q_i8.data_ptr<int8_t>(), qs.data_ptr<float>(), T, H, nbm, sq_b, sq_t, sq_h);
    hipLaunchKernelGGL(
        (quantize_qk_warp_kernel<T_IO, BLOCK_N, true>), dim3(nbn, B * H), dim3(512), 0, stream,
        reinterpret_cast<const T_IO*>(k.data_ptr()), kmean.data_ptr<float>(),
        k_i8.data_ptr<int8_t>(), ks.data_ptr<float>(), T, H, nbn, sk_b, sk_t, sk_h);
    hipLaunchKernelGGL(
        (quantize_v_warp_tiled_kernel<T_IO>), dim3(nbn, B * H), dim3(512), 0, stream,
        reinterpret_cast<const T_IO*>(v.data_ptr()), vmean.data_ptr<float>(), vs.data_ptr<float>(),
        vt_i8.data_ptr<int8_t>(), T, H, nbn, sv_b, sv_t, sv_h);

    return {q_i8, k_i8, vt_i8, qs, ks, vs, vmean};
}

template <typename T_IO>
torch::Tensor launch_v5_attn(
    const torch::Tensor& q_i8, const torch::Tensor& k_i8, const torch::Tensor& vt_i8,
    const torch::Tensor& qs, const torch::Tensor& ks, const torch::Tensor& vs, const torch::Tensor& vmean,
    int B, int T, int H, double scale, bool is_bhsd, const torch::TensorOptions& out_opts)
{
    const int nbm = (T + BLOCK_M - 1) / BLOCK_M;
    const int nbn = (T + BLOCK_N - 1) / BLOCK_N;
    const float l2s = static_cast<float>(scale * 1.4426950408889634);
    auto out = is_bhsd
        ? torch::empty({B, H, T, HEAD_DIM}, out_opts)
        : torch::empty({B, T, H, HEAD_DIM}, out_opts);
    const int64_t so_b = out.stride(0);
    const int64_t so_t = is_bhsd ? out.stride(2) : out.stride(1);
    const int64_t so_h = is_bhsd ? out.stride(1) : out.stride(2);
    auto stream = c10::hip::getCurrentHIPStream().stream();

    if ((T & 127) == 0) {
        hipLaunchKernelGGL(
            (int8_flash_attn_kernel<T_IO, false>), dim3(nbm, B * H), dim3(256), 0, stream,
            q_i8.data_ptr<int8_t>(), k_i8.data_ptr<int8_t>(), vt_i8.data_ptr<int8_t>(),
            qs.data_ptr<float>(), ks.data_ptr<float>(), vs.data_ptr<float>(), vmean.data_ptr<float>(),
            reinterpret_cast<T_IO*>(out.data_ptr()),
            T, H, nbm, nbn, l2s, so_b, so_t, so_h);
    } else {
        hipLaunchKernelGGL(
            (int8_flash_attn_kernel<T_IO, true>), dim3(nbm, B * H), dim3(256), 0, stream,
            q_i8.data_ptr<int8_t>(), k_i8.data_ptr<int8_t>(), vt_i8.data_ptr<int8_t>(),
            qs.data_ptr<float>(), ks.data_ptr<float>(), vs.data_ptr<float>(), vmean.data_ptr<float>(),
            reinterpret_cast<T_IO*>(out.data_ptr()),
            T, H, nbm, nbn, l2s, so_b, so_t, so_h);
    }
    return out;
}

std::vector<torch::Tensor> quantize_qkv(torch::Tensor q, torch::Tensor k, torch::Tensor v, bool is_bhsd = false) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "quantize_qkv expects CUDA/HIP tensors");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "quantize_qkv expects 4D tensors");
    TORCH_CHECK(q.size(3) == HEAD_DIM && k.size(3) == HEAD_DIM && v.size(3) == HEAD_DIM, "head_dim must be 128");
    TORCH_CHECK(q.dtype() == k.dtype() && q.dtype() == v.dtype(), "q, k, v dtypes must match");

    auto qc = (q.stride(-1) == 1) ? q : q.contiguous();
    auto kc = (k.stride(-1) == 1) ? k : k.contiguous();
    auto vc = (v.stride(-1) == 1) ? v : v.contiguous();

    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> res;
    if (qc.dtype() == torch::kBFloat16) {
        res = quantize_qkv_impl<__hip_bfloat16>(qc, kc, vc, is_bhsd);
    } else if (qc.dtype() == torch::kHalf) {
        res = quantize_qkv_impl<__half>(qc, kc, vc, is_bhsd);
    } else {
        TORCH_CHECK(false, "quantize_qkv only supports bfloat16 and float16");
    }
    return {
        std::get<0>(res), std::get<1>(res), std::get<2>(res),
        std::get<3>(res), std::get<4>(res), std::get<5>(res), std::get<6>(res)
    };
}

torch::Tensor int8_attn_forward(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    double scale = 0.0, bool is_bhsd = false)
{
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "int8_attn_forward expects CUDA/HIP tensors");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "int8_attn_forward expects 4D tensors");
    TORCH_CHECK(q.size(3) == HEAD_DIM && k.size(3) == HEAD_DIM && v.size(3) == HEAD_DIM, "head_dim must be 128");
    TORCH_CHECK(q.dtype() == k.dtype() && q.dtype() == v.dtype(), "q, k, v dtypes must match");

    const int B = q.size(0);
    const int T = is_bhsd ? q.size(2) : q.size(1);
    const int H = is_bhsd ? q.size(1) : q.size(2);
    const double sm_scale = (scale > 0.0) ? scale : (1.0 / std::sqrt(static_cast<double>(HEAD_DIM)));

    auto qc = (q.stride(-1) == 1) ? q : q.contiguous();
    auto kc = (k.stride(-1) == 1) ? k : k.contiguous();
    auto vc = (v.stride(-1) == 1) ? v : v.contiguous();

    if (qc.dtype() == torch::kBFloat16) {
        auto [k_i8, vt_i8, ks, vs, vmean] = quantize_kv_impl<__hip_bfloat16>(kc, vc, is_bhsd);
        return launch_fused_q_attn<__hip_bfloat16>(qc, k_i8, vt_i8, ks, vs, vmean, B, T, H, sm_scale, is_bhsd, qc.options());
    } else if (qc.dtype() == torch::kHalf) {
        auto [k_i8, vt_i8, ks, vs, vmean] = quantize_kv_impl<__half>(kc, vc, is_bhsd);
        return launch_fused_q_attn<__half>(qc, k_i8, vt_i8, ks, vs, vmean, B, T, H, sm_scale, is_bhsd, qc.options());
    } else {
        TORCH_CHECK(false, "int8_attn_forward only supports bfloat16 and float16");
    }
}

torch::Tensor int8_attn_quantized_forward(
    torch::Tensor q_i8, torch::Tensor k_i8, torch::Tensor vt_i8,
    torch::Tensor qs, torch::Tensor ks, torch::Tensor vs, torch::Tensor vmean,
    int B, int T, int H, double scale = 0.0, bool is_bhsd = false, bool out_fp16 = false)
{
    const double sm_scale = (scale > 0.0) ? scale : (1.0 / std::sqrt(static_cast<double>(HEAD_DIM)));
    if (out_fp16) {
        return launch_v5_attn<__half>(q_i8, k_i8, vt_i8, qs, ks, vs, vmean, B, T, H, sm_scale, is_bhsd, q_i8.options().dtype(torch::kHalf));
    }
    return launch_v5_attn<__hip_bfloat16>(q_i8, k_i8, vt_i8, qs, ks, vs, vmean, B, T, H, sm_scale, is_bhsd, q_i8.options().dtype(torch::kBFloat16));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
        m.def("quantize_kv", &quantize_kv, "Quantize K (K-smoothed per-block) and V (centered per-channel tiled) to int8",
          py::arg("k"), py::arg("v"), py::arg("is_bhsd") = false);
    m.def("quantize_qkv", &quantize_qkv, "Quantize Q, K (K-smoothed per-block) and V (centered per-channel tiled) to int8",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("is_bhsd") = false);
    m.def("int8_attn_forward", &int8_attn_forward, "End-to-end INT8 FlashAttention forward (bf16/fp16)",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("scale") = 0.0, py::arg("is_bhsd") = false);
    m.def("int8_attn_quantized_forward", &int8_attn_quantized_forward, "Pre-quantized INT8 FlashAttention forward",
          py::arg("q_i8"), py::arg("k_i8"), py::arg("vt_i8"),
          py::arg("qs"), py::arg("ks"), py::arg("vs"), py::arg("vmean"),
          py::arg("B"), py::arg("T"), py::arg("H"),
          py::arg("scale") = 0.0, py::arg("is_bhsd") = false, py::arg("out_fp16") = false);
}
