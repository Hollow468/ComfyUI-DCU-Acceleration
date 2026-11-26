#include "rms_rope.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <c10/hip/HIPStream.h>

namespace dcu_rms_rope {

// 类型转换适配层
__device__ __forceinline__ float to_float(hip_bfloat16 val) { return float(val); }
__device__ __forceinline__ float to_float(__half val) { return __half2float(val); }
__device__ __forceinline__ float to_float(float val) { return val; }

__device__ __forceinline__ hip_bfloat16 from_float(float val, hip_bfloat16*) { return hip_bfloat16(val); }
__device__ __forceinline__ __half from_float(float val, __half*) { return __float2half(val); }
__device__ __forceinline__ float from_float(float val, float*) { return val; }

// Wave64 Shuffle 规约：利用 gfx936 Wave64 原生指令在 6 步内完成 64 线程规约，0 LDS 开销
__device__ __forceinline__ float wave64_allreduce_sum(float val) {
    #pragma unroll
    for (int mask = 32; mask > 0; mask >>= 1) {
        val += __shfl_xor(val, mask, 64);
    }
    return val;
}

template <typename T_DATA, typename T_FREQ, int ROT_DIM, bool CONTIGUOUS_D>
__global__ void __launch_bounds__(256, 4) wave64_rms_rope_kernel(
    const T_DATA* __restrict__ q_ptr,
    const T_DATA* __restrict__ k_ptr,
    const T_FREQ* __restrict__ freqs_ptr,
    const T_DATA* __restrict__ q_scale_ptr,
    const T_DATA* __restrict__ k_scale_ptr,
    T_DATA* __restrict__ q_out_ptr,
    T_DATA* __restrict__ k_out_ptr,
    RMSHeadParams params,
    int total_heads
) {
    // 每一个 Wave64（64 线程）负责 1 个 (token, head) 的完整 128 维 RMSNorm + RoPE
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int wave_id = global_tid >> 6;      // wave_id = global_tid / 64
    int lane = threadIdx.x & 63;        // lane = threadIdx.x % 64

    if (wave_id >= total_heads) return;

    int total_heads_per_token = params.q_heads + params.k_heads;
    int head_slot = wave_id % total_heads_per_token;
    int bs = wave_id / total_heads_per_token;
    int s = bs % params.seq_len;
    int b = bs / params.seq_len;

    bool is_k = (head_slot >= params.q_heads);
    int h = is_k ? (head_slot - params.q_heads) : head_slot;

    // 定位输入输出首地址
    const T_DATA* x_head;
    T_DATA* out_head;
    const T_DATA* s_ptr;
    int64_t stride_xd, stride_od;

    if (!is_k) {
        x_head = q_ptr + b * params.stride_qb + s * params.stride_qs + h * params.stride_qh;
        out_head = q_out_ptr + b * params.stride_qob + s * params.stride_qos + h * params.stride_qoh;
        s_ptr = q_scale_ptr;
        stride_xd = params.stride_qd;
        stride_od = params.stride_qod;
    } else {
        x_head = k_ptr + b * params.stride_kb + s * params.stride_ks + h * params.stride_kh;
        out_head = k_out_ptr + b * params.stride_kob + s * params.stride_kos + h * params.stride_koh;
        s_ptr = k_scale_ptr;
        stride_xd = params.stride_kd;
        stride_od = params.stride_kod;
    }

    // 定位 freqs 首地址
    int fb = (params.freqs_batch == 1) ? 0 : b;
    int fs = (params.freqs_seq == 1) ? 0 : s;
    const T_FREQ* f_base = freqs_ptr + fb * params.stride_fb + fs * params.stride_fs;

    // 元素索引映射（64 线程单射覆盖 128 维）：
    // 前 half_rot 个线程配对加载 (lane, lane + half_rot)
    // 后 tail 个线程配对加载尾部未旋转维度
    int half_rot = (ROT_DIM > 0) ? (ROT_DIM >> 1) : (params.rot_dim >> 1);
    int actual_rot = (ROT_DIM > 0) ? ROT_DIM : params.rot_dim;

    int e0, e1;
    if (lane < half_rot) {
        e0 = lane;
        e1 = lane + half_rot;
    } else {
        int k = lane - half_rot;
        e0 = actual_rot + k;
        e1 = actual_rot + (64 - half_rot) + k;
    }

    // 全局显存加载
    float x0, x1;
    if (CONTIGUOUS_D) {
        x0 = to_float(x_head[e0]);
        x1 = to_float(x_head[e1]);
    } else {
        x0 = to_float(x_head[e0 * stride_xd]);
        x1 = to_float(x_head[e1 * stride_xd]);
    }

    // 局部平方和 -> Wave64 波内原生 Shuffle 规约（0 LDS, 0 栅障）
    float sum_sq = wave64_allreduce_sum(x0 * x0 + x1 * x1);
    float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + params.epsilon);

    // 加载 Scale 并归一化缩放
    float s0 = to_float(s_ptr[e0]);
    float s1 = to_float(s_ptr[e1]);
    x0 = x0 * inv_rms * s0;
    x1 = x1 * inv_rms * s1;

    // 执行 RoPE 旋转
    float out0 = x0;
    float out1 = x1;
    if (lane < half_rot) {
        const T_FREQ* f_lane = f_base + lane * params.stride_fd;
        float f00 = to_float(f_lane[0]);
        float f01 = to_float(f_lane[params.stride_fp]);
        float f10 = to_float(f_lane[params.stride_fr]);
        float f11 = to_float(f_lane[params.stride_fr + params.stride_fp]);

        out0 = f00 * x0 + f01 * x1;
        out1 = f10 * x0 + f11 * x1;
    }

    // 写回全局显存（支持原地写回）
    if (CONTIGUOUS_D) {
        out_head[e0] = from_float(out0, (T_DATA*)nullptr);
        out_head[e1] = from_float(out1, (T_DATA*)nullptr);
    } else {
        out_head[e0 * stride_od] = from_float(out0, (T_DATA*)nullptr);
        out_head[e1 * stride_od] = from_float(out1, (T_DATA*)nullptr);
    }
}

template <typename T_DATA, typename T_FREQ>
void dispatch_rot_and_stride(
    const T_DATA* q_ptr,
    const T_DATA* k_ptr,
    const T_FREQ* freqs_ptr,
    const T_DATA* q_scale_ptr,
    const T_DATA* k_scale_ptr,
    T_DATA* q_out_ptr,
    T_DATA* k_out_ptr,
    const RMSHeadParams& params,
    int total_heads,
    hipStream_t stream
) {
    bool contiguous_d = (params.stride_qd == 1 && params.stride_kd == 1 &&
                         params.stride_qod == 1 && params.stride_kod == 1);

    int total_threads = total_heads * 64;
    dim3 block(256);
    dim3 grid((total_threads + 255) / 256);

    if (params.rot_dim == 96) {
        if (contiguous_d) {
            wave64_rms_rope_kernel<T_DATA, T_FREQ, 96, true><<<grid, block, 0, stream>>>(
                q_ptr, k_ptr, freqs_ptr, q_scale_ptr, k_scale_ptr, q_out_ptr, k_out_ptr, params, total_heads
            );
        } else {
            wave64_rms_rope_kernel<T_DATA, T_FREQ, 96, false><<<grid, block, 0, stream>>>(
                q_ptr, k_ptr, freqs_ptr, q_scale_ptr, k_scale_ptr, q_out_ptr, k_out_ptr, params, total_heads
            );
        }
    } else if (params.rot_dim == 128) {
        if (contiguous_d) {
            wave64_rms_rope_kernel<T_DATA, T_FREQ, 128, true><<<grid, block, 0, stream>>>(
                q_ptr, k_ptr, freqs_ptr, q_scale_ptr, k_scale_ptr, q_out_ptr, k_out_ptr, params, total_heads
            );
        } else {
            wave64_rms_rope_kernel<T_DATA, T_FREQ, 128, false><<<grid, block, 0, stream>>>(
                q_ptr, k_ptr, freqs_ptr, q_scale_ptr, k_scale_ptr, q_out_ptr, k_out_ptr, params, total_heads
            );
        }
    } else {
        if (contiguous_d) {
            wave64_rms_rope_kernel<T_DATA, T_FREQ, 0, true><<<grid, block, 0, stream>>>(
                q_ptr, k_ptr, freqs_ptr, q_scale_ptr, k_scale_ptr, q_out_ptr, k_out_ptr, params, total_heads
            );
        } else {
            wave64_rms_rope_kernel<T_DATA, T_FREQ, 0, false><<<grid, block, 0, stream>>>(
                q_ptr, k_ptr, freqs_ptr, q_scale_ptr, k_scale_ptr, q_out_ptr, k_out_ptr, params, total_heads
            );
        }
    }
}

void launch_rms_rope_kernel(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& freqs_cis,
    const torch::Tensor& q_scale,
    const torch::Tensor& k_scale,
    torch::Tensor& q_out,
    torch::Tensor& k_out,
    float epsilon,
    int rot_dim,
    bool bnhd
) {
    RMSHeadParams params;
    params.batch = q.size(0);
    params.head_dim = q.size(3);
    params.rot_dim = rot_dim ? rot_dim : params.head_dim;
    params.epsilon = epsilon;

    if (bnhd) {
        params.seq_len = q.size(1);
        params.q_heads = q.size(2);
        params.k_heads = k.size(2);
        params.stride_qb = q.stride(0);
        params.stride_qs = q.stride(1);
        params.stride_qh = q.stride(2);
        params.stride_qd = q.stride(3);

        params.stride_kb = k.stride(0);
        params.stride_ks = k.stride(1);
        params.stride_kh = k.stride(2);
        params.stride_kd = k.stride(3);

        params.stride_qob = q_out.stride(0);
        params.stride_qos = q_out.stride(1);
        params.stride_qoh = q_out.stride(2);
        params.stride_qod = q_out.stride(3);

        params.stride_kob = k_out.stride(0);
        params.stride_kos = k_out.stride(1);
        params.stride_koh = k_out.stride(2);
        params.stride_kod = k_out.stride(3);

        params.stride_fs = freqs_cis.stride(1);
        params.freqs_seq = freqs_cis.size(1);
    } else {
        params.q_heads = q.size(1);
        params.seq_len = q.size(2);
        params.k_heads = k.size(1);
        params.stride_qb = q.stride(0);
        params.stride_qh = q.stride(1);
        params.stride_qs = q.stride(2);
        params.stride_qd = q.stride(3);

        params.stride_kb = k.stride(0);
        params.stride_kh = k.stride(1);
        params.stride_ks = k.stride(2);
        params.stride_kd = k.stride(3);

        params.stride_qob = q_out.stride(0);
        params.stride_qoh = q_out.stride(1);
        params.stride_qos = q_out.stride(2);
        params.stride_qod = q_out.stride(3);

        params.stride_kob = k_out.stride(0);
        params.stride_koh = k_out.stride(1);
        params.stride_kos = k_out.stride(2);
        params.stride_kod = k_out.stride(3);

        params.stride_fs = freqs_cis.stride(2);
        params.freqs_seq = freqs_cis.size(2);
    }

    params.freqs_batch = freqs_cis.size(0);
    params.stride_fb = freqs_cis.stride(0);
    params.stride_fd = freqs_cis.stride(3);
    params.stride_fr = freqs_cis.stride(4);
    params.stride_fp = freqs_cis.stride(5);

    int total_heads = params.batch * params.seq_len * (params.q_heads + params.k_heads);
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

    if (q.scalar_type() == at::ScalarType::BFloat16) {
        if (freqs_cis.scalar_type() == at::ScalarType::BFloat16) {
            dispatch_rot_and_stride<hip_bfloat16, hip_bfloat16>(
                reinterpret_cast<const hip_bfloat16*>(q.data_ptr()),
                reinterpret_cast<const hip_bfloat16*>(k.data_ptr()),
                reinterpret_cast<const hip_bfloat16*>(freqs_cis.data_ptr()),
                reinterpret_cast<const hip_bfloat16*>(q_scale.data_ptr()),
                reinterpret_cast<const hip_bfloat16*>(k_scale.data_ptr()),
                reinterpret_cast<hip_bfloat16*>(q_out.data_ptr()),
                reinterpret_cast<hip_bfloat16*>(k_out.data_ptr()),
                params, total_heads, stream
            );
        } else if (freqs_cis.scalar_type() == at::ScalarType::Float) {
            dispatch_rot_and_stride<hip_bfloat16, float>(
                reinterpret_cast<const hip_bfloat16*>(q.data_ptr()),
                reinterpret_cast<const hip_bfloat16*>(k.data_ptr()),
                reinterpret_cast<const float*>(freqs_cis.data_ptr()),
                reinterpret_cast<const hip_bfloat16*>(q_scale.data_ptr()),
                reinterpret_cast<const hip_bfloat16*>(k_scale.data_ptr()),
                reinterpret_cast<hip_bfloat16*>(q_out.data_ptr()),
                reinterpret_cast<hip_bfloat16*>(k_out.data_ptr()),
                params, total_heads, stream
            );
        } else {
            TORCH_CHECK(false, "dcu_rms_rope: unsupported freqs_cis dtype for BF16 input");
        }
    } else if (q.scalar_type() == at::ScalarType::Half) {
        if (freqs_cis.scalar_type() == at::ScalarType::Half) {
            dispatch_rot_and_stride<__half, __half>(
                reinterpret_cast<const __half*>(q.data_ptr()),
                reinterpret_cast<const __half*>(k.data_ptr()),
                reinterpret_cast<const __half*>(freqs_cis.data_ptr()),
                reinterpret_cast<const __half*>(q_scale.data_ptr()),
                reinterpret_cast<const __half*>(k_scale.data_ptr()),
                reinterpret_cast<__half*>(q_out.data_ptr()),
                reinterpret_cast<__half*>(k_out.data_ptr()),
                params, total_heads, stream
            );
        } else if (freqs_cis.scalar_type() == at::ScalarType::Float) {
            dispatch_rot_and_stride<__half, float>(
                reinterpret_cast<const __half*>(q.data_ptr()),
                reinterpret_cast<const __half*>(k.data_ptr()),
                reinterpret_cast<const float*>(freqs_cis.data_ptr()),
                reinterpret_cast<const __half*>(q_scale.data_ptr()),
                reinterpret_cast<const __half*>(k_scale.data_ptr()),
                reinterpret_cast<__half*>(q_out.data_ptr()),
                reinterpret_cast<__half*>(k_out.data_ptr()),
                params, total_heads, stream
            );
        } else {
            TORCH_CHECK(false, "dcu_rms_rope: unsupported freqs_cis dtype for FP16 input");
        }
    } else {
        TORCH_CHECK(false, "dcu_rms_rope: only BFloat16 and Half are supported for q and k");
    }
}

} // namespace dcu_rms_rope
