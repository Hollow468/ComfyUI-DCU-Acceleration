#include "sol_attn.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>
#include <cstring>

namespace dcu_sol_attn {

constexpr int BLOCK_M = 64;
constexpr int BLOCK_N = 64;
constexpr int HEAD_D = 128;
constexpr int LDS_K_STRIDE = 136;
constexpr int LDS_V_STRIDE = 72;

typedef short v4i16 __attribute__((ext_vector_type(4)));
typedef float v4f32 __attribute__((ext_vector_type(4)));

template <typename T_IO>
__device__ __forceinline__ float io_to_f32(T_IO val);

template <>
__device__ __forceinline__ float io_to_f32<__hip_bfloat16>(__hip_bfloat16 val) {
    uint16_t bits;
    memcpy(&bits, &val, 2);
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

template <>
__device__ __forceinline__ float io_to_f32<__half>(__half val) {
    return __half2float(val);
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
__device__ __forceinline__ uint16_t f32_to_io_bits(float val);

template <>
__device__ __forceinline__ uint16_t f32_to_io_bits<__hip_bfloat16>(float val) {
    uint32_t u;
    memcpy(&u, &val, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

template <>
__device__ __forceinline__ uint16_t f32_to_io_bits<__half>(float val) {
    __half h = __float2half(val);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits;
}

template <typename T_IO>
__device__ __forceinline__ v4f32 mmac_16x16x16(v4i16 a, v4i16 b, v4f32 c);

template <>
__device__ __forceinline__ v4f32 mmac_16x16x16<__hip_bfloat16>(v4i16 a, v4i16 b, v4f32 c) {
#if defined(__gfx936__) || defined(__gfx928__)
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
#else
    return c;
#endif
}

template <>
__device__ __forceinline__ v4f32 mmac_16x16x16<__half>(v4i16 a, v4i16 b, v4f32 c) {
#if defined(__gfx936__) || defined(__gfx928__)
    return __builtin_amdgcn_mmac_f32_16x16x16f16(a, b, c);
#else
    return c;
#endif
}

__device__ __forceinline__ float wave_row_max(float val) {
    val = fmaxf(val, __shfl_xor(val, 16, 64));
    val = fmaxf(val, __shfl_xor(val, 32, 64));
    return val;
}

__device__ __forceinline__ float wave_row_sum(float val) {
    val += __shfl_xor(val, 16, 64);
    val += __shfl_xor(val, 32, 64);
    return val;
}

template <typename T_IO>
__device__ __forceinline__ void store_v4rows_transposed_b64(
    T_IO lds_v[HEAD_D][LDS_V_STRIDE],
    const uint4& vec,
    int it,
    int warp_id,
    int g,
    int load_col_off
) {
    const uint32_t* v = reinterpret_cast<const uint32_t*>(&vec);
    uint32_t s0 = (g & 1) ? v[0] : v[2];
    uint32_t s1 = (g & 1) ? v[1] : v[3];
    uint32_t r0 = __shfl_xor(s0, 16, 64);
    uint32_t r1 = __shfl_xor(s1, 16, 64);

    uint32_t a0 = (g & 1) ? r0 : v[0];
    uint32_t a1 = (g & 1) ? r1 : v[1];
    uint32_t a2 = (g & 1) ? v[2] : r0;
    uint32_t a3 = (g & 1) ? v[3] : r1;

    uint32_t t0 = __shfl_xor((g & 2) ? a0 : a1, 32, 64);
    uint32_t t1 = __shfl_xor((g & 2) ? a2 : a3, 32, 64);

    uint32_t q0 = (g & 2) ? t0 : a0;
    uint32_t q1 = (g & 2) ? t1 : a2;
    uint32_t q2 = (g & 2) ? a1 : t0;
    uint32_t q3 = (g & 2) ? a3 : t1;

    uint32_t e0 = (q0 & 0xFFFFu) | ((q1 & 0xFFFFu) << 16);
    uint32_t e1 = (q2 & 0xFFFFu) | ((q3 & 0xFFFFu) << 16);
    uint32_t o0 = (q0 >> 16) | ((q1 >> 16) << 16);
    uint32_t o1 = (q2 >> 16) | ((q3 >> 16) << 16);

    uint64_t pack_even = static_cast<uint64_t>(e0) | (static_cast<uint64_t>(e1) << 32);
    uint64_t pack_odd  = static_cast<uint64_t>(o0) | (static_cast<uint64_t>(o1) << 32);

    int col_pair = ((g & 1) << 1) | (g >> 1); // g=0->0, g=2->1, g=1->2, g=3->3
    int d_base = load_col_off + col_pair * 2;
    int n_base = it * 16 + warp_id * 4;

    *reinterpret_cast<uint64_t*>(&lds_v[d_base + 0][n_base]) = pack_even;
    *reinterpret_cast<uint64_t*>(&lds_v[d_base + 1][n_base]) = pack_odd;
}

template <typename T_IO>
__global__ void __launch_bounds__(256) sol_attn_hip_kernel(
    const T_IO* __restrict__ q_ptr,
    const T_IO* __restrict__ k_ptr,
    const T_IO* __restrict__ v_ptr,
    T_IO* __restrict__ out_ptr,
    const T_IO* __restrict__ sink_out_ptr,
    const float* __restrict__ sink_lse_ptr,
    const int32_t* __restrict__ lengths_ptr,
    const int32_t* __restrict__ routed_idx_ptr,
    const int32_t* __restrict__ routed_cnt_ptr,
    const uint8_t* __restrict__ exact_mask_ptr,
    const float* __restrict__ km_ptr,
    const float* __restrict__ vm_ptr,
    const float* __restrict__ log2_len_ptr,
    const float* __restrict__ kb_ptr,
    int t_len,
    int n_blocks,
    int heads,
    int sink_kv0,
    int sink_kv1,
    int sink_q0,
    int sink_q1,
    float log2s,
    int max_routed,
    int64_t stride_qb, int64_t stride_qt, int64_t stride_qh,
    int64_t stride_kb, int64_t stride_kt, int64_t stride_kh,
    int64_t stride_vb, int64_t stride_vt, int64_t stride_vh,
    int64_t stride_ob, int64_t stride_ot, int64_t stride_oh,
    int64_t stride_sob, int64_t stride_sot, int64_t stride_soh,
    int64_t stride_lseb, int64_t stride_lseh, int64_t stride_lset,
    int64_t stride_kbb,
    bool use_tail,
    bool has_key_bias,
    bool skip_sink_q,
    bool has_sink_init
) {
    const int qi = blockIdx.x;
    const int bh_idx = blockIdx.y;
    const bool is_sink_q = (qi >= sink_q0) && (qi < sink_q1);
    if (skip_sink_q && is_sink_q) {
        return;
    }

    const int b_idx = bh_idx / heads;
    const int h_idx = bh_idx % heads;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int r = lane & 15;
    const int g = lane >> 4;

    const int row_m = qi * BLOCK_M + warp_id * 16 + r;
    const bool q_valid = (row_m < t_len);

    const T_IO* q_base = q_ptr + static_cast<int64_t>(b_idx) * stride_qb + static_cast<int64_t>(h_idx) * stride_qh;
    const T_IO* k_base = k_ptr + static_cast<int64_t>(b_idx) * stride_kb + static_cast<int64_t>(h_idx) * stride_kh;
    const T_IO* v_base = v_ptr + static_cast<int64_t>(b_idx) * stride_vb + static_cast<int64_t>(h_idx) * stride_vh;
    T_IO* o_base = out_ptr + static_cast<int64_t>(b_idx) * stride_ob + static_cast<int64_t>(h_idx) * stride_oh;

    __shared__ union {
        T_IO k[BLOCK_N][LDS_K_STRIDE];
        T_IO v[HEAD_D][LDS_V_STRIDE];
    } lds;

    v4i16 q_frag[8];
    if (q_valid) {
        const T_IO* q_row_ptr = q_base + static_cast<int64_t>(row_m) * stride_qt;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d_off = dt * 16 + g * 4;
            uint64_t raw = *reinterpret_cast<const uint64_t*>(&q_row_ptr[d_off]);
            const T_IO* q4 = reinterpret_cast<const T_IO*>(&raw);
            v4i16 frag;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float scaled = io_to_f32<T_IO>(q4[i]) * log2s;
                frag[i] = static_cast<short>(f32_to_io_bits<T_IO>(scaled));
            }
            q_frag[dt] = frag;
        }
    } else {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            q_frag[dt] = {0, 0, 0, 0};
        }
    }

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    v4f32 acc[8];

    if (has_sink_init && q_valid) {
        const float* lse_base = sink_lse_ptr + static_cast<int64_t>(b_idx) * stride_lseb + static_cast<int64_t>(h_idx) * stride_lseh;
        m_i = lse_base[static_cast<int64_t>(row_m) * stride_lset] * 1.4426950408889634f;
        l_i = 1.0f;
        const T_IO* so_base = sink_out_ptr + static_cast<int64_t>(b_idx) * stride_sob + static_cast<int64_t>(h_idx) * stride_soh;
        const T_IO* so_row_ptr = so_base + static_cast<int64_t>(row_m) * stride_sot;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int d_idx = dt * 16 + e * 4 + g;
                acc[dt][e] = io_to_f32<T_IO>(so_row_ptr[d_idx]);
            }
        }
    } else {
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    const int n_sink_kv = sink_kv1 - sink_kv0;
    const int64_t row_slot = static_cast<int64_t>(bh_idx) * n_blocks + qi;
    const int total_exact = (!skip_sink_q && is_sink_q)
        ? n_blocks
        : (n_sink_kv + routed_cnt_ptr[row_slot]);
    const int32_t* routed_row_ptr = routed_idx_ptr + row_slot * max_routed;

    const int load_row_base = tid >> 4;        // warp_id * 4 + g (0..15)
    const int load_col_off = (tid & 15) * 8;   // r * 8 (0..120)

    auto process_kv_block_from_lds = [&](auto&& prefetch_v_fn, auto&& store_v_lds_fn, auto&& apply_bias_and_mask_fn) {
        prefetch_v_fn();

        v4f32 s_frag[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_frag[nt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            v4i16 q_a = q_frag[dt];
            const int k_d_off = dt * 16 + g * 4;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int k_n_idx = nt * 16 + r;
                uint64_t k_raw = *reinterpret_cast<const uint64_t*>(&lds.k[k_n_idx][k_d_off]);
                v4i16 k_b;
                memcpy(&k_b, &k_raw, 8);
                s_frag[nt] = mmac_16x16x16<T_IO>(q_a, k_b, s_frag[nt]);
            }
        }

        float m_local = -1.0e30f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int col = nt * 16 + e * 4 + g;
                s_frag[nt][e] = apply_bias_and_mask_fn(s_frag[nt][e], col);
                m_local = fmaxf(m_local, s_frag[nt][e]);
            }
        }
        float m_blk = wave_row_max(m_local);
        float m_new = fmaxf(m_i, m_blk);
        float alpha = exp2f(m_i - m_new);

        float l_local = 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                float val = s_frag[nt][e];
                float p_val = (val > -1.0e20f) ? exp2f(val - m_new) : 0.0f;
                s_frag[nt][e] = p_val;
                l_local += p_val;
            }
        }
        float l_blk = wave_row_sum(l_local);
        l_i = l_i * alpha + l_blk;
        m_i = m_new;

        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            acc[dt][0] *= alpha;
            acc[dt][1] *= alpha;
            acc[dt][2] *= alpha;
            acc[dt][3] *= alpha;
        }

        __syncthreads();
        store_v_lds_fn();
        __syncthreads();

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            uint16_t p16_0 = f32_to_io_bits<T_IO>(s_frag[nt][0]);
            uint16_t p16_1 = f32_to_io_bits<T_IO>(s_frag[nt][1]);
            uint16_t p16_2 = f32_to_io_bits<T_IO>(s_frag[nt][2]);
            uint16_t p16_3 = f32_to_io_bits<T_IO>(s_frag[nt][3]);
            uint32_t u0 = static_cast<uint32_t>(p16_0) | (static_cast<uint32_t>(p16_1) << 16);
            uint32_t u1 = static_cast<uint32_t>(p16_2) | (static_cast<uint32_t>(p16_3) << 16);

            v4i16 p_a;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int src_lane = r + i * 16;
                uint32_t u0_i = __shfl(u0, src_lane, 64);
                uint32_t u1_i = __shfl(u1, src_lane, 64);
                uint32_t u = (g & 2) ? u1_i : u0_i;
                p_a[i] = static_cast<short>((g & 1) ? (u >> 16) : (u & 0xFFFF));
            }

            const int v_n_off = nt * 16 + g * 4;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int v_d_idx = dt * 16 + r;
                uint64_t v_raw = *reinterpret_cast<const uint64_t*>(&lds.v[v_d_idx][v_n_off]);
                v4i16 v_b;
                memcpy(&v_b, &v_raw, 8);
                acc[dt] = mmac_16x16x16<T_IO>(p_a, v_b, acc[dt]);
            }
        }
        __syncthreads();
    };

    for (int idx = 0; idx < total_exact; ++idx) {
        int kj;
        if (!skip_sink_q && is_sink_q) {
            kj = idx;
        } else if (idx < n_sink_kv) {
            kj = sink_kv0 + idx;
        } else {
            kj = routed_row_ptr[idx - n_sink_kv];
        }

        const int k_len = lengths_ptr[kj];
        const int64_t tok_base = static_cast<int64_t>(kj) * BLOCK_N;

        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int n_loc = it * 16 + load_row_base;
            if (n_loc < k_len) {
                const T_IO* gptr = k_base + (tok_base + n_loc) * stride_kt + load_col_off;
                *reinterpret_cast<uint4*>(&lds.k[n_loc][load_col_off]) = *reinterpret_cast<const uint4*>(gptr);
            } else {
                *reinterpret_cast<uint4*>(&lds.k[n_loc][load_col_off]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        uint4 v_reg[4];
        auto prefetch_v_fn = [&]() {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int n_loc = it * 16 + load_row_base;
                if (n_loc < k_len) {
                    const T_IO* gptr = v_base + (tok_base + n_loc) * stride_vt + load_col_off;
                    v_reg[it] = *reinterpret_cast<const uint4*>(gptr);
                } else {
                    v_reg[it] = make_uint4(0, 0, 0, 0);
                }
            }
        };

        auto store_v_lds_fn = [&]() {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                store_v4rows_transposed_b64(lds.v, v_reg[it], it, warp_id, g, load_col_off);
            }
        };

        auto bias_mask_fn = [&](float val, int col) -> float {
            if (col >= k_len) return -1.0e30f;
            if (has_key_bias) val += kb_ptr[static_cast<int64_t>(b_idx) * stride_kbb + tok_base + col];
            return val;
        };

        process_kv_block_from_lds(prefetch_v_fn, store_v_lds_fn, bias_mask_fn);
    }

    if (use_tail && !is_sink_q) {
        const float* km_base = km_ptr + static_cast<int64_t>(bh_idx) * n_blocks * HEAD_D;
        const float* vm_base = vm_ptr + static_cast<int64_t>(bh_idx) * n_blocks * HEAD_D;
        const uint8_t* em_row_ptr = exact_mask_ptr + row_slot * n_blocks;

        for (int p_start = 0; p_start < n_blocks; p_start += BLOCK_N) {
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                int n_loc = it * 16 + load_row_base;
                int blk_idx = p_start + n_loc;
                if (blk_idx < n_blocks) {
                    const float* gptr = km_base + static_cast<int64_t>(blk_idx) * HEAD_D + load_col_off;
                    float4 f0 = *reinterpret_cast<const float4*>(gptr);
                    float4 f1 = *reinterpret_cast<const float4*>(gptr + 4);
                    T_IO tmp[8];
                    tmp[0] = f32_to_io<T_IO>(f0.x); tmp[1] = f32_to_io<T_IO>(f0.y);
                    tmp[2] = f32_to_io<T_IO>(f0.z); tmp[3] = f32_to_io<T_IO>(f0.w);
                    tmp[4] = f32_to_io<T_IO>(f1.x); tmp[5] = f32_to_io<T_IO>(f1.y);
                    tmp[6] = f32_to_io<T_IO>(f1.z); tmp[7] = f32_to_io<T_IO>(f1.w);
                    *reinterpret_cast<uint4*>(&lds.k[n_loc][load_col_off]) = *reinterpret_cast<const uint4*>(tmp);
                } else {
                    *reinterpret_cast<uint4*>(&lds.k[n_loc][load_col_off]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint4 vm_reg[4];
            auto prefetch_vm_fn = [&]() {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    int n_loc = it * 16 + load_row_base;
                    int blk_idx = p_start + n_loc;
                    if (blk_idx < n_blocks) {
                        const float* gptr = vm_base + static_cast<int64_t>(blk_idx) * HEAD_D + load_col_off;
                        float4 f0 = *reinterpret_cast<const float4*>(gptr);
                        float4 f1 = *reinterpret_cast<const float4*>(gptr + 4);
                        T_IO tmp[8];
                        tmp[0] = f32_to_io<T_IO>(f0.x); tmp[1] = f32_to_io<T_IO>(f0.y);
                        tmp[2] = f32_to_io<T_IO>(f0.z); tmp[3] = f32_to_io<T_IO>(f0.w);
                        tmp[4] = f32_to_io<T_IO>(f1.x); tmp[5] = f32_to_io<T_IO>(f1.y);
                        tmp[6] = f32_to_io<T_IO>(f1.z); tmp[7] = f32_to_io<T_IO>(f1.w);
                        vm_reg[it] = *reinterpret_cast<const uint4*>(tmp);
                    } else {
                        vm_reg[it] = make_uint4(0, 0, 0, 0);
                    }
                }
            };

            auto store_vm_lds_fn = [&]() {
                #pragma unroll
                for (int it = 0; it < 4; ++it) {
                    store_v4rows_transposed_b64(lds.v, vm_reg[it], it, warp_id, g, load_col_off);
                }
            };

            auto tail_bias_fn = [&](float val, int col) -> float {
                int blk_idx = p_start + col;
                if (blk_idx >= n_blocks || em_row_ptr[blk_idx] != 0) return -1.0e30f;
                return val + log2_len_ptr[blk_idx];
            };

            process_kv_block_from_lds(prefetch_vm_fn, store_vm_lds_fn, tail_bias_fn);
        }
    }

    if (q_valid) {
        const float inv_l = 1.0f / fmaxf(l_i, 1.0e-30f);
        T_IO* o_row_ptr = o_base + static_cast<int64_t>(row_m) * stride_ot;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                int d_idx = dt * 16 + e * 4 + g;
                o_row_ptr[d_idx] = f32_to_io<T_IO>(acc[dt][e] * inv_l);
            }
        }
    }
}

void launch_sol_attn_kernel(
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
    const int b = static_cast<int>(q.size(0));
    const int t = static_cast<int>(q.size(1));
    const int h = static_cast<int>(q.size(2));
    const int n_blocks = static_cast<int>(lengths.numel());
    const int bh = b * h;

    dim3 grid(n_blocks, bh);
    dim3 block(256);
    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();

    if (q.dtype() == torch::kBFloat16) {
        hipLaunchKernelGGL(
            (sol_attn_hip_kernel<__hip_bfloat16>), grid, block, 0, stream,
            reinterpret_cast<const __hip_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __hip_bfloat16*>(k.data_ptr()),
            reinterpret_cast<const __hip_bfloat16*>(v.data_ptr()),
            reinterpret_cast<__hip_bfloat16*>(out.data_ptr()),
            reinterpret_cast<const __hip_bfloat16*>(sink_out.data_ptr()),
            sink_lse.data_ptr<float>(),
            lengths.data_ptr<int32_t>(),
            routed_idx.data_ptr<int32_t>(),
            routed_cnt.data_ptr<int32_t>(),
            exact_mask.data_ptr<uint8_t>(),
            km.data_ptr<float>(),
            vm.data_ptr<float>(),
            log2_len.data_ptr<float>(),
            kb.data_ptr<float>(),
            t, n_blocks, h,
            sink_kv0, sink_kv1, sink_q0, sink_q1,
            log2s, max_routed,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            sink_out.stride(0), sink_out.stride(1), sink_out.stride(2),
            sink_lse.stride(0), sink_lse.stride(1), sink_lse.stride(2),
            kb.stride(0),
            use_tail, has_key_bias, skip_sink_q, has_sink_init
        );
    } else if (q.dtype() == torch::kHalf) {
        hipLaunchKernelGGL(
            (sol_attn_hip_kernel<__half>), grid, block, 0, stream,
            reinterpret_cast<const __half*>(q.data_ptr()),
            reinterpret_cast<const __half*>(k.data_ptr()),
            reinterpret_cast<const __half*>(v.data_ptr()),
            reinterpret_cast<__half*>(out.data_ptr()),
            reinterpret_cast<const __half*>(sink_out.data_ptr()),
            sink_lse.data_ptr<float>(),
            lengths.data_ptr<int32_t>(),
            routed_idx.data_ptr<int32_t>(),
            routed_cnt.data_ptr<int32_t>(),
            exact_mask.data_ptr<uint8_t>(),
            km.data_ptr<float>(),
            vm.data_ptr<float>(),
            log2_len.data_ptr<float>(),
            kb.data_ptr<float>(),
            t, n_blocks, h,
            sink_kv0, sink_kv1, sink_q0, sink_q1,
            log2s, max_routed,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            sink_out.stride(0), sink_out.stride(1), sink_out.stride(2),
            sink_lse.stride(0), sink_lse.stride(1), sink_lse.stride(2),
            kb.stride(0),
            use_tail, has_key_bias, skip_sink_q, has_sink_init
        );
    } else {
        TORCH_CHECK(false, "dcu_sol_attn only supports bfloat16 and float16");
    }
}

} // namespace dcu_sol_attn
