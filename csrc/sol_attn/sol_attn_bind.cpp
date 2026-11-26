#include "sol_attn.h"
#include <torch/extension.h>

void sol_attn_forward(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor out,
    torch::Tensor sink_out,
    torch::Tensor sink_lse,
    torch::Tensor lengths,
    torch::Tensor routed_idx,
    torch::Tensor routed_cnt,
    torch::Tensor exact_mask,
    torch::Tensor km,
    torch::Tensor vm,
    torch::Tensor log2_len,
    torch::Tensor kb,
    int64_t sink_kv0,
    int64_t sink_kv1,
    int64_t sink_q0,
    int64_t sink_q1,
    double log2s,
    int64_t max_routed,
    bool use_tail,
    bool has_key_bias,
    bool skip_sink_q,
    bool has_sink_init
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && out.is_cuda(), "sol_attn tensors must be on GPU");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && out.dim() == 4, "q/k/v/out must be 4D [B, T, H, D]");
    TORCH_CHECK(q.size(3) == 128 && k.size(3) == 128 && v.size(3) == 128 && out.size(3) == 128, "head_dim must be 128");
    TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1 && out.stride(3) == 1, "last dim stride must be 1");
    TORCH_CHECK(q.dtype() == k.dtype() && q.dtype() == v.dtype() && q.dtype() == out.dtype(), "dtypes must match");
    if (has_sink_init && sink_out.stride(3) != 1) {
        sink_out = sink_out.contiguous();
    }

    dcu_sol_attn::launch_sol_attn_kernel(
        q, k, v, out, sink_out, sink_lse,
        lengths, routed_idx, routed_cnt,
        exact_mask, km, vm, log2_len, kb,
        static_cast<int>(sink_kv0), static_cast<int>(sink_kv1),
        static_cast<int>(sink_q0), static_cast<int>(sink_q1),
        static_cast<float>(log2s), static_cast<int>(max_routed),
        use_tail, has_key_bias, skip_sink_q, has_sink_init
    );
}

void sol_attn_int8_forward(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor out,
    torch::Tensor sink_out,
    torch::Tensor sink_lse,
    torch::Tensor lengths,
    torch::Tensor routed_idx,
    torch::Tensor routed_cnt,
    torch::Tensor exact_mask,
    torch::Tensor km,
    torch::Tensor vm,
    torch::Tensor log2_len,
    torch::Tensor kb,
    int64_t sink_kv0,
    int64_t sink_kv1,
    int64_t sink_q0,
    int64_t sink_q1,
    double log2s,
    int64_t max_routed,
    bool use_tail,
    bool has_key_bias,
    bool skip_sink_q,
    bool has_sink_init
) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda() && out.is_cuda(), "sol_attn tensors must be on GPU");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4 && out.dim() == 4, "q/k/v/out must be 4D [B, T, H, D]");
    TORCH_CHECK(q.size(3) == 128 && k.size(3) == 128 && v.size(3) == 128 && out.size(3) == 128, "head_dim must be 128");
    TORCH_CHECK(q.stride(3) == 1 && k.stride(3) == 1 && v.stride(3) == 1 && out.stride(3) == 1, "last dim stride must be 1");
    TORCH_CHECK(q.dtype() == k.dtype() && q.dtype() == v.dtype() && q.dtype() == out.dtype(), "dtypes must match");
    if (has_sink_init && sink_out.stride(3) != 1) {
        sink_out = sink_out.contiguous();
    }

    dcu_sol_attn::launch_sol_attn_int8_kernel(
        q, k, v, out, sink_out, sink_lse,
        lengths, routed_idx, routed_cnt,
        exact_mask, km, vm, log2_len, kb,
        static_cast<int>(sink_kv0), static_cast<int>(sink_kv1),
        static_cast<int>(sink_q0), static_cast<int>(sink_q1),
        static_cast<float>(log2s), static_cast<int>(max_routed),
        use_tail, has_key_bias, skip_sink_q, has_sink_init
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &sol_attn_forward, "Wave64 Native HIP C++ Sol-Attn forward (CDNA2 BF16/FP16 MMAC)");
    m.def("int8_forward", &sol_attn_int8_forward, "Wave64 Native HIP C++ INT8 Sol-Attn forward (CDNA2 INT8 MMAC)");
}
