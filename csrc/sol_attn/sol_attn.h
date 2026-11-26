#pragma once
#include <torch/extension.h>

namespace dcu_sol_attn {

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
);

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
);

} // namespace dcu_sol_attn
