#pragma once

#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

namespace dcu_rms_rope {

struct RMSHeadParams {
    int64_t stride_qb;
    int64_t stride_qh;
    int64_t stride_qs;
    int64_t stride_qd;

    int64_t stride_kb;
    int64_t stride_kh;
    int64_t stride_ks;
    int64_t stride_kd;

    int64_t stride_qob;
    int64_t stride_qoh;
    int64_t stride_qos;
    int64_t stride_qod;

    int64_t stride_kob;
    int64_t stride_koh;
    int64_t stride_kos;
    int64_t stride_kod;

    int64_t stride_fb;
    int64_t stride_fs;
    int64_t stride_fd;
    int64_t stride_fr;
    int64_t stride_fp;

    int batch;
    int seq_len;
    int q_heads;
    int k_heads;
    int head_dim;
    int rot_dim;
    int freqs_batch;
    int freqs_seq;
    float epsilon;
};

// 调度入口声明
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
);

} // namespace dcu_rms_rope
