#include "rms_rope.h"
#include <torch/extension.h>

std::tuple<torch::Tensor, torch::Tensor> rms_rope_forward(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor freqs_cis,
    torch::Tensor q_scale,
    torch::Tensor k_scale,
    double epsilon,
    int64_t rot_dim,
    bool bnhd,
    bool inplace
) {
    TORCH_CHECK(q.is_cuda(), "q must be a CUDA/HIP tensor");
    TORCH_CHECK(k.is_cuda(), "k must be a CUDA/HIP tensor");
    TORCH_CHECK(freqs_cis.is_cuda(), "freqs_cis must be a CUDA/HIP tensor");
    TORCH_CHECK(q_scale.is_cuda(), "q_scale must be a CUDA/HIP tensor");
    TORCH_CHECK(k_scale.is_cuda(), "k_scale must be a CUDA/HIP tensor");

    TORCH_CHECK(q.dim() == 4, "q must be 4D");
    TORCH_CHECK(k.dim() == 4, "k must be 4D");
    TORCH_CHECK(freqs_cis.dim() == 6, "freqs_cis must be 6D");

    int64_t head_dim = q.size(3);
    TORCH_CHECK(head_dim == 128, "dcu_rms_rope currently supports head_dim == 128");
    TORCH_CHECK(k.size(3) == head_dim, "k head_dim must match q");

    int eff_rot = rot_dim > 0 ? (int)rot_dim : (int)head_dim;
    TORCH_CHECK(eff_rot % 2 == 0 && eff_rot <= head_dim, "rot_dim must be even and <= head_dim");

    // 确保 scale 在内存中连续
    if (!q_scale.is_contiguous()) q_scale = q_scale.contiguous();
    if (!k_scale.is_contiguous()) k_scale = k_scale.contiguous();

    torch::Tensor q_out, k_out;
    if (inplace) {
        q_out = q;
        k_out = k;
    } else {
        q_out = torch::empty_like(q);
        k_out = torch::empty_like(k);
    }

    dcu_rms_rope::launch_rms_rope_kernel(
        q, k, freqs_cis, q_scale, k_scale, q_out, k_out,
        (float)epsilon, eff_rot, bnhd
    );

    return std::make_tuple(q_out, k_out);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &rms_rope_forward, "Wave64 Native HIP C++ RMSNorm + RoPE forward");
}
