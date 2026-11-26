import logging
import re
import types

import torch

_logger = logging.getLogger("dcu_acceleration.patch_kitchen")
_GEP_NUW_RE = re.compile(r"(getelementptr\b(?:\s+inbounds)?)\s+(?:(?:nuw|nusw)\s+)+")


def _is_gfx936() -> bool:
    try:
        if not torch.cuda.is_available() or not getattr(torch.version, "hip", None):
            return False
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return getattr(props, "gcnArchName", "").startswith("gfx936")
    except Exception:
        return False


def _patch_triton_llvm_gep_nuw() -> None:
    try:
        from triton.backends.amd.compiler import HIPBackend
    except ImportError:
        return
    if getattr(HIPBackend.make_amdgcn, "_dcu_gep_nuw_patched", False):
        return

    orig_make_amdgcn = HIPBackend.make_amdgcn

    def _patched_make_amdgcn(src, metadata, options):
        if "getelementptr" in src and ("nuw" in src or "nusw" in src):
            src = _GEP_NUW_RE.sub(r"\1 ", src)
        return orig_make_amdgcn(src, metadata, options)

    _patched_make_amdgcn._dcu_gep_nuw_patched = True
    HIPBackend.make_amdgcn = staticmethod(_patched_make_amdgcn)


def _patch_vsa_triton() -> None:
    if not _is_gfx936():
        return

    try:
        import triton  # noqa: F401
    except ImportError:
        return

    _patch_triton_llvm_gep_nuw()

    try:
        import comfy_kitchen as ck
        from comfy_kitchen.constraints import (
            ExactDims,
            FunctionConstraints,
            ParamConstraint,
            sol_attn_common_call_rule,
        )
    except ImportError:
        return

    from ..ops.triton_kernels import (
        triton_rms_rope_split_half,
        triton_sol_attn,
        triton_sol_attn_chunked,
    )

    def rms_rope_split_half(
        q: torch.Tensor,
        k: torch.Tensor,
        freqs_cis: torch.Tensor,
        q_scale: torch.Tensor,
        k_scale: torch.Tensor | None = None,
        epsilon: float = 1e-6,
        rot_dim: int = 0,
    ):
        return triton_rms_rope_split_half(
            q, k, freqs_cis, q_scale, k_scale, epsilon=epsilon, rot_dim=rot_dim, inplace=False
        )

    def rms_rope_split_half_(
        q: torch.Tensor,
        k: torch.Tensor,
        freqs_cis: torch.Tensor,
        q_scale: torch.Tensor,
        k_scale: torch.Tensor | None = None,
        epsilon: float = 1e-6,
        rot_dim: int = 0,
    ):
        return triton_rms_rope_split_half(
            q, k, freqs_cis, q_scale, k_scale, epsilon=epsilon, rot_dim=rot_dim, inplace=True
        )

    backend_name = "hygon_triton"
    if not ck.registry.is_available(backend_name):
        sol_constraints = ck.registry.get_constraints("eager", "sol_attn")
        rope_constraints = ck.registry.get_constraints("eager", "rms_rope_split_half")

        if sol_constraints is None:
            sol_constraints = FunctionConstraints(
                param_constraints={
                    "q": ParamConstraint(device="cuda", exact_dims=ExactDims(4)),
                    "k": ParamConstraint(device="cuda", exact_dims=ExactDims(4)),
                    "v": ParamConstraint(device="cuda", exact_dims=ExactDims(4)),
                },
                common_call_rules=[sol_attn_common_call_rule],
            )
        if rope_constraints is None:
            rope_constraints = FunctionConstraints(
                param_constraints={
                    "q": ParamConstraint(device="cuda", exact_dims=ExactDims(4)),
                    "k": ParamConstraint(device="cuda", exact_dims=ExactDims(4)),
                }
            )

        module_attrs = {}
        capabilities = {}
        if sol_constraints is not None:
            capabilities["sol_attn"] = sol_constraints
            capabilities["sol_attn_chunked"] = sol_constraints
            module_attrs["sol_attn"] = triton_sol_attn
            module_attrs["sol_attn_chunked"] = triton_sol_attn_chunked

        if rope_constraints is not None:
            capabilities["rms_rope_split_half"] = rope_constraints
            capabilities["rms_rope_split_half_"] = rope_constraints
            module_attrs["rms_rope_split_half"] = rms_rope_split_half
            module_attrs["rms_rope_split_half_"] = rms_rope_split_half_

        backend_module = types.SimpleNamespace(**module_attrs)
        ck.registry.register(backend_name, backend_module, capabilities)
        ck.registry.enable(backend_name)

        cur_priority = list(getattr(ck.registry, "_priority", ["ascend", "cuda", "triton", "eager"]))
        new_priority = []
        for name in (backend_name, *cur_priority):
            if name not in new_priority:
                new_priority.append(name)
        ck.registry.set_priority(new_priority)
        _logger.info("Registered '%s' backend in comfy_kitchen", backend_name)


def _patch_int8_linear() -> None:
    if not _is_gfx936():
        return

    try:
        import comfy_kitchen as ck
    except ImportError:
        return

    from ..ops.int8_ops import dcu_int8_linear

    backend_name = "hygon"
    if ck.registry.is_available(backend_name):
        return

    module = types.SimpleNamespace(int8_linear=dcu_int8_linear)
    constraints = ck.registry.get_constraints("eager", "int8_linear")
    ck.registry.register(backend_name, module, {"int8_linear": constraints})
    ck.registry.enable("triton")

    cur_priority = list(getattr(ck.registry, "_priority", ["ascend", "cuda", "triton", "eager"]))
    new_priority = []
    for name in (backend_name, *cur_priority, "triton", "eager"):
        if name not in new_priority:
            new_priority.append(name)
    ck.registry.set_priority(new_priority)
    _logger.info("Registered '%s' int8 backend in comfy_kitchen", backend_name)


def _patch_int8_attention() -> None:
    try:
        from ..ops.int8_attn import int8_flash_attn_func, is_available as _is_int8_avail
        if not _is_int8_avail():
            return
    except Exception:
        try:
            import dcu_int8_attn
            int8_flash_attn_func = dcu_int8_attn.int8_flash_attn_func
        except ImportError:
            return

    try:
        import comfy_kitchen
    except ImportError:
        return

    orig_avail = getattr(comfy_kitchen, "int8_attention_is_available", None)
    orig_attn = getattr(comfy_kitchen, "int8_attention", None)

    def dcu_int8_attention_is_available(device=None) -> bool:
        if torch.cuda.is_available():
            return True
        return orig_avail(device) if orig_avail is not None else False

    def dcu_ck_int8_attention(q, k, v, *, scale=None, attn_mask=None) -> torch.Tensor:
        if (
            q.is_cuda
            and q.ndim == 4
            and q.shape[-1] == 128
            and k.shape[-1] == 128
            and v.shape[-1] == 128
            and q.shape[1] == k.shape[1] == v.shape[1]
            and q.shape[2] == k.shape[2] == v.shape[2]
            and attn_mask is None
            and q.dtype in (torch.bfloat16, torch.float16)
            and k.dtype == q.dtype
            and v.dtype == q.dtype
        ):
            return int8_flash_attn_func(
                q, k, v, softmax_scale=scale, tensor_layout="HND"
            )
        if orig_attn is not None:
            return orig_attn(q, k, v, scale=scale, attn_mask=attn_mask)
        raise RuntimeError("comfy_kitchen.int8_attention: no fallback available on DCU")

    comfy_kitchen.int8_attention_is_available = dcu_int8_attention_is_available
    comfy_kitchen.int8_attention = dcu_ck_int8_attention
    _logger.info("Patched comfy_kitchen.int8_attention with dcu_int8_attn")


def apply_kitchen_patch() -> None:
    _patch_vsa_triton()
    _patch_int8_linear()
    _patch_int8_attention()
