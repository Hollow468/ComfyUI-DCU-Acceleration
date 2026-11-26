from __future__ import annotations

import importlib.util
import logging
import os
from pathlib import Path
from typing import Tuple

import torch
from comfy_kitchen._rope_utils import check_rope_inplace, detect_rms_rope_bnhd

_logger = logging.getLogger("dcu_acceleration.rms_rope")
_MODULE = None
_INIT_ATTEMPTED = False


def _get_module():
    global _MODULE, _INIT_ATTEMPTED
    if _INIT_ATTEMPTED:
        return _MODULE

    _INIT_ATTEMPTED = True

    try:
        import _dcu_rms_rope
        _MODULE = _dcu_rms_rope
        _logger.info("Loaded prebuilt _dcu_rms_rope extension from environment.")
        return _MODULE
    except ImportError:
        pass

    root_dir = Path(__file__).resolve().parent.parent
    csrc_dir = root_dir / "csrc" / "rms_rope"
    prebuilt_dir = root_dir / "prebuilt"

    arch = "gfx936"
    try:
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            gcn = getattr(props, "gcnArchName", "")
            if gcn:
                arch = gcn.split(":")[0]
    except Exception:
        pass

    candidates = []
    if (prebuilt_dir / arch).exists():
        candidates.extend(list((prebuilt_dir / arch).glob("_dcu_rms_rope*.so")))
    candidates.extend(list(prebuilt_dir.glob("**/*_dcu_rms_rope*.so")))
    candidates.extend(list(csrc_dir.glob("_dcu_rms_rope*.so")))

    for so_path in candidates:
        try:
            spec = importlib.util.spec_from_file_location("_dcu_rms_rope", str(so_path))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _MODULE = mod
                _logger.info("Loaded _dcu_rms_rope from %s", so_path)
                return _MODULE
        except Exception as e:
            _logger.debug("Failed loading %s: %s", so_path, e)

    if csrc_dir.exists() and torch.cuda.is_available():
        hip_src = csrc_dir / "rms_rope_hip.hip"
        cpp_src = csrc_dir / "rms_rope_bind.cpp"
        if hip_src.exists() and cpp_src.exists():
            try:
                from torch.utils.cpp_extension import load
                target_arch = os.environ.get("HIP_ARCH", os.environ.get("TORCH_HIP_ARCH_LIST", arch))
                mod = load(
                    name="_dcu_rms_rope_jit",
                    sources=[str(cpp_src), str(hip_src)],
                    extra_cflags=["-O3", "-std=c++17"],
                    extra_cuda_cflags=["-O3", "-std=c++17", f"--offload-arch={target_arch}"],
                    verbose=False,
                )
                _MODULE = mod
                _logger.info("Successfully JIT-compiled _dcu_rms_rope.")
                return _MODULE
            except Exception as e:
                _logger.warning("Failed to JIT compile _dcu_rms_rope: %s", e)

    return None


def is_available() -> bool:
    return _get_module() is not None


def dcu_rms_rope_split_half(
    q: torch.Tensor,
    k: torch.Tensor,
    freqs_cis: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    rot_dim: int = 0,
    inplace: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    mod = _get_module()
    if mod is None:
        raise RuntimeError("Native Wave64 HIP C++ RMS-RoPE module is not available")

    if k_scale is None:
        k_scale = q_scale
    if inplace:
        check_rope_inplace(q, k, readonly=(freqs_cis, q_scale, k_scale))

    head_dim = q.shape[3]
    eff_rot = rot_dim if rot_dim else head_dim
    bnhd = detect_rms_rope_bnhd(q, freqs_cis, rot_dim=eff_rot)
    if bnhd is None:
        raise ValueError("RMS-RoPE frequencies are not broadcastable to input")

    return mod.forward(
        q, k, freqs_cis, q_scale, k_scale,
        float(epsilon), int(eff_rot), bool(bnhd), bool(inplace)
    )
