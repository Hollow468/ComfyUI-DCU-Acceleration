from __future__ import annotations

import importlib.util
import logging
import math
from pathlib import Path
from typing import Optional

import torch

_logger = logging.getLogger("dcu_acceleration.int8_attn")
_MODULE = None
_INIT_ATTEMPTED = False


def _get_module():
    global _MODULE, _INIT_ATTEMPTED
    if _INIT_ATTEMPTED:
        return _MODULE

    _INIT_ATTEMPTED = True

    try:
        import _dcu_int8_attn
        _MODULE = _dcu_int8_attn
        _logger.info("Loaded prebuilt _dcu_int8_attn from environment.")
        return _MODULE
    except ImportError:
        pass

    root_dir = Path(__file__).resolve().parent.parent
    prebuilt_dir = root_dir / "prebuilt"
    csrc_dir = root_dir / "csrc" / "int8_attn"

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
        candidates.extend(list((prebuilt_dir / arch).glob("_dcu_int8_attn*.so")))
    candidates.extend(list(prebuilt_dir.glob("**/*_dcu_int8_attn*.so")))
    candidates.extend(list(csrc_dir.glob("_dcu_int8_attn*.so")))

    for so_path in candidates:
        try:
            spec = importlib.util.spec_from_file_location("_dcu_int8_attn", str(so_path))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _MODULE = mod
                _logger.info("Loaded _dcu_int8_attn from %s", so_path)
                return _MODULE
        except Exception as e:
            _logger.debug("Failed loading %s: %s", so_path, e)

    return None


def is_available() -> bool:
    return _get_module() is not None


def int8_flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: Optional[float] = None,
    tensor_layout: str = "NHD",
) -> torch.Tensor:
    mod = _get_module()
    if mod is None:
        raise RuntimeError("Native INT8 FlashAttention module is not available")

    if tensor_layout == "NHD":
        is_bhsd = False
    elif tensor_layout == "HND":
        is_bhsd = True
    else:
        raise ValueError(f"Unsupported tensor_layout: {tensor_layout!r} (expected NHD or HND)")

    scale = (1.0 / math.sqrt(q.shape[-1])) if softmax_scale is None else float(softmax_scale)
    return mod.int8_attn_forward(q, k, v, scale, is_bhsd)


def quantize_kv(k: torch.Tensor, v: torch.Tensor, tensor_layout: str = "NHD"):
    mod = _get_module()
    if mod is None:
        raise RuntimeError("Native INT8 FlashAttention module is not available")

    if tensor_layout == "NHD":
        is_bhsd = False
    elif tensor_layout == "HND":
        is_bhsd = True
    else:
        raise ValueError(f"Unsupported tensor_layout: {tensor_layout!r}")
    return mod.quantize_kv(k, v, is_bhsd)


def quantize_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, tensor_layout: str = "NHD"):
    mod = _get_module()
    if mod is None:
        raise RuntimeError("Native INT8 FlashAttention module is not available")

    if tensor_layout == "NHD":
        is_bhsd = False
    elif tensor_layout == "HND":
        is_bhsd = True
    else:
        raise ValueError(f"Unsupported tensor_layout: {tensor_layout!r}")
    return mod.quantize_qkv(q, k, v, is_bhsd)
