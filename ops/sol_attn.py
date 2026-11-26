from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import torch

_logger = logging.getLogger("dcu_acceleration.sol_attn")
_MODULE = None
_INIT_ATTEMPTED = False


def _get_module():
    global _MODULE, _INIT_ATTEMPTED
    if _INIT_ATTEMPTED:
        return _MODULE

    _INIT_ATTEMPTED = True

    try:
        import _dcu_sol_attn
        _MODULE = _dcu_sol_attn
        _logger.info("Loaded prebuilt _dcu_sol_attn from environment.")
        return _MODULE
    except ImportError:
        pass

    root_dir = Path(__file__).resolve().parent.parent
    prebuilt_dir = root_dir / "prebuilt"
    csrc_dir = root_dir / "csrc" / "sol_attn"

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
        candidates.extend(list((prebuilt_dir / arch).glob("_dcu_sol_attn*.so")))
    candidates.extend(list(prebuilt_dir.glob("**/*_dcu_sol_attn*.so")))
    candidates.extend(list(csrc_dir.glob("_dcu_sol_attn*.so")))

    for so_path in candidates:
        try:
            spec = importlib.util.spec_from_file_location("_dcu_sol_attn", str(so_path))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _MODULE = mod
                _logger.info("Loaded _dcu_sol_attn from %s", so_path)
                return _MODULE
        except Exception as e:
            _logger.debug("Failed loading %s: %s", so_path, e)

    return None


def is_available() -> bool:
    return _get_module() is not None


def sol_attn_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    sink_out: torch.Tensor,
    sink_lse: torch.Tensor,
    lengths: torch.Tensor,
    routed_idx: torch.Tensor,
    routed_cnt: torch.Tensor,
    exact_mask: torch.Tensor,
    km: torch.Tensor,
    vm: torch.Tensor,
    log2_len: torch.Tensor,
    kb: torch.Tensor,
    sink_kv0: int,
    sink_kv1: int,
    sink_q0: int,
    sink_q1: int,
    log2s: float,
    max_routed: int,
    use_tail: bool,
    has_key_bias: bool,
    skip_sink_q: bool,
    has_sink_init: bool,
) -> None:
    mod = _get_module()
    if mod is None:
        raise RuntimeError("Native Wave64 Sol-Attn module is not available")

    mod.forward(
        q, k, v, out, sink_out, sink_lse,
        lengths, routed_idx, routed_cnt,
        exact_mask, km, vm, log2_len, kb,
        sink_kv0, sink_kv1, sink_q0, sink_q1,
        log2s, max_routed,
        use_tail, has_key_bias, skip_sink_q, has_sink_init,
    )


def sol_attn_int8_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    sink_out: torch.Tensor,
    sink_lse: torch.Tensor,
    lengths: torch.Tensor,
    routed_idx: torch.Tensor,
    routed_cnt: torch.Tensor,
    exact_mask: torch.Tensor,
    km: torch.Tensor,
    vm: torch.Tensor,
    log2_len: torch.Tensor,
    kb: torch.Tensor,
    sink_kv0: int,
    sink_kv1: int,
    sink_q0: int,
    sink_q1: int,
    log2s: float,
    max_routed: int,
    use_tail: bool,
    has_key_bias: bool,
    skip_sink_q: bool,
    has_sink_init: bool,
) -> None:
    mod = _get_module()
    if mod is None:
        raise RuntimeError("Native Wave64 Sol-Attn module is not available")

    mod.int8_forward(
        q, k, v, out, sink_out, sink_lse,
        lengths, routed_idx, routed_cnt,
        exact_mask, km, vm, log2_len, kb,
        sink_kv0, sink_kv1, sink_q0, sink_q1,
        log2s, max_routed,
        use_tail, has_key_bias, skip_sink_q, has_sink_init,
    )
