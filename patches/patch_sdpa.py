import glob
import logging
import os
import sysconfig
import weakref

import torch

_logger = logging.getLogger("dcu_acceleration.patch_sdpa")
_CAUSAL_MASK_CACHE = None

try:
    from ..ops.int8_attn import int8_flash_attn_func, is_available as _is_int8_avail
    _DCU_INT8_ATTN_AVAILABLE = _is_int8_avail()
except Exception:
    try:
        import dcu_int8_attn
        int8_flash_attn_func = dcu_int8_attn.int8_flash_attn_func
        _DCU_INT8_ATTN_AVAILABLE = True
    except Exception:
        _DCU_INT8_ATTN_AVAILABLE = False
        int8_flash_attn_func = None

_ENABLE_INT8_ATTN = os.environ.get("DCU_ENABLE_INT8_ATTN", "1").lower() not in ("0", "false", "no", "off")


def _locate_fa_so():
    env = os.environ.get("FA_SO_PATH")
    if env and os.path.isfile(env):
        return env
    for key in ("purelib", "platlib"):
        site = sysconfig.get_paths().get(key)
        if not site or not os.path.isdir(site):
            continue
        hits = glob.glob(os.path.join(site, "flash_attn_2_cuda*.so"))
        if hits:
            return hits[0]
    return None


def _is_causal_mask(mask: torch.Tensor, seq_q: int, seq_k: int) -> bool:
    global _CAUSAL_MASK_CACHE
    if mask.ndim != 4 or mask.shape != (1, 1, seq_q, seq_k) or seq_q != seq_k or seq_q <= 1:
        return False

    if _CAUSAL_MASK_CACHE is not None:
        cached_ref, cached_val = _CAUSAL_MASK_CACHE
        if cached_ref() is mask:
            return cached_val

    m2d = mask[0, 0]
    if m2d[0, 0].item() != 0.0 or m2d[-1, -1].item() != 0.0 or m2d[-1, 0].item() != 0.0:
        _CAUSAL_MASK_CACHE = (weakref.ref(mask), False)
        return False
    if m2d[0, -1].item() >= -100.0:
        _CAUSAL_MASK_CACHE = (weakref.ref(mask), False)
        return False

    neg_inf = m2d[0, -1]
    expected = torch.full((seq_q, seq_k), neg_inf, dtype=m2d.dtype, device=m2d.device).triu_(diagonal=1)
    is_causal = torch.equal(m2d, expected)
    _CAUSAL_MASK_CACHE = (weakref.ref(mask), is_causal)
    return is_causal


def _patch_comfy_sdpa():
    try:
        import comfy.ops
    except ImportError:
        return

    if getattr(comfy.ops.scaled_dot_product_attention, "_dcu_sdpa_patched", False):
        return

    orig_sdpa = comfy.ops.scaled_dot_product_attention
    chunk_threshold_bytes = 256 * 1024 * 1024
    chunk_size = 512

    def dcu_scaled_dot_product_attention(q, k, v, *args, **kwargs):
        attn_mask = args[0] if len(args) > 0 else kwargs.get("attn_mask")
        dropout_p = args[1] if len(args) > 1 else kwargs.get("dropout_p", 0.0)
        is_causal = args[2] if len(args) > 2 else kwargs.get("is_causal", False)
        enable_gqa = kwargs.get("enable_gqa", False)

        if (
            _DCU_INT8_ATTN_AVAILABLE
            and _ENABLE_INT8_ATTN
            and q.is_cuda
            and q.ndim == 4
            and q.shape[-1] == 128
            and k.shape[-1] == 128
            and v.shape[-1] == 128
            and q.shape[1] == k.shape[1] == v.shape[1]
            and q.shape[2] == k.shape[2] == v.shape[2]
            and attn_mask is None
            and not is_causal
            and dropout_p == 0.0
            and q.dtype in (torch.bfloat16, torch.float16)
            and k.dtype == q.dtype
            and v.dtype == q.dtype
        ):
            try:
                scale_val = kwargs.get("scale", None)
                if scale_val is None and len(args) > 3:
                    scale_val = args[3]
                return int8_flash_attn_func(
                    q, k, v, softmax_scale=scale_val, tensor_layout="HND"
                )
            except Exception as e:
                _logger.warning("dcu_int8_attn failed, falling back: %s", e)

        if (
            attn_mask is not None
            and not is_causal
            and q.is_cuda
            and q.ndim == 4
            and k.ndim == 4
        ):
            seq_q = q.shape[1]
            seq_k = k.shape[1]
            if _is_causal_mask(attn_mask, seq_q, seq_k):
                new_kwargs = dict(kwargs)
                new_kwargs["is_causal"] = True
                new_kwargs["attn_mask"] = None
                new_args = list(args)
                if len(new_args) > 0:
                    new_args[0] = None
                if len(new_args) > 2:
                    new_args[2] = True
                return orig_sdpa(q, k, v, *new_args, **new_kwargs)

        if (
            q.is_cuda
            and q.ndim == 4
            and k.ndim == 4
            and not is_causal
            and not enable_gqa
            and dropout_p == 0.0
        ):
            b, seq_q, heads, dim = q.shape
            _, seq_k, _, _ = k.shape
            score_bytes = b * heads * seq_q * seq_k * q.element_size()
            if score_bytes > chunk_threshold_bytes:
                needs_chunking = False
                if attn_mask is not None:
                    needs_chunking = True
                elif q.dtype == torch.float32:
                    needs_chunking = True
                elif dim not in (64, 128, 256):
                    needs_chunking = True

                if needs_chunking:
                    out = torch.empty_like(q)
                    for start in range(0, seq_q, chunk_size):
                        end = min(start + chunk_size, seq_q)
                        q_chunk = q[:, start:end, :, :]
                        chunk_kwargs = dict(kwargs)
                        chunk_args = list(args)
                        if attn_mask is not None and attn_mask.ndim >= 2 and attn_mask.shape[-2] == seq_q:
                            m_chunk = attn_mask[..., start:end, :]
                            if len(chunk_args) > 0:
                                chunk_args[0] = m_chunk
                            else:
                                chunk_kwargs["attn_mask"] = m_chunk
                        out[:, start:end, :, :] = orig_sdpa(q_chunk, k, v, *chunk_args, **chunk_kwargs)
                    return out

        return orig_sdpa(q, k, v, *args, **kwargs)

    dcu_scaled_dot_product_attention._dcu_sdpa_patched = True
    comfy.ops.scaled_dot_product_attention = dcu_scaled_dot_product_attention
    _logger.info("Patched comfy.ops.scaled_dot_product_attention for DCU")

    try:
        import comfy.ldm.modules.attention as _attn
        import comfy.model_management as _mm
        _mm.ENABLE_PYTORCH_ATTENTION = True
        if _attn.optimized_attention in (_attn.attention_sub_quad, _attn.attention_split, _attn.attention_basic):
            _attn.optimized_attention = _attn.attention_pytorch
            _attn.optimized_attention_masked = _attn.attention_pytorch
            _logger.info("Routed optimized_attention to attention_pytorch")
    except Exception as e:
        _logger.debug("attention module patch skipped: %s", e)


def apply_sdpa_patch():
    fa_so = _locate_fa_so()
    if fa_so:
        os.environ.setdefault("FA_SO_PATH", fa_so)
        if torch.cuda.is_available():
            torch.backends.cuda.enable_flash_sdp(True)
        _logger.info("Flash attention enabled with FA_SO_PATH=%s", fa_so)
    else:
        _logger.warning("flash_attn_2_cuda*.so not found")

    _patch_comfy_sdpa()
