import logging

_logger = logging.getLogger("ComfyUI-DCU-Acceleration")

try:
    from .patches import apply_xformers_patch, apply_sdpa_patch, apply_kitchen_patch
    apply_xformers_patch()
    apply_sdpa_patch()
    apply_kitchen_patch()
    _logger.info("ComfyUI-DCU-Acceleration: all DCU runtime patches activated.")
except Exception as e:
    _logger.error("ComfyUI-DCU-Acceleration: initialization error: %s", e)

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
