import logging

_logger = logging.getLogger("ComfyUI-DCU-Acceleration.prestartup")

try:
    from .patches import apply_xformers_patch, apply_sdpa_patch
    apply_xformers_patch()
    apply_sdpa_patch()
    _logger.info("ComfyUI-DCU-Acceleration: prestartup hooks executed successfully.")
except Exception as e:
    _logger.warning("ComfyUI-DCU-Acceleration: prestartup hooks error: %s", e)
