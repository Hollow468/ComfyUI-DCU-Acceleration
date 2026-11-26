import logging

_logger = logging.getLogger("dcu_acceleration.patch_xformers")


def apply_xformers_patch() -> bool:
    """Enables xformers triton backend recognition on DCU."""
    try:
        import xformers

        xformers._has_cpp_library = True
        _logger.info(
            "dcu_xformers: xformers._has_cpp_library set to True (version %s)",
            getattr(xformers, "__version__", "?"),
        )
        return True
    except Exception as e:
        _logger.debug("dcu_xformers patch skipped: %s", e)
        return False
