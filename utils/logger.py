"""Shared loguru setup.

All modules call ``setup_logging()`` at import time to get a logger handle.
The first call configures the sink; subsequent calls are no-ops unless an
explicit level is passed (e.g. from ``app.py`` after reading config), in which
case the sink is re-installed at the new level.

Log format includes module:function:line to make debug output easy to jump to.
Use ``logger.bind(tag="MyTag")`` to add a logical category to a log line.
"""

from loguru import logger
import sys

_CONFIGURED_LEVEL: str | None = None


def setup_logging(level: str | None = None):
    """Configure loguru, idempotent across multi-module imports.

    Args:
        level: Log level (``"DEBUG"``, ``"INFO"``, ...). If ``None`` and the
            logger was already configured, the current setup is kept. If the
            logger has never been configured, defaults to ``"DEBUG"``.
    """
    global _CONFIGURED_LEVEL

    # First-time setup or explicit reconfiguration
    if level is None:
        if _CONFIGURED_LEVEL is not None:
            return logger  # already configured; do not re-add sinks
        level = "DEBUG"

    logger.remove()
    logger.add(
        sys.stderr,
        format=(
            "<green>{time:YYMMDD HH:mm:ss.SSS}</green> "
            "<level>{level: <5}</level> "
            "[<light-blue>{extra[tag]}</light-blue>] "
            "<cyan>{name}:{line}</cyan> "
            "<light-green>{message}</light-green>"
        ),
        level=level,
        enqueue=False,
        backtrace=False,
        diagnose=False,
    )
    # Ensure every log line has a `tag` (even when caller forgets .bind(tag=...))
    logger.configure(extra={"tag": "-"})
    _CONFIGURED_LEVEL = level
    return logger
