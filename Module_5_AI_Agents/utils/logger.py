"""Concise stderr-only logging helpers safe for stdio MCP servers."""

import logging
import sys


def get_logger(name: str, *, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted logger that never writes to stdout."""
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("%(levelname)s %(name)s %(message)s")
        )
        logger.addHandler(handler)
    return logger
