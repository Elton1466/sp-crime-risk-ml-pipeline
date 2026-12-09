"""Structured colored console logging utilities for the pipeline package."""

from __future__ import annotations

import logging
from pathlib import Path
import sys

import colorlog

_CONSOLE_FORMAT = (
    "%(log_color)s%(asctime)s - %(name)s - %(levelname)s - %(message)s%(reset)s"
)
_FILE_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)


def setup_logger(
    level: int = logging.INFO,
    log_file: str | Path | None = None,
    *,
    logger_name: str = "modules",
) -> logging.Logger:
    """Configure and return a package-scoped logger without clearing unrelated root handlers."""
    target_logger = logging.getLogger(logger_name)
    target_logger.setLevel(level)

    for handler in list(target_logger.handlers):
        target_logger.removeHandler(handler)
        handler.close()

    console_handler = colorlog.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(colorlog.ColoredFormatter(_CONSOLE_FORMAT))
    target_logger.addHandler(console_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(logging.Formatter(_FILE_FORMAT))
        target_logger.addHandler(file_handler)

    target_logger.propagate = False
    return target_logger
