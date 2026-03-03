"""
Centralized logging configuration.
All modules should call ``get_logger(__name__)`` instead of ``print()``.
"""

import logging
import sys
from pathlib import Path
from typing import Optional

_CONFIGURED = False


def setup_logging(
    log_dir: Optional[Path] = None,
    log_level: str = "INFO",
    log_filename: str = "dr_system.log",
) -> None:
    """
    Configure root logger with console + file handlers.

    Args:
        log_dir: Directory for the log file. Created if absent.
        log_level: Logging level string (DEBUG / INFO / WARNING / ERROR).
        log_filename: Name of the log file.
    """
    global _CONFIGURED
    if _CONFIGURED:
        return

    from config import LOG_DIR, LOG_LEVEL  # lazy to avoid circular import

    log_dir = log_dir or LOG_DIR
    log_level = log_level or LOG_LEVEL
    log_dir.mkdir(parents=True, exist_ok=True)

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(log_dir / log_filename, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    ch.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.addHandler(fh)
    root.addHandler(ch)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a module-level logger, ensuring setup has run."""
    setup_logging()
    return logging.getLogger(name)
