"""
pipelines/logger.py

Centralised logging setup for the project.
Provides a get_logger() factory that configures both
file and console handlers consistently across all modules.
"""

import logging
import logging.handlers
import os
from pathlib import Path


def get_logger(name: str, log_dir: str = "logs", level: int = logging.INFO) -> logging.Logger:
    """
    Return a named logger with console + rotating-file handlers.

    Args:
        name:    Logger name (usually __name__).
        log_dir: Directory where log files are written.
        level:   Logging level (default INFO).
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:          # avoid duplicate handlers on re-import
        return logger

    logger.setLevel(level)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # Rotating file handler (50 MB × 5 backups)
    log_path = os.path.join(log_dir, "training.log")
    fh = logging.handlers.RotatingFileHandler(
        log_path, maxBytes=50 * 1024 * 1024, backupCount=5
    )
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger
