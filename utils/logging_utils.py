"""utils/logging_utils.py — Loguru-based logging setup."""
import sys
from datetime import datetime
from pathlib import Path

from loguru import logger


def setup_logging(log_dir: str = "results/logs", level: str = "INFO") -> None:
    """Configure loguru logger with file and console handlers.

    Args:
        log_dir: Directory to write log files.
        level: Logging level string.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_path = Path(log_dir) / f"run_{timestamp}.log"

    logger.remove()

    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
               "<level>{level: <8}</level> | "
               "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
               "{message}",
        colorize=True,
    )

    logger.add(
        str(log_path),
        rotation="100 MB",
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
               "{name}:{function}:{line} | {message}",
        encoding="utf-8",
    )

    logger.info(f"Logging initialized. Log file: {log_path}")


# FIX: main.py and train.py call setup_logger() but this module only defined setup_logging().
# Added this alias so both names work.
def setup_logger(log_file: str = "results/logs/run.log", level: str = "INFO") -> None:
    """Alias for setup_logging, accepting a full file path instead of a directory."""
    log_path = Path(log_file)
    setup_logging(log_dir=str(log_path.parent), level=level)
