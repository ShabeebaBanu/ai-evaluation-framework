"""
logger.py
Centralised logging via loguru.
"""
import sys
from pathlib import Path
from loguru import logger
from src.utils.config_loader import Config


def setup_logger() -> None:
    cfg = Config.get()
    log_dir = Path(cfg["logging"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    level = cfg["logging"].get("level", "INFO")

    logger.remove()
    logger.add(sys.stdout, level=level, colorize=True,
               format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level}</level> | {message}")
    logger.add(log_dir / "app.log", level=level, rotation="10 MB", retention="14 days",
               format="{time} | {level} | {message}")


setup_logger()
