# YOLO 可视化训练工具 — 日志工具
import logging
import sys
from pathlib import Path
from datetime import datetime
from config.settings import LOG_DIR, LOG_LEVEL


def setup_logger(name: str = "yolo_trainer") -> logging.Logger:
    """初始化日志系统，同时输出到文件和终端"""
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))

    if logger.handlers:
        return logger

    # 格式
    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 文件 handler（按日期命名）
    log_file = LOG_DIR / f"trainer_{datetime.now().strftime('%Y%m%d')}.log"
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # 终端 handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


# 全局 logger 实例
logger = setup_logger()
