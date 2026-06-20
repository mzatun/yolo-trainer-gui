# YOLO 可视化训练工具 — 全局配置
import os
from pathlib import Path

# ─── 项目路径 ───
PROJECT_ROOT = Path(__file__).parent.parent
MODELS_YAML_DIR = PROJECT_ROOT / "models_yaml"
RESOURCES_DIR = PROJECT_ROOT / "resources"

# ─── 用户数据目录 ───
USER_DATA_DIR = Path.home() / ".yolo_trainer"
USER_DATA_DIR.mkdir(parents=True, exist_ok=True)

# ─── 默认训练参数 ───
DEFAULT_EPOCHS = 100
DEFAULT_BATCH_SIZE = 16
DEFAULT_IMG_SIZE = 640
DEFAULT_LEARNING_RATE = 0.01
DEFAULT_OPTIMIZER = "SGD"
DEFAULT_DEVICE = "0"
DEFAULT_WORKERS = 8
DEFAULT_PATIENCE = 50

# ─── 数据库 ───
DATABASE_PATH = USER_DATA_DIR / "database.db"
DATABASE_URL = f"sqlite:///{DATABASE_PATH}"

# ─── 日志 ───
LOG_DIR = USER_DATA_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_LEVEL = "INFO"

# ─── 镜像源配置 ───
PIP_INDEX_URL = "https://pypi.tuna.tsinghua.edu.cn/simple"
PIP_EXTRA_INDEX_URL = "https://pypi.tuna.tsinghua.edu.cn/simple"

# ─── 应用信息 ───
APP_NAME = "YOLO 可视化训练工具"
APP_VERSION = "0.47"
APP_ORG = "YOLOTrainer"
WINDOW_TITLE = f"{APP_NAME} v{APP_VERSION}"
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 900

# ─── 环境检测 ───
DETECT_TIMEOUT = 10  # 环境检测超时（秒）
MIN_VRAM_MB = 1024   # 训练最低显存要求
MIN_DISK_GB = 10     # 训练最低磁盘要求
MIN_RAM_GB = 4       # 训练最低内存要求
