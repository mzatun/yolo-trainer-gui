# YOLO 可视化训练工具 — 常量定义
from enum import Enum

class ImprovementType(Enum):
    """模型改进类型"""
    ATTENTION = "注意力机制"
    BACKBONE = "轻量化Backbone"
    NECK = "多尺度融合Neck"
    HEAD = "检测头优化"
    TRANSFORMER = "Transformer嵌入"
    LOSS = "损失函数改进"
    OTHER = "其他改进"

class TrainStatus(Enum):
    """训练状态"""
    IDLE = "空闲"
    RUNNING = "训练中"
    PAUSED = "已暂停"
    COMPLETED = "已完成"
    FAILED = "失败"
    STOPPED = "已停止"

class EnvSource(Enum):
    """环境信息来源"""
    AUTO_DETECT = "auto"
    MANUAL_INPUT = "manual"
    REMOTE_TEMPLATE = "remote"

class EnvGrade(Enum):
    """环境等级评估"""
    EXCELLENT = ("优秀", 24000)
    GOOD = ("良好", 12000)
    ADEQUATE = ("可用", 6000)
    MINIMAL = ("勉强", 2000)
    INSUFFICIENT = ("不足", 0)

    def __init__(self, label: str, min_vram_mb: int):
        self.label = label
        self.min_vram_mb = min_vram_mb

    @classmethod
    def from_vram(cls, vram_mb: int):
        # 从高到低排序（EXCELLENT → INSUFFICIENT）
        grades = sorted(cls, key=lambda g: g.min_vram_mb, reverse=True)
        for grade in grades:
            if vram_mb >= grade.min_vram_mb:
                return grade
        return cls.INSUFFICIENT

class ExportFormat(Enum):
    """模型导出格式"""
    ONNX = "onnx"
    TENSORRT = "engine"
    OPENVINO = "openvino"
    RKNN = "rknn"
    TFLITE = "tflite"
    COREML = "coreml"

# ─── VRAM → 推荐 Batch Size 映射表 ───
VRAM_BATCH_MAP = [
    (24000, 64),
    (16000, 32),
    (12000, 24),
    (8000, 16),
    (6000, 8),
    (4000, 4),
    (2000, 2),
    (0, 1),
]

# ─── VRAM → 推荐可用模型规模 ───
VRAM_SCALE_MAP = [
    (24000, ["n", "s", "m", "l", "x"]),
    (16000, ["n", "s", "m", "l"]),
    (12000, ["n", "s", "m", "l"]),
    (8000, ["n", "s", "m"]),
    (6000, ["n", "s"]),
    (4000, ["n"]),
    (2000, ["n"]),
    (0, ["n"]),
]

# ─── 模型规模选项 ───
MODEL_SCALES = ["n", "s", "m", "l", "x"]

# ─── 优化器选项 ───
OPTIMIZER_OPTIONS = ["SGD", "Adam", "AdamW", "RMSProp", "NAdam"]

# ─── 支持的图片格式 ───
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
