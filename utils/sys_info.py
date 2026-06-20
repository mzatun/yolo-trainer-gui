# YOLO 可视化训练工具 — 系统信息采集工具
import os
import shutil
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional
from utils.logger import logger


@dataclass
class DiskInfo:
    """磁盘信息"""
    mount_point: str
    total_gb: float
    free_gb: float
    used_gb: float
    is_ssd: bool = False

    @property
    def usage_percent(self) -> float:
        return (self.used_gb / self.total_gb * 100) if self.total_gb > 0 else 0


def _get_cpu_model() -> str:
    """获取 CPU 型号"""
    import platform
    try:
        return platform.processor() or "Unknown CPU"
    except Exception:
        return "Unknown CPU"


def get_cpu_info() -> dict:
    """获取 CPU 和内存信息"""
    import psutil

    cpu_info = {
        "model": _get_cpu_model(),
        "physical_cores": psutil.cpu_count(logical=False) or 1,
        "logical_cores": psutil.cpu_count(logical=True) or 1,
        "usage_percent": psutil.cpu_percent(interval=0.5),
    }

    mem = psutil.virtual_memory()
    cpu_info["ram_total_gb"] = round(mem.total / (1024 ** 3), 1)
    cpu_info["ram_free_gb"] = round(mem.available / (1024 ** 3), 1)
    cpu_info["ram_used_gb"] = round(mem.used / (1024 ** 3), 1)
    cpu_info["ram_percent"] = mem.percent

    return cpu_info


def get_disk_info(path: str = None) -> List[DiskInfo]:
    """获取磁盘信息"""
    if path is None:
        path = str(Path.cwd())

    drives = set()
    disks = []

    # 收集所有要检查的盘符/挂载点
    if os.name == "nt":
        import string
        for letter in string.ascii_uppercase:
            drive = f"{letter}:\\"
            if os.path.exists(drive):
                drives.add(drive)
    else:
        drives.add("/")

    for drive in drives:
        try:
            usage = shutil.disk_usage(drive)
            disk = DiskInfo(
                mount_point=drive,
                total_gb=round(usage.total / (1024 ** 3), 1),
                free_gb=round(usage.free / (1024 ** 3), 1),
                used_gb=round(usage.used / (1024 ** 3), 1),
            )
            disks.append(disk)
        except OSError:
            continue

    return disks


def get_workspace_disk(path: str = None) -> Optional[DiskInfo]:
    """获取工作空间所在磁盘的信息"""
    if path is None:
        path = str(Path.cwd())
    try:
        usage = shutil.disk_usage(path)
        return DiskInfo(
            mount_point=path,
            total_gb=round(usage.total / (1024 ** 3), 1),
            free_gb=round(usage.free / (1024 ** 3), 1),
            used_gb=round(usage.used / (1024 ** 3), 1),
        )
    except OSError as e:
        logger.warning(f"获取磁盘信息失败: {e}")
        return None


def get_software_versions() -> dict:
    """获取关键软件版本信息"""
    versions = {
        "python_version": "",
        "pytorch_version": "",
        "cuda_available": False,
        "cuda_version": "N/A",
        "cudnn_version": "N/A",
        "ultralytics_version": "N/A",
        "opencv_version": "N/A",
    }

    import sys
    versions["python_version"] = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

    try:
        import torch
        versions["pytorch_version"] = torch.__version__
        versions["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            versions["cuda_version"] = torch.version.cuda or "N/A"
            versions["cudnn_version"] = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else "N/A"
    except ImportError:
        versions["pytorch_version"] = "未安装"

    try:
        import ultralytics
        versions["ultralytics_version"] = ultralytics.__version__
    except ImportError:
        versions["ultralytics_version"] = "未安装"

    try:
        import cv2
        versions["opencv_version"] = cv2.__version__
    except ImportError:
        versions["opencv_version"] = "未安装"

    return versions
