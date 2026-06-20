# YOLO 可视化训练工具 — 环境检测引擎
from dataclasses import dataclass, field
from typing import List, Optional
from datetime import datetime

from config.constants import EnvSource, EnvGrade
from utils.logger import logger
from utils.gpu_detector import detect_all_gpus, get_nvidia_driver_version, GPUInfo
from utils.sys_info import get_cpu_info, get_workspace_disk, get_software_versions, DiskInfo


@dataclass
class CPUInfo:
    """CPU 信息"""
    model: str = "Unknown"
    physical_cores: int = 1
    logical_cores: int = 1
    ram_total_gb: float = 0.0
    ram_free_gb: float = 0.0


@dataclass
class SoftwareEnv:
    """软件环境信息"""
    python_version: str = ""
    pytorch_version: str = "未安装"
    cuda_available: bool = False
    cuda_version: str = "N/A"
    cudnn_version: str = "N/A"
    ultralytics_version: str = "未安装"
    opencv_version: str = "未安装"


@dataclass
class EnvironmentProfile:
    """完整环境档案"""
    id: Optional[int] = None
    name: str = "默认环境"
    source: str = "auto"  # auto / manual / remote
    created_at: str = ""
    updated_at: str = ""

    # 硬件
    gpus: List[GPUInfo] = field(default_factory=list)
    cpu: Optional[CPUInfo] = None
    disk: Optional[DiskInfo] = None
    software: Optional[SoftwareEnv] = None

    # 评估
    env_grade: str = "可用"
    total_vram_mb: int = 0
    can_train: bool = True
    warnings: List[str] = field(default_factory=list)

    # 推荐
    recommended_batch_size: int = 16
    recommended_img_size: int = 640
    recommended_workers: int = 4
    recommended_device: str = "cpu"
    use_amp: bool = False
    recommended_model_scales: List[str] = field(default_factory=list)


class EnvironmentDetector:
    """硬件/软件环境检测引擎"""

    def detect_all(self) -> EnvironmentProfile:
        """一键全量检测"""
        logger.info("开始全量环境检测...")
        profile = EnvironmentProfile(source=EnvSource.AUTO_DETECT.value)
        profile.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 1. GPU
        profile.gpus = detect_all_gpus()
        if profile.gpus:
            profile.total_vram_mb = sum(g.vram_total_mb for g in profile.gpus)
        else:
            profile.total_vram_mb = 0

        # 2. CPU / RAM
        cpu_raw = get_cpu_info()
        profile.cpu = CPUInfo(
            model=cpu_raw.get("model", "Unknown"),
            physical_cores=cpu_raw.get("physical_cores", 1),
            logical_cores=cpu_raw.get("logical_cores", 1),
            ram_total_gb=cpu_raw.get("ram_total_gb", 0),
            ram_free_gb=cpu_raw.get("ram_free_gb", 0),
        )

        # 3. 磁盘
        profile.disk = get_workspace_disk()

        # 4. 软件
        sw = get_software_versions()
        profile.software = SoftwareEnv(
            python_version=sw.get("python_version", ""),
            pytorch_version=sw.get("pytorch_version", "未安装"),
            cuda_available=sw.get("cuda_available", False),
            cuda_version=sw.get("cuda_version", "N/A"),
            cudnn_version=sw.get("cudnn_version", "N/A"),
            ultralytics_version=sw.get("ultralytics_version", "未安装"),
            opencv_version=sw.get("opencv_version", "未安装"),
        )

        # 补充 driver 版本
        if profile.gpus:
            driver_ver = get_nvidia_driver_version()
            for gpu in profile.gpus:
                if gpu.driver_version == "N/A":
                    gpu.driver_version = driver_ver

        logger.info(f"环境检测完成: GPU={len(profile.gpus)}个, VRAM={profile.total_vram_mb}MB, "
                     f"CPU={profile.cpu.logical_cores}核, RAM={profile.cpu.ram_total_gb}GB")
        return profile

    def evaluate(self, profile: EnvironmentProfile) -> EnvironmentProfile:
        """评估环境等级 + 生成警告"""
        vram = profile.total_vram_mb

        # 评级
        grade = EnvGrade.from_vram(vram)
        profile.env_grade = grade.label

        # 基本判定
        profile.can_train = True
        if vram < 2000 and not profile.gpus and profile.software and profile.software.cuda_available:
            profile.can_train = False  # 仅有 torch-cuda 但无实体 GPU 的奇怪情况

        # 生成警告
        profile.warnings = []

        if vram < 2000:
            profile.warnings.append(
                "⚠️ 显存严重不足 (< 2GB)，训练将非常缓慢且容易 OOM。\n"
                "    建议：1) 使用云端 GPU；2) 仅使用 yolov8n；3) batch_size 设为 1"
            )

        if not profile.gpus:
            profile.warnings.append(
                "⚠️ 未检测到 GPU，将使用 CPU 训练。\n"
                "    CPU 训练速度约为 GPU 的 1/50-1/100，不建议训练超过 10 个 epoch。"
            )

        if profile.disk and profile.disk.free_gb < 10:
            profile.warnings.append(
                "⚠️ 磁盘可用空间不足 10GB，数据集 + 训练权重可能需要 20GB+。"
            )

        if vram < 4000 and vram >= 2000:
            profile.warnings.append(
                "⚠️ 显存较低 (2-4GB)，仅推荐使用 yolov8n 模型，batch_size 建议设为 2。"
            )

        if profile.software and not profile.software.cuda_available and profile.gpus:
            profile.warnings.append(
                "⚠️ 检测到 GPU 硬件，但 PyTorch 未启用 CUDA。\n"
                "    请安装 CUDA 版本的 PyTorch: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
            )

        if profile.software and profile.software.ultralytics_version == "未安装":
            profile.warnings.append("⚠️ ultralytics 未安装，请运行: pip install ultralytics")

        return profile

    def build_from_template(self, params: dict) -> EnvironmentProfile:
        """从用户手动填写的参数构建 EnvironmentProfile"""
        profile = EnvironmentProfile(
            name=params.get("name", "手动方案"),
            source=EnvSource.MANUAL_INPUT.value,
            created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

        # GPU
        if params.get("gpu_name") or params.get("vram_mb"):
            gpu = GPUInfo(
                index=0,
                name=params.get("gpu_name", "User-Specified GPU"),
                vram_total_mb=params.get("vram_mb", 0),
                vram_free_mb=params.get("vram_mb", 0),
                cuda_version=params.get("cuda_version", "N/A"),
            )
            profile.gpus = [gpu]
            profile.total_vram_mb = gpu.vram_total_mb

        # CPU
        profile.cpu = CPUInfo(
            model=params.get("cpu_model", "User-Specified CPU"),
            logical_cores=params.get("cpu_cores", 4),
            physical_cores=params.get("cpu_cores", 4),
            ram_total_gb=params.get("ram_gb", 8),
        )

        # Disk
        profile.disk = DiskInfo(
            mount_point=params.get("workspace", "/"),
            total_gb=params.get("disk_total_gb", 100),
            free_gb=params.get("disk_free_gb", 50),
            used_gb=params.get("disk_total_gb", 100) - params.get("disk_free_gb", 50),
        )

        # Software
        profile.software = SoftwareEnv(
            python_version=params.get("python_version", ""),
            pytorch_version=params.get("pytorch_version", ""),
            cuda_available=params.get("cuda_available", bool(profile.gpus)),
        )

        return profile

    def quick_check(self) -> dict:
        """快速检查：返回摘要（用于状态栏等场景）"""
        profile = self.detect_all()
        profile = self.evaluate(profile)

        gpu_name = profile.gpus[0].name if profile.gpus else "CPU Only"
        vram = f"{profile.total_vram_mb // 1024}GB" if profile.total_vram_mb >= 1024 else f"{profile.total_vram_mb}MB"

        return {
            "gpu_name": gpu_name,
            "vram": vram,
            "vram_mb": profile.total_vram_mb,
            "grade": profile.env_grade,
            "can_train": profile.can_train,
            "gpu_count": len(profile.gpus),
            "warnings": profile.warnings,
        }
