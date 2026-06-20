# YOLO 可视化训练工具 — GPU 检测工具
from dataclasses import dataclass, field
from typing import List, Optional
from utils.logger import logger


@dataclass
class GPUInfo:
    """单张 GPU 完整信息"""
    index: int
    name: str
    vram_total_mb: int
    vram_free_mb: int
    compute_capability: str = "N/A"
    cuda_version: str = "N/A"
    driver_version: str = "N/A"


def detect_gpus_torch() -> List[GPUInfo]:
    """通过 PyTorch 检测 GPU"""
    gpus = []
    try:
        import torch
        if not torch.cuda.is_available():
            logger.info("PyTorch 未检测到可用 CUDA GPU")
            return gpus

        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            gpus.append(GPUInfo(
                index=i,
                name=props.name,
                vram_total_mb=total // (1024 * 1024),
                vram_free_mb=free // (1024 * 1024),
                compute_capability=f"{props.major}.{props.minor}",
                cuda_version=torch.version.cuda or "N/A",
            ))
            logger.info(f"检测到 GPU[{i}]: {props.name}, 显存 {total // (1024*1024)}MB")
    except Exception as e:
        logger.warning(f"PyTorch GPU 检测失败: {e}")
    return gpus


def detect_gpus_nvidia_smi() -> List[GPUInfo]:
    """通过 nvidia-smi 检测 GPU（备选方案）"""
    gpus = []
    try:
        import subprocess, re
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, encoding="utf-8"
        )
        for line in result.stdout.strip().split("\n"):
            if not line.strip():
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append(GPUInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    vram_total_mb=int(parts[2]),
                    vram_free_mb=int(parts[3]),
                    compute_capability=parts[4],
                ))
        logger.info(f"nvidia-smi 检测到 {len(gpus)} 个 GPU")
    except FileNotFoundError:
        logger.info("nvidia-smi 未找到（可能未安装 NVIDIA 驱动）")
    except Exception as e:
        logger.warning(f"nvidia-smi 检测失败: {e}")
    return gpus


def detect_gpus_pynvml() -> List[GPUInfo]:
    """通过 pynvml 检测 GPU（备选方案）"""
    gpus = []
    try:
        import pynvml
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8")
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpus.append(GPUInfo(
                index=i,
                name=name,
                vram_total_mb=memory.total // (1024 * 1024),
                vram_free_mb=memory.free // (1024 * 1024),
            ))
        pynvml.nvmlShutdown()
        logger.info(f"pynvml 检测到 {len(gpus)} 个 GPU")
    except ImportError:
        logger.debug("pynvml 未安装")
    except Exception as e:
        logger.warning(f"pynvml 检测失败: {e}")
    return gpus


def detect_all_gpus() -> List[GPUInfo]:
    """综合检测 GPU — 优先级: nvidia-smi > torch > pynvml
    
    对于双显卡笔记本（集显+独显），torch.cuda 可能只能看到一张卡，
    而 nvidia-smi 能准确检测所有 NVIDIA GPU。
    如果 PyTorch 是 CPU 版本，nvidia-smi 仍能正确检测硬件 GPU。
    """
    # 优先使用 nvidia-smi（最准确，特别对双显卡笔记本+CPU版PyTorch）
    gpus = detect_gpus_nvidia_smi()
    if gpus:
        # 用 torch 补充 CUDA 版本等信息（如果可用）
        torch_gpus = {g.index: g for g in detect_gpus_torch()}
        for gpu in gpus:
            if gpu.index in torch_gpus:
                gpu.cuda_version = torch_gpus[gpu.index].cuda_version
                gpu.compute_capability = torch_gpus[gpu.index].compute_capability
        return gpus

    # fallback: torch
    gpus = detect_gpus_torch()
    if gpus:
        return gpus

    # last resort: pynvml
    return detect_gpus_pynvml()


def get_nvidia_driver_version() -> str:
    """获取 NVIDIA 驱动版本"""
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, encoding="utf-8"
        )
        return result.stdout.strip().split("\n")[0].strip() if result.stdout.strip() else "N/A"
    except Exception:
        return "N/A"


def has_gpu() -> bool:
    """检查是否有可用的GPU"""
    return len(detect_all_gpus()) > 0
