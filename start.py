#!/usr/bin/env python3
# YOLO 可视化训练工具 — 一键启动脚本
import subprocess
import sys
import os


def check_python():
    """检查 Python 版本"""
    if sys.version_info < (3, 8):
        print("❌ 需要 Python 3.8 或更高版本")
        print(f"   当前版本: {sys.version}")
        sys.exit(1)
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")


def install_deps():
    """安装依赖（使用国内镜像加速）"""
    mirror = "https://pypi.tuna.tsinghua.edu.cn/simple"

    deps = [
        "ultralytics>=8.2.0",
        "PySide6>=6.6.0",
        "PyYAML>=6.0",
        "matplotlib>=3.8.0",
        "pandas>=2.2.0",
        "numpy>=1.26.0,<2.0.0",
        "opencv-python>=4.9.0",
        "pytorch-grad-cam>=1.5.0",
        "torch>=2.2.0",
        "torchvision>=0.17.0",
        "Pillow>=10.0.0",
        "psutil>=5.9.0",
        "pynvml>=11.0.0",
    ]

    print("📦 正在检查依赖...")
    for dep in deps:
        pkg_name = dep.split(">=")[0].split("<")[0].strip()
        try:
            __import__(pkg_name.replace("-", "_"))
        except ImportError:
            print(f"⏳ 安装 {pkg_name}...")
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-i", mirror, dep, "-q"],
                capture_output=True
            )
            if result.returncode != 0:
                print(f"⚠️  {pkg_name} 安装失败，尝试默认源...")
                subprocess.run([sys.executable, "-m", "pip", "install", dep, "-q"])

    print("✅ 依赖检查完成")


def check_torch_cuda():
    """检查 PyTorch CUDA 支持"""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            print(f"🎮 检测到 {gpu_count} 个 GPU")
            for i in range(gpu_count):
                print(f"   GPU[{i}]: {torch.cuda.get_device_name(i)}")
        else:
            print("🖥️ PyTorch CUDA 不可用，将使用 CPU 模式")
    except ImportError:
        print("⚠️ PyTorch 未安装")


def main():
    """主入口"""
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print("=" * 60)
    print("  YOLO 可视化训练工具 — 启动中...")
    print("=" * 60)

    check_python()
    install_deps()
    check_torch_cuda()

    print("🚀 启动 GUI...")
    from main import launch
    launch()


if __name__ == "__main__":
    main()
