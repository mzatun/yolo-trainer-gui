# YOLO 可视化训练工具 — FPS 性能基准测试
import time
from typing import Dict
import numpy as np
from utils.logger import logger


class FPSBenchmark:
    """FPS 性能测试引擎"""

    def __init__(self):
        self._warmup_iterations = 10
        self._test_iterations = 100

    def benchmark(self, model_path: str, device: str = "0",
                  img_size: int = 640, iterations: int = 100,
                  batch_size: int = 1, half: bool = False) -> Dict:
        """
        FPS 性能测试
        Returns:
            {
                "avg_fps": float, "min_fps": float, "max_fps": float,
                "median_fps": float, "avg_latency_ms": float,
                "device": str, "img_size": int, "model": str
            }
        """
        try:
            from ultralytics import YOLO
            import torch

            model = YOLO(model_path)
            if half and device != "cpu":
                model.model.half()

            # 使用随机张量模拟推理
            dummy_input = torch.randn(batch_size, 3, img_size, img_size)
            if device != "cpu" and torch.cuda.is_available():
                dummy_input = dummy_input.cuda()
                if half:
                    dummy_input = dummy_input.half()

            latencies = []

            # Warmup
            for _ in range(self._warmup_iterations):
                _ = model.model(dummy_input)

            # 测试
            if device != "cpu" and torch.cuda.is_available():
                torch.cuda.synchronize()

            for _ in range(iterations):
                start = time.perf_counter()
                _ = model.model(dummy_input)
                if device != "cpu" and torch.cuda.is_available():
                    torch.cuda.synchronize()
                end = time.perf_counter()
                latencies.append((end - start) * 1000)  # ms

            latencies = np.array(latencies)
            fps_values = 1000.0 / latencies

            result = {
                "avg_fps": round(float(np.mean(fps_values)), 1),
                "min_fps": round(float(np.min(fps_values)), 1),
                "max_fps": round(float(np.max(fps_values)), 1),
                "median_fps": round(float(np.median(fps_values)), 1),
                "avg_latency_ms": round(float(np.mean(latencies)), 2),
                "device": device,
                "img_size": img_size,
                "model": model_path,
                "half_precision": half,
                "batch_size": batch_size,
                "iterations": iterations,
            }

            logger.info(f"FPS 测试完成: avg={result['avg_fps']}fps, latency={result['avg_latency_ms']}ms")
            return result

        except Exception as e:
            logger.error(f"FPS 测试失败: {e}", exc_info=True)
            return {"error": str(e)}
