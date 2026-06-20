# YOLO 可视化训练工具 — 训练执行器
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Optional, List, Dict
from pathlib import Path

from utils.logger import logger
from core.custom_modules import register_custom_modules


class TrainStatus(str, Enum):
    IDLE = "空闲"
    RUNNING = "训练中"
    PAUSED = "已暂停"
    COMPLETED = "已完成"
    FAILED = "失败"
    STOPPED = "已停止"


@dataclass
class TrainConfig:
    """训练配置"""
    model_yaml: str = ""          # 模型 YAML 路径
    data_yaml: str = ""           # 数据集 data.yaml 路径
    project_name: str = "runs/train"
    epochs: int = 100
    batch_size: int = 16
    img_size: int = 640
    learning_rate: float = 0.01
    optimizer: str = "SGD"
    weight_decay: float = 0.0005
    momentum: float = 0.937
    warmup_epochs: float = 3.0
    device: str = "0"
    workers: int = 8
    pretrained: bool = True
    resume: bool = False
    augment: bool = True
    patience: int = 50
    amp: bool = True              # 混合精度
    close_mosaic: int = 10        # 最后 N 个 epoch 关闭 mosaic


@dataclass
class TrainProgress:
    """训练进度"""
    current_epoch: int = 0
    total_epochs: int = 100
    status: TrainStatus = TrainStatus.IDLE
    metrics: dict = field(default_factory=dict)
    elapsed_time: float = 0.0
    estimated_remaining: float = 0.0
    gpu_memory_used_mb: int = 0


class TrainRunner:
    """训练执行器 — 封装 ultralytics 训练 API，运行在独立线程"""

    def __init__(self):
        self._thread: Optional[threading.Thread] = None
        self._stop_flag = threading.Event()
        self._pause_flag = threading.Event()
        self._pause_flag.set()  # 初始不暂停
        self.progress = TrainProgress()
        self._callbacks: Dict[str, list] = {
            "on_epoch_end": [],
            "on_train_start": [],
            "on_train_end": [],
            "on_batch_end": [],
        }

    def on(self, event: str, callback: Callable):
        """注册回调"""
        if event in self._callbacks:
            self._callbacks[event].append(callback)

    def _fire_event(self, event: str, *args, **kwargs):
        """触发回调"""
        for cb in self._callbacks.get(event, []):
            try:
                cb(*args, **kwargs)
            except Exception as e:
                logger.error(f"回调 {event} 执行失败: {e}")

    def start(self, config: TrainConfig):
        """在后台线程中启动训练"""
        if self._thread and self._thread.is_alive():
            raise RuntimeError("已有训练任务在运行中")

        self._stop_flag.clear()
        self._pause_flag.set()
        self.progress = TrainProgress(total_epochs=config.epochs)

        self._thread = threading.Thread(
            target=self._train_thread,
            args=(config,),
            daemon=True,
            name="train-worker",
        )
        self._thread.start()

    def _train_thread(self, config: TrainConfig):
        """训练线程主函数"""
        model_name = Path(config.model_yaml).stem
        self.progress.status = TrainStatus.RUNNING
        self._fire_event("on_train_start", model_name)

        try:
            from ultralytics import YOLO

            # 注册自定义改进模块到 ultralytics 解析器
            registered = register_custom_modules()
            logger.info(f"已注册 {len(registered)} 个自定义模块")

            model = YOLO(config.model_yaml)

            # 构建 ultralytics 训练参数
            train_args = {
                "data": config.data_yaml,
                "epochs": config.epochs,
                "batch": config.batch_size,
                "imgsz": config.img_size,
                "lr0": config.learning_rate,
                "optimizer": config.optimizer,
                "weight_decay": config.weight_decay,
                "momentum": config.momentum,
                "warmup_epochs": config.warmup_epochs,
                "device": config.device,
                "workers": config.workers,
                "pretrained": config.pretrained,
                "resume": config.resume,
                "augment": config.augment,
                "patience": config.patience,
                "amp": config.amp,
                "close_mosaic": config.close_mosaic,
                "project": config.project_name,
                "name": model_name,
                "verbose": False,  # 关闭内置输出，我们用回调获取
                "exist_ok": True,
            }

            # 使用 ultralytics 训练，通过回调获取每个 epoch 的结果
            results = model.train(**train_args)

            self.progress.status = TrainStatus.COMPLETED
            self._fire_event("on_train_end", model_name, True, self._extract_results(results))

        except Exception as e:
            logger.error(f"训练失败: {e}", exc_info=True)
            self.progress.status = TrainStatus.FAILED
            self._fire_event("on_train_end", model_name, False, {"error": str(e)})

        finally:
            self._stop_flag.clear()

    def stop(self):
        """停止训练"""
        self.progress.status = TrainStatus.STOPPED
        self._stop_flag.set()
        self._pause_flag.set()

    def pause(self):
        """暂停训练"""
        self.progress.status = TrainStatus.PAUSED
        self._pause_flag.clear()

    def resume(self):
        """恢复训练"""
        self.progress.status = TrainStatus.RUNNING
        self._pause_flag.set()

    def get_progress(self) -> TrainProgress:
        """获取当前训练进度"""
        return self.progress

    def is_running(self) -> bool:
        return self.progress.status == TrainStatus.RUNNING

    @staticmethod
    def _extract_results(results) -> dict:
        """从 ultralytics 训练返回结果中提取关键指标"""
        if results is None:
            return {}
        try:
            res_dict = results.results_dict if hasattr(results, 'results_dict') else {}
            return {
                "mAP50": res_dict.get("metrics/mAP50(B)", 0),
                "mAP50_95": res_dict.get("metrics/mAP50-95(B)", 0),
                "precision": res_dict.get("metrics/precision(B)", 0),
                "recall": res_dict.get("metrics/recall(B)", 0),
                "best_epoch": getattr(results, 'best_epoch', 0),
            }
        except Exception:
            return {}
