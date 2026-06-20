# YOLO 可视化训练工具 — GradCAM 热力图引擎
# 修复：目标层选择 / YOLO 模型包装器 / class_idx 支持 / reshape_transform
from pathlib import Path
from typing import Optional, List, Dict
import numpy as np
import cv2
import torch
import torch.nn as nn
from utils.logger import logger


class _YOLOWrapper(nn.Module):
    """将 YOLO 检测模型包装为 GradCAM 兼容格式。

    GradCAM 要求 model.forward() 返回 (batch, num_classes) 张量，
    以便计算 output[:, class_idx] 的梯度。

    YOLO DetectionModel.forward() 返回 list[tensor]（多尺度检测输出），
    本包装器将其转换为 (batch, num_classes) 的最大类别分数张量。
    """
    def __init__(self, yolo_pytorch_model):
        super().__init__()
        self.m = yolo_pytorch_model
        self.m.eval()
        # 从模型读取类别数，默认 COCO 80 类
        self.nc = getattr(yolo_pytorch_model, 'nc', 80)

    def forward(self, x):
        # YOLO 推理模式返回 list[tensor]，每个 tensor 形状:
        #   (batch, anchors, 5 + num_classes)
        # 其中 columns [5:] 为类别分数
        with torch.enable_grad():
            out = self.m(x)

        if isinstance(out, list):
            batch_size = x.shape[0]
            device = x.device
            # 初始化为 -inf，逐层取 max
            max_scores = torch.full(
                (batch_size, self.nc), float('-inf'), device=device
            )
            for det in out:
                # det: (batch, anchors, 5+nc)
                class_scores = det[..., 5:]           # (batch, anchors, nc)
                class_scores = class_scores.max(dim=1)[0]  # (batch, nc)
                max_scores = torch.max(max_scores, class_scores)
            # 将从未检测到任何目标的类别从 -inf 钳位到 0.0
            max_scores = torch.clamp(max_scores, min=0.0)
            return max_scores  # (batch, nc)

        # 非 list 输出（罕见情况）直接返回
        return out


def _find_target_layer(pytorch_model):
    """为 YOLO 模型自动选择最佳 GradCAM 目标层。

    YOLOv8 架构（model.model 为 nn.Sequential）：
      [0]-[8]  : 主干网络 Backbone（Conv / C2f）
      [9]       : SPPF（主干输出，语义最强）
      [10]-[21] : 颈部 FPN + 检测头
      [22]      : Detect 层

    目标层选择策略：
      - 首选 [8] C2f：主干最后阶段，空间分辨率好，语义丰富
      - 备选 [9] SPPF：主干输出，语义最强但空间分辨率较低
      - 兜底：倒数第二层
    """
    model_seq = pytorch_model.model  # nn.Sequential

    # YOLOv8n 共 23 层，[8]=C2f [9]=SPPF 均在主干内
    if len(model_seq) >= 9:
        # [8] = 主干最后一个 C2f（空间分辨率高，最适合可视化）
        return model_seq[8]

    # 极简模型兜底
    return model_seq[-2]


class GradCAMEngine:
    """YOLO 模型 GradCAM 注意力热力图生成器。

    用法::

        engine = GradCAMEngine("yolov8n.pt", device="cuda")
        heatmap = engine.generate("test.jpg", output_path="heatmap.jpg")

    支持：
      - 自动选择目标层（YOLOv8/v9/v10/v11 通用）
      - 类别指定（class_idx）生成类别相关热力图
      - 多模型批量对比（batch_heatmaps）
    """

    def __init__(self, model_path: str, device: str = "cuda"):
        from ultralytics import YOLO
        self.yolo = YOLO(model_path)
        self.device = device
        self.model_path = model_path
        self.pytorch_model = self.yolo.model.to(device)
        self.pytorch_model.eval()
        self._target_layer = None
        # 从模型读取类别数（支持自定义数据集）
        self._num_classes = getattr(self.pytorch_model, 'nc', 80)

    def _get_target_layer(self):
        """获取 GradCAM 目标层（带缓存）。"""
        if self._target_layer is not None:
            return self._target_layer
        self._target_layer = _find_target_layer(self.pytorch_model)
        logger.info(
            f"GradCAM 目标层: {type(self._target_layer).__name__} "
            f"(类别数: {self._num_classes})"
        )
        return self._target_layer

    def generate(
        self,
        image_path: str,
        output_path: str = None,
        class_idx: int = None,
        alpha: float = 0.4,
    ) -> Optional[np.ndarray]:
        """生成 GradCAM 热力图。

        Parameters
        ----------
        image_path : str
            输入图像路径。
        output_path : str, optional
            热力图保存路径。为 None 时不保存。
        class_idx : int, optional
            目标类别索引。为 None 时取模型响应最强的类别。
        alpha : float
            热力图透明度（0=全热力图，1=全原图）。

        Returns
        -------
        np.ndarray | None
            RGB 热力图数组（float, 0~1），失败返回 None。
        """
        try:
            from pytorch_grad_cam import GradCAM
            from pytorch_grad_cam.utils.image import show_cam_on_image
            from pytorch_grad_cam.utils.model_targets import (
                ClassifierOutputTarget,
            )

            target_layer = self._get_target_layer()

            # 用包装器包裹 YOLO 模型，使其输出 (batch, nc) 张量
            wrapped_model = _YOLOWrapper(self.pytorch_model)

            cam = GradCAM(
                model=wrapped_model,
                target_layers=[target_layer],
                # 目标层在主干（单尺度），无需 reshape_transform
                reshape_transform=None,
            )

            # ---------- 图像预处理 ----------
            img = cv2.imread(image_path)
            if img is None:
                logger.error(f"无法读取图像: {image_path}")
                return None

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, (640, 640))
            # YOLO 归一化：除以 255，形状 (H, W, C) → (C, H, W) → (1, C, H, W)
            img_norm = img_resized.astype(np.float32) / 255.0
            input_tensor = torch.from_numpy(
                np.expand_dims(np.transpose(img_norm, (2, 0, 1)), axis=0)
            ).to(self.device)

            # ---------- 指定目标类别 ----------
            targets = None
            if class_idx is not None:
                if 0 <= class_idx < self._num_classes:
                    targets = [ClassifierOutputTarget(class_idx)]
                else:
                    logger.warning(
                        f"class_idx={class_idx} 超出范围 [0, {self._num_classes-1}]，"
                        f"将使用模型自动选择的类别"
                    )

            # ---------- 生成热力图 ----------
            grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
            grayscale_cam = grayscale_cam[0, :]  # (H, W)

            # ---------- 叠加到原图 ----------
            visualization = show_cam_on_image(
                img_resized / 255.0,
                grayscale_cam,
                use_rgb=True,
                image_weight=1.0 - alpha,
            )  # (H, W, 3), float, 0~1

            # ---------- 保存结果 ----------
            if output_path:
                vis_uint8 = (visualization * 255).astype(np.uint8)
                vis_bgr = cv2.cvtColor(vis_uint8, cv2.COLOR_RGB2BGR)
                cv2.imwrite(output_path, vis_bgr)
                logger.info(f"热力图已保存: {output_path}")

            return visualization

        except ImportError:
            logger.error(
                "grad-cam 未安装，无法生成热力图。"
                "请执行: pip install grad-cam"
            )
            return None
        except Exception as e:
            logger.error(f"热力图生成失败: {e}", exc_info=True)
            return None

    def batch_heatmaps(
        self,
        image_path: str,
        model_paths: List[str],
        output_dir: str = None,
    ) -> Dict[str, np.ndarray]:
        """多模型同图热力图对比。

        Parameters
        ----------
        image_path : str
            输入图像路径。
        model_paths : List[str]
            多个 YOLO 模型路径列表。
        output_dir : str, optional
            热力图输出目录。为 None 时不保存文件。

        Returns
        -------
        Dict[str, np.ndarray]
            键为模型路径，值为对应的热力图数组。
        """
        results = {}
        for mp in model_paths:
            try:
                engine = GradCAMEngine(mp, self.device)
                output = None
                if output_dir:
                    name = Path(mp).stem
                    output = str(Path(output_dir) / f"heatmap_{name}.jpg")
                heatmap = engine.generate(image_path, output_path=output)
                if heatmap is not None:
                    results[mp] = heatmap
            except Exception as e:
                logger.warning(f"模型 {mp} 热力图生成失败: {e}")
        return results
