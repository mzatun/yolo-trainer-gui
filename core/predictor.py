# YOLO 可视化训练工具 — 推理执行器
from pathlib import Path
from typing import Optional, List
import numpy as np
import cv2
from utils.logger import logger


class Predictor:
    """图片/视频/摄像头推理执行器"""

    def __init__(self, model_path: str):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.model_path = model_path
        self._running = False

    def predict_image(self, image_path: str, conf: float = 0.25, iou: float = 0.45,
                      save: bool = True) -> Optional[np.ndarray]:
        """图片推理检测"""
        try:
            results = self.model.predict(
                source=image_path,
                conf=conf,
                iou=iou,
                save=save,
                verbose=False,
            )
            if results and len(results) > 0:
                return results[0].plot()
        except Exception as e:
            logger.error(f"图片推理失败: {e}")
        return None

    def predict_video(self, video_path: str, output_path: str,
                      conf: float = 0.25, iou: float = 0.45) -> bool:
        """视频推理检测"""
        try:
            self.model.predict(
                source=video_path,
                conf=conf,
                iou=iou,
                save=True,
                project=str(Path(output_path).parent),
                name=Path(output_path).stem,
                verbose=False,
            )
            return True
        except Exception as e:
            logger.error(f"视频推理失败: {e}")
            return False

    def predict_stream(self, camera_id: int = 0, conf: float = 0.25):
        """实时摄像头推理（生成器）"""
        cap = cv2.VideoCapture(camera_id)
        self._running = True

        while self._running:
            ret, frame = cap.read()
            if not ret:
                break
            try:
                results = self.model.predict(
                    source=frame,
                    conf=conf,
                    verbose=False,
                    stream=True,
                )
                for r in results:
                    yield r.plot()
            except Exception as e:
                logger.error(f"实时推理错误: {e}")
                break

        cap.release()

    def stop_stream(self):
        """停止摄像头推理"""
        self._running = False

    def predict_batch_images(self, image_paths: List[str], conf: float = 0.25) -> List[dict]:
        """批量图片推理"""
        results_list = []
        for img_path in image_paths:
            ann_image = self.predict_image(img_path, conf=conf, save=False)
            results_list.append({
                "path": img_path,
                "annotated": ann_image,
            })
        return results_list
