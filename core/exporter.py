# YOLO 可视化训练工具 — 模型导出器
from pathlib import Path
from typing import Optional
from config.constants import ExportFormat
from utils.logger import logger


class ModelExporter:
    """YOLO 模型导出器 — 支持 ONNX / TensorRT / OpenVINO / RKNN 等格式"""

    FORMAT_MAP = {
        ExportFormat.ONNX: {"format": "onnx", "ext": ".onnx"},
        ExportFormat.TENSORRT: {"format": "engine", "ext": ".engine"},
        ExportFormat.OPENVINO: {"format": "openvino", "ext": "_openvino_model"},
        ExportFormat.RKNN: {"format": "rknn", "ext": ".rknn"},
        ExportFormat.TFLITE: {"format": "tflite", "ext": ".tflite"},
        ExportFormat.COREML: {"format": "coreml", "ext": ".mlpackage"},
    }

    def export(self, model_path: str, fmt: ExportFormat,
               imgsz: int = 640, half: bool = False,
               dynamic: bool = True, simplify: bool = True,
               device: str = "0") -> Optional[str]:
        """导出模型为指定格式"""
        try:
            from ultralytics import YOLO
            model = YOLO(model_path)

            fmt_info = self.FORMAT_MAP.get(fmt)
            if not fmt_info:
                logger.error(f"不支持的导出格式: {fmt}")
                return None

            export_kwargs = {
                "format": fmt_info["format"],
                "imgsz": imgsz,
                "half": half,
                "device": device,
            }

            if fmt == ExportFormat.ONNX:
                export_kwargs["dynamic"] = dynamic
                export_kwargs["simplify"] = simplify

            export_path = model.export(**export_kwargs)

            if export_path:
                logger.info(f"模型导出成功: {export_path}")
                return str(export_path)
            else:
                logger.error("模型导出返回空路径")
                return None

        except Exception as e:
            logger.error(f"模型导出失败: {e}", exc_info=True)
            return None

    def get_export_info(self, model_path: str, fmt: ExportFormat) -> dict:
        """获取指定格式的导出信息"""
        info = {
            "model_path": model_path,
            "format": fmt.value,
            "output_ext": self.FORMAT_MAP.get(fmt, {}).get("ext", ".unknown"),
            "requirements": [],
        }

        format_reqs = {
            ExportFormat.ONNX: ["onnx", "onnxruntime"],
            ExportFormat.TENSORRT: ["tensorrt", "nvidia-tensorrt"],
            ExportFormat.OPENVINO: ["openvino"],
            ExportFormat.RKNN: ["rknn-toolkit2"],
            ExportFormat.TFLITE: ["tensorflow"],
            ExportFormat.COREML: ["coremltools"],
        }

        info["requirements"] = format_reqs.get(fmt, [])
        return info
