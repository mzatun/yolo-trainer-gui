# YOLO 可视化训练工具 — 模型工具箱标签页
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QGroupBox, QRadioButton, QButtonGroup, QDoubleSpinBox,
    QCheckBox, QComboBox, QFileDialog, QMessageBox,
    QSplitter, QFrame, QLineEdit,
)
from PySide6.QtCore import Qt
from pathlib import Path

from core.predictor import Predictor
from core.grad_cam import GradCAMEngine
from core.fps_benchmark import FPSBenchmark
from core.exporter import ModelExporter, ExportFormat
from utils.logger import logger


class ToolboxTab(QWidget):
    """模型工具箱标签页"""

    def __init__(self):
        super().__init__()
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        # 标题
        title = QLabel("🧰 模型工具箱 — 推理检测 / 热力图 / 性能测试 / 模型导出")
        title.setStyleSheet("font-size: 15px; font-weight: 600; padding: 4px 0;")
        layout.addWidget(title)

        # ─── 模型选择（共享） ───
        model_group = QGroupBox("选择模型")
        model_layout = QHBoxLayout(model_group)
        self.txt_model = QLineEdit()
        self.txt_model.setPlaceholderText("选择 .pt 模型文件...")
        model_layout.addWidget(self.txt_model)
        btn_browse_pt = QPushButton("浏览...")
        btn_browse_pt.setObjectName("btn_secondary")
        btn_browse_pt.clicked.connect(lambda: self._browse_file(self.txt_model, "选择模型文件", "模型文件 (*.pt)"))
        model_layout.addWidget(btn_browse_pt)
        layout.addWidget(model_group)

        # ─── 推理检测 ───
        infer_group = QGroupBox("🔍 推理检测")
        infer_layout = QVBoxLayout(infer_group)

        # 输入类型
        input_layout = QHBoxLayout()
        self.rb_image = QRadioButton("图片")
        self.rb_video = QRadioButton("视频")
        self.rb_image.setChecked(True)
        self.infer_mode = QButtonGroup()
        self.infer_mode.addButton(self.rb_image, 0)
        self.infer_mode.addButton(self.rb_video, 1)
        input_layout.addWidget(self.rb_image)
        input_layout.addWidget(self.rb_video)
        input_layout.addStretch()
        infer_layout.addLayout(input_layout)

        # 文件选择 + 参数
        file_layout = QHBoxLayout()
        self.txt_infer_file = QLineEdit()
        self.txt_infer_file.setPlaceholderText("选择图片或视频文件...")
        file_layout.addWidget(self.txt_infer_file)
        btn_browse_infer = QPushButton("浏览...")
        btn_browse_infer.setObjectName("btn_secondary")
        btn_browse_infer.clicked.connect(self._browse_infer_file)
        file_layout.addWidget(btn_browse_infer)
        infer_layout.addLayout(file_layout)

        param_layout = QHBoxLayout()
        param_layout.addWidget(QLabel("置信度:"))
        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.01, 1.0)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.25)
        param_layout.addWidget(self.spin_conf)
        param_layout.addWidget(QLabel("IoU:"))
        self.spin_iou = QDoubleSpinBox()
        self.spin_iou.setRange(0.01, 1.0)
        self.spin_iou.setSingleStep(0.05)
        self.spin_iou.setValue(0.45)
        param_layout.addWidget(self.spin_iou)
        param_layout.addStretch()

        self.btn_infer = QPushButton("▶️ 开始推理")
        self.btn_infer.clicked.connect(self._run_inference)
        param_layout.addWidget(self.btn_infer)
        infer_layout.addLayout(param_layout)

        self.lbl_infer_status = QLabel("")
        infer_layout.addWidget(self.lbl_infer_status)

        layout.addWidget(infer_group)

        # ─── 热力图 ───
        heatmap_group = QGroupBox("🔥 Grad-CAM 热力图")
        heatmap_layout = QVBoxLayout(heatmap_group)

        hm_file_layout = QHBoxLayout()
        self.txt_heatmap_image = QLineEdit()
        self.txt_heatmap_image.setPlaceholderText("选择图片...")
        hm_file_layout.addWidget(self.txt_heatmap_image)
        btn_browse_hm = QPushButton("浏览...")
        btn_browse_hm.setObjectName("btn_secondary")
        btn_browse_hm.clicked.connect(lambda: self._browse_file(self.txt_heatmap_image, "选择图片", "图片 (*.jpg *.png *.bmp)"))
        hm_file_layout.addWidget(btn_browse_hm)
        heatmap_layout.addLayout(hm_file_layout)

        hm_btn_layout = QHBoxLayout()
        self.btn_heatmap = QPushButton("🔥 生成热力图")
        self.btn_heatmap.clicked.connect(self._generate_heatmap)
        hm_btn_layout.addWidget(self.btn_heatmap)
        hm_btn_layout.addStretch()
        heatmap_layout.addLayout(hm_btn_layout)

        self.lbl_heatmap_status = QLabel("")
        heatmap_layout.addWidget(self.lbl_heatmap_status)

        layout.addWidget(heatmap_group)

        # ─── 性能测试 & 模型导出 ───
        perf_group = QGroupBox("⚡ 性能测试 & 模型导出")
        perf_layout = QHBoxLayout(perf_group)

        # FPS 测试
        fps_layout = QVBoxLayout()
        fps_layout.addWidget(QLabel("<b>FPS 测试</b>"))
        fps_dev_layout = QHBoxLayout()
        self.cb_fps_device = QComboBox()
        self.cb_fps_device.addItems(["0", "cpu"])
        fps_dev_layout.addWidget(QLabel("设备:"))
        fps_dev_layout.addWidget(self.cb_fps_device)
        fps_layout.addLayout(fps_dev_layout)
        self.btn_fps = QPushButton("⚡ 测速")
        self.btn_fps.clicked.connect(self._run_fps_benchmark)
        fps_layout.addWidget(self.btn_fps)
        self.lbl_fps_result = QLabel("")
        fps_layout.addWidget(self.lbl_fps_result)
        fps_layout.addStretch()
        perf_layout.addLayout(fps_layout)

        # 分隔线
        line = QFrame()
        line.setFrameShape(QFrame.VLine)
        line.setStyleSheet("color: #dadce0;")
        perf_layout.addWidget(line)

        # 模型导出
        export_layout = QVBoxLayout()
        export_layout.addWidget(QLabel("<b>模型导出</b>"))
        self.cb_onnx = QCheckBox("ONNX")
        self.cb_trt = QCheckBox("TensorRT")
        self.cb_ov = QCheckBox("OpenVINO")
        for cb in [self.cb_onnx, self.cb_trt, self.cb_ov]:
            export_layout.addWidget(cb)
        self.btn_export = QPushButton("📤 导出模型")
        self.btn_export.clicked.connect(self._export_model)
        export_layout.addWidget(self.btn_export)
        self.lbl_export_status = QLabel("")
        export_layout.addWidget(self.lbl_export_status)
        export_layout.addStretch()
        perf_layout.addLayout(export_layout)

        layout.addWidget(perf_group)
        layout.addStretch()

    # ─── 文件选择 ───

    def _browse_file(self, line_edit: QLineEdit, title: str, filter_str: str):
        path, _ = QFileDialog.getOpenFileName(self, title, "", filter_str)
        if path:
            line_edit.setText(path)

    def _browse_infer_file(self):
        if self.rb_video.isChecked():
            filt = "视频文件 (*.mp4 *.avi *.mov)"
        else:
            filt = "图片文件 (*.jpg *.png *.bmp)"
        self._browse_file(self.txt_infer_file, "选择输入文件", filt)

    # ─── 推理 ───

    def _run_inference(self):
        model_path = self.txt_model.text().strip()
        input_path = self.txt_infer_file.text().strip()

        if not model_path or not input_path:
            QMessageBox.warning(self, "参数缺失", "请选择模型文件和输入文件")
            return

        try:
            predictor = Predictor(model_path)
            is_video = self.rb_video.isChecked()
            conf = self.spin_conf.value()
            iou = self.spin_iou.value()

            if is_video:
                output = str(Path(input_path).parent / f"result_{Path(input_path).stem}.mp4")
                success = predictor.predict_video(input_path, output, conf=conf, iou=iou)
                if success:
                    self.lbl_infer_status.setText(f"✅ 视频推理完成 → {output}")
                else:
                    self.lbl_infer_status.setText("❌ 视频推理失败")
            else:
                result = predictor.predict_image(input_path, conf=conf, iou=iou)
                if result is not None:
                    self.lbl_infer_status.setText("✅ 图片推理完成")
                else:
                    self.lbl_infer_status.setText("❌ 图片推理失败")
        except Exception as e:
            self.lbl_infer_status.setText(f"❌ 推理失败: {e}")

    # ─── 热力图 ───

    def _generate_heatmap(self):
        model_path = self.txt_model.text().strip()
        image_path = self.txt_heatmap_image.text().strip()

        if not model_path or not image_path:
            QMessageBox.warning(self, "参数缺失", "请选择模型文件和图片")
            return

        try:
            engine = GradCAMEngine(model_path)
            output = str(Path(image_path).parent / f"heatmap_{Path(image_path).stem}.jpg")
            result = engine.generate(image_path, output_path=output)
            if result is not None:
                self.lbl_heatmap_status.setText(f"✅ 热力图已保存 → {output}")
            else:
                self.lbl_heatmap_status.setText("❌ 热力图生成失败")
        except Exception as e:
            self.lbl_heatmap_status.setText(f"❌ 热力图失败: {e}")

    # ─── FPS ───

    def _run_fps_benchmark(self):
        model_path = self.txt_model.text().strip()
        if not model_path:
            QMessageBox.warning(self, "参数缺失", "请选择模型文件")
            return
        try:
            bench = FPSBenchmark()
            result = bench.benchmark(model_path, device=self.cb_fps_device.currentText())
            if "error" in result:
                self.lbl_fps_result.setText(f"❌ {result['error']}")
            else:
                self.lbl_fps_result.setText(
                    f"FPS: {result['avg_fps']} (avg) | "
                    f"延迟: {result['avg_latency_ms']}ms"
                )
        except Exception as e:
            self.lbl_fps_result.setText(f"❌ {e}")

    # ─── 导出 ───

    def _export_model(self):
        model_path = self.txt_model.text().strip()
        if not model_path:
            QMessageBox.warning(self, "参数缺失", "请选择模型文件")
            return

        formats = []
        if self.cb_onnx.isChecked():
            formats.append(ExportFormat.ONNX)
        if self.cb_trt.isChecked():
            formats.append(ExportFormat.TENSORRT)
        if self.cb_ov.isChecked():
            formats.append(ExportFormat.OPENVINO)

        if not formats:
            QMessageBox.warning(self, "参数缺失", "请至少选择一种导出格式")
            return

        exporter = ModelExporter()
        results = []
        for fmt in formats:
            try:
                path = exporter.export(model_path, fmt)
                if path:
                    results.append(f"✅ {fmt.value}: {path}")
                else:
                    results.append(f"❌ {fmt.value}: 导出失败")
            except Exception as e:
                results.append(f"❌ {fmt.value}: {e}")

        self.lbl_export_status.setText(" | ".join(results))
