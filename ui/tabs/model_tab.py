# YOLO 可视化训练工具 — 模型选择标签页
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QTreeWidget, QTreeWidgetItem, QTextEdit, QLineEdit,
    QSplitter, QGroupBox, QMessageBox, QFileDialog,
)
from PySide6.QtCore import Qt, Signal
from pathlib import Path
import yaml

from config.settings import MODELS_YAML_DIR
from config.constants import ImprovementType, MODEL_SCALES
from utils.logger import logger
from utils.yaml_helper import YAMLHelper


class ModelTab(QWidget):
    """模型选择标签页"""

    model_selected = Signal(str)  # 参数: yaml_path

    def __init__(self):
        super().__init__()
        self.env_profile = None
        self.current_yaml_path = None
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)

        # 搜索 + 操作栏
        top_bar = QHBoxLayout()

        self.txt_search = QLineEdit()
        self.txt_search.setPlaceholderText("🔍 搜索模型...")
        self.txt_search.textChanged.connect(self._on_search)
        top_bar.addWidget(self.txt_search)

        top_bar.addStretch()

        self.btn_import = QPushButton("📂 导入自定义 YAML")
        self.btn_import.setObjectName("btn_secondary")
        self.btn_import.clicked.connect(self._import_yaml)
        top_bar.addWidget(self.btn_import)

        layout.addLayout(top_bar)

        # 主区域：左（模型树）| 右（YAML 预览）
        splitter = QSplitter(Qt.Horizontal)

        # 左侧模型树
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.model_tree = QTreeWidget()
        self.model_tree.setHeaderLabel("模型列表")
        self.model_tree.setMinimumWidth(300)
        self.model_tree.itemClicked.connect(self._on_model_selected)
        left_layout.addWidget(self.model_tree)

        self.btn_use = QPushButton("✓ 使用此模型")
        self.btn_use.clicked.connect(self._use_model)
        self.btn_use.setEnabled(False)
        left_layout.addWidget(self.btn_use)

        splitter.addWidget(left_panel)

        # 右侧 YAML 预览
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        yaml_label = QLabel("📄 YAML 配置文件预览")
        yaml_label.setStyleSheet("font-weight: 600; padding: 4px;")
        right_layout.addWidget(yaml_label)

        self.yaml_preview = QTextEdit()
        self.yaml_preview.setReadOnly(True)
        self.yaml_preview.setFontFamily("Consolas, Courier New, monospace")
        self.yaml_preview.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #d4d4d4;
                border: 1px solid #333;
                border-radius: 4px;
                padding: 12px;
            }
        """)
        right_layout.addWidget(self.yaml_preview)

        splitter.addWidget(right_panel)
        splitter.setSizes([400, 600])
        layout.addWidget(splitter)

        # 加载模型列表
        self._load_model_tree()

    def _load_model_tree(self):
        """加载模型树"""
        self.model_tree.clear()

        if not MODELS_YAML_DIR.exists():
            self.model_tree.addTopLevelItem(QTreeWidgetItem(["模型目录不存在"]))
            return

        # 1. 基础模型 (yolov8 / yolo11)
        base_dir = MODELS_YAML_DIR / "base"
        if base_dir.exists():
            base_item = QTreeWidgetItem([f"📁 基础模型"])
            base_item.setData(0, Qt.UserRole, {"type": "category", "name": "基础模型"})

            # yolov8 系列
            v8_item = QTreeWidgetItem(["  YOLOv8"])
            for scale in ["n", "s", "m", "l", "x"]:
                model_item = QTreeWidgetItem([f"    yolov8{scale}"])
                model_item.setData(0, Qt.UserRole, {
                    "type": "model",
                    "path": str(base_dir / f"yolov8{scale}.yaml"),
                    "category": "基础模型",
                })
                v8_item.addChild(model_item)
            base_item.addChild(v8_item)

            # yolo11 系列
            v11_item = QTreeWidgetItem(["  YOLO11"])
            for scale in ["n", "s", "m", "l", "x"]:
                model_item = QTreeWidgetItem([f"    yolo11{scale}"])
                model_item.setData(0, Qt.UserRole, {
                    "type": "model",
                    "path": str(base_dir / f"yolo11{scale}.yaml"),
                    "category": "基础模型",
                })
                v11_item.addChild(model_item)
            base_item.addChild(v11_item)

            self.model_tree.addTopLevelItem(base_item)
            base_item.setExpanded(True)

        # 2. 改进模型
        for imp_type in ImprovementType:
            cat_dir = MODELS_YAML_DIR / imp_type.name.lower()
            if not cat_dir.exists():
                continue

            cat_item = QTreeWidgetItem([f"📁 {imp_type.value} ({len(list(cat_dir.glob('*.yaml')))})"])
            cat_item.setData(0, Qt.UserRole, {"type": "category", "name": imp_type.value})

            for yaml_file in sorted(cat_dir.glob("*.yaml")):
                model_item = QTreeWidgetItem([f"  {yaml_file.stem}"])
                model_item.setData(0, Qt.UserRole, {
                    "type": "model",
                    "path": str(yaml_file),
                    "category": imp_type.value,
                })
                cat_item.addChild(model_item)

            if cat_item.childCount() > 0:
                self.model_tree.addTopLevelItem(cat_item)

    def set_env_profile(self, profile):
        """接收环境检测结果，过滤不支持的模型规模"""
        self.env_profile = profile

    def _on_search(self, text):
        """搜索过滤"""
        # 简单实现：遍历所有 item
        for i in range(self.model_tree.topLevelItemCount()):
            cat = self.model_tree.topLevelItem(i)
            cat_visible = False
            for j in range(cat.childCount()):
                child = cat.child(j)
                match = text.lower() in child.text(0).lower()
                child.setHidden(not match and bool(text))
                if match or not text:
                    cat_visible = True
            cat.setHidden(not cat_visible)

    def _on_model_selected(self, item):
        """模型选中 → 预览 YAML"""
        data = item.data(0, Qt.UserRole)
        if data and data.get("type") == "model":
            yaml_path = data["path"]
            self.current_yaml_path = yaml_path
            self.btn_use.setEnabled(True)
            self._preview_yaml(yaml_path)

    def _preview_yaml(self, yaml_path: str):
        """预览 YAML 内容"""
        try:
            content = YAMLHelper.read_file(yaml_path)
            self.yaml_preview.setPlainText(content)
        except Exception as e:
            self.yaml_preview.setPlainText(f"# 读取失败: {e}")

    def _use_model(self):
        """使用当前选中的模型"""
        if self.current_yaml_path:
            logger.info(f"选择模型: {self.current_yaml_path}")
            self.model_selected.emit(self.current_yaml_path)
            QMessageBox.information(
                self, "模型已选择",
                f"已选择模型:\n{Path(self.current_yaml_path).stem}\n\n"
                f"请切换到「训练配置」标签页开始训练。"
            )

    def _import_yaml(self):
        """导入自定义 YAML（含模型合法性校验）"""
        path, _ = QFileDialog.getOpenFileName(
            self, "导入 YAML 配置文件", "", "YAML 文件 (*.yaml *.yml);;所有文件 (*)"
        )
        if not path:
            return

        # 校验：必须是包含 'backbone' 键的模型 YAML，而非 data.yaml
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            if not isinstance(data, dict) or "backbone" not in data:
                QMessageBox.critical(
                    self, "文件错误",
                    f"所选文件不是有效的 YOLO 模型配置！\n\n"
                    f"原因：缺少 'backbone' 字段。\n"
                    f"你选择的可能是一个数据集配置文件（data.yaml）。\n\n"
                    f"请重新选择包含 'backbone' 的模型 YAML 文件。"
                )
                logger.warning(f"导入 YAML 校验失败（缺少 backbone）: {path}")
                return
        except Exception as e:
            QMessageBox.critical(self, "文件读取失败", f"无法解析 YAML 文件：\n{e}")
            return

        logger.info(f"导入自定义 YAML: {path}")
        self.current_yaml_path = path
        self._preview_yaml(path)
        self.btn_use.setEnabled(True)

    def get_selected_yaml(self) -> str:
        """获取当前选中的 YAML 路径"""
        return self.current_yaml_path or ""
