# YOLO 可视化训练工具 — 训练配置标签页（v0.47 优化版）
from pathlib import Path
from typing import Optional, List, Tuple

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QGroupBox, QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox,
    QCheckBox, QFileDialog, QMessageBox, QProgressBar,
    QTextEdit, QFormLayout, QFrame, QGridLayout, QSizePolicy,
    QScrollArea,
)
from PySide6.QtCore import Qt, QThread, Signal

from core.trainer import TrainConfig, TrainRunner, TrainStatus
from core.env_detector import EnvironmentProfile
from config.constants import OPTIMIZER_OPTIONS
from utils.logger import logger


# ─── 参数提示文本 ───
PARAM_TOOLTIPS = {
    "data_yaml": "数据集配置文件路径（data.yaml），包含训练/验证/测试集路径和类别信息。\n"
                 "格式参考：path: ../datasets/mydata  train: images/train  val: images/val  nc: 80  names: [...]",
    "epochs": "训练轮数，即模型在整个训练集上完整遍历的次数。\n"
              "• 建议值：100~300（小数据集可设300+）\n"
              "• 更多epoch可能提升精度，但训练时间更长",
    "batch_size": "每轮迭代同时处理的图片数量。\n"
                  "• 值越大：训练越快，显存占用越高\n"
                  "• 值越小：显存占用低，但训练速度变慢\n"
                  "• 建议根据显存调整：4GB→4, 8GB→16, 16GB→32",
    "img_size": "输入网络的图片尺寸（正方形）。\n"
                "• 640：标准尺寸，平衡速度与精度\n"
                "• 1280：高精度，但显存占用翻倍\n"
                "• 320：极速模式，精度略降",
    "learning_rate": "学习率，控制模型权重每次更新的步长。\n"
                     "• 太大：训练不稳定，loss震荡\n"
                     "• 太小：收敛慢，可能陷入局部最优\n"
                     "• SGD建议：0.01，Adam建议：0.001",
    "device": "训练使用的计算设备。\n"
              "• 0 / 0,1 / 0,1,2,3：指定GPU编号，多卡用逗号分隔\n"
              "• cpu：使用CPU训练（极慢，仅测试用）",
    "optimizer": "优化器算法，决定如何更新模型权重。\n"
                 "• SGD：经典优化器，配合Momentum效果好\n"
                 "• Adam / AdamW：自适应学习率，收敛更快\n"
                 "• NAdam：Adam + Nesterov动量\n"
                 "• RMSProp：适合RNN",
    "weight_decay": "权重衰减（L2正则化），防止过拟合。\n"
                    "• 在损失函数中增加权重的惩罚项\n"
                    "• 建议值：0.0005（SGD）/ 0.05（AdamW）",
    "momentum": "动量系数，帮助优化器在正确方向上加速，抑制震荡。\n"
                "• SGD建议：0.937\n"
                "• Adam系列此参数等价于 betas=(0.9, 0.999)",
    "warmup": "预热轮数，训练初期用较小的学习率逐步提升到目标值。\n"
              "• 避免训练初期因大学习率导致的不稳定\n"
              "• 建议值：3（小数据集）/ 5~10（大数据集）",
    "workers": "数据加载的并行进程数。\n"
               "• 值越大：数据加载越快，但CPU占用越高\n"
               "• Windows建议：0~4（多进程有bug风险）\n"
               "• Linux建议：8~16",
    "pretrained": "是否使用COCO预训练权重作为初始化。\n"
                  "• 勾选：利用预训练知识，训练更快、精度更高\n"
                  "• 不勾：从头训练（仅特殊场景需要）",
    "augment": "是否启用数据增强（Mosaic、MixUp、随机翻转等）。\n"
               "• 勾选：扩充训练数据多样性，提升泛化能力\n"
               "• 不勾：关闭增强（数据集已很充分时可选）",
    "amp": "自动混合精度训练（Automatic Mixed Precision）。\n"
           "• 勾选：使用FP16半精度，显存占用减半，速度提升20%~50%\n"
           "• 需要：Ampere及以上架构GPU（RTX 30系列+）\n"
           "• 4GB老显卡建议关闭，避免数值不稳定",
    "resume": "是否从上次中断的checkpoint继续训练。\n"
              "• 勾选：自动寻找最新的runs/train/exp/weights/last.pt续训\n"
              "• 适合：训练意外中断、需要增加epoch数",
}


# ─── 数据集验证结果 ───
class DatasetValidationResult:
    def __init__(self):
        self.valid = False
        self.errors: List[str] = []
        self.warnings: List[str] = []
        self.train_images = 0
        self.val_images = 0
        self.test_images = 0
        self.num_classes = 0
        self.class_names: List[str] = []
        self.yaml_path = ""
        self.dataset_root = ""


def validate_dataset(yaml_path: str) -> DatasetValidationResult:
    """验证数据集完整性"""
    result = DatasetValidationResult()
    result.yaml_path = yaml_path

    yaml_file = Path(yaml_path)
    if not yaml_file.exists():
        result.errors.append(f"YAML文件不存在: {yaml_path}")
        return result

    # 解析 YAML
    try:
        import yaml
        with open(yaml_file, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
    except Exception as e:
        result.errors.append(f"YAML解析失败: {e}")
        return result

    if not isinstance(data, dict):
        result.errors.append("YAML格式错误：应为字典类型")
        return result

    # 必要字段检查
    required = ['path', 'train', 'val']
    for field in required:
        if field not in data:
            result.errors.append(f"缺少必要字段: '{field}'")

    if result.errors:
        return result

    # 解析路径
    dataset_root = yaml_file.parent
    if data.get('path'):
        dataset_root = yaml_file.parent / data['path']
        if not dataset_root.exists():
            dataset_root = Path(data['path'])

    result.dataset_root = str(dataset_root)

    # 类别信息
    result.num_classes = data.get('nc', 0)
    result.class_names = data.get('names', [])
    if isinstance(result.class_names, dict):
        result.class_names = [result.class_names.get(i, f"class_{i}") for i in range(result.num_classes)]

    if result.num_classes == 0:
        result.errors.append("类别数 nc = 0，请检查 data.yaml")
    if len(result.class_names) != result.num_classes:
        result.warnings.append(f"类别名称数({len(result.class_names)})与nc({result.num_classes})不匹配")

    # 检查图片目录
    def check_split(split_name: str) -> int:
        img_dir = dataset_root / data[split_name]
        if not img_dir.exists():
            # 尝试相对路径
            img_dir = yaml_file.parent / data[split_name]
        if not img_dir.exists():
            result.errors.append(f"{split_name} 图片目录不存在: {img_dir}")
            return 0

        # 统计图片
        exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp')
        count = 0
        for ext in exts:
            count += len(list(img_dir.glob(ext)))
            count += len(list(img_dir.glob(ext.upper())))

        if count == 0:
            result.warnings.append(f"{split_name} 目录中未找到图片: {img_dir}")
        return count

    result.train_images = check_split('train')
    result.val_images = check_split('val')
    if 'test' in data:
        result.test_images = check_split('test')

    # 检查标签目录（YOLO格式：labels/train/*.txt）
    for split in ['train', 'val']:
        if split not in data:
            continue
        labels_dir = dataset_root / str(data[split]).replace('images', 'labels')
        if not labels_dir.exists():
            labels_dir = yaml_file.parent / str(data[split]).replace('images', 'labels')
        if labels_dir.exists():
            txt_files = list(labels_dir.glob('*.txt'))
            img_count = result.train_images if split == 'train' else result.val_images
            if len(txt_files) == 0 and img_count > 0:
                result.warnings.append(f"{split} 标签目录为空: {labels_dir}")
            elif len(txt_files) < img_count:
                result.warnings.append(f"{split} 标签数({len(txt_files)})少于图片数({img_count})")
        else:
            result.warnings.append(f"{split} 标签目录不存在: {labels_dir}")

    # 验证标签文件格式
    if result.train_images > 0:
        labels_dir = dataset_root / str(data['train']).replace('images', 'labels')
        if not labels_dir.exists():
            labels_dir = yaml_file.parent / str(data['train']).replace('images', 'labels')
        if labels_dir.exists():
            txt_files = list(labels_dir.glob('*.txt'))
            if txt_files:
                with open(txt_files[0], 'r') as f:
                    first_line = f.readline().strip()
                    parts = first_line.split()
                    if len(parts) != 5:
                        result.errors.append(f"标签格式错误：应为 'class_id x_center y_center w h'，实际: '{first_line}'")
                    try:
                        cls_id = int(parts[0])
                        if cls_id >= result.num_classes:
                            result.errors.append(f"标签类别ID({cls_id})超出范围 nc={result.num_classes}")
                    except ValueError:
                        result.errors.append(f"标签类别ID应为整数: '{parts[0]}'")

    result.valid = len(result.errors) == 0
    return result


class TrainTab(QWidget):
    """训练配置标签页（v0.47 优化版 — 修复布局 + 数据集检测 + 参数提示）"""

    def __init__(self):
        super().__init__()
        self.env_profile = None
        self.model_yaml: Optional[str] = None
        self.runner = TrainRunner()
        self._init_ui()
        self._connect_signals()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        # ═══════════════════════════════════════
        # 顶部：当前模型和环境信息
        # ═══════════════════════════════════════
        info_bar = QFrame()
        info_bar.setObjectName("env_card")
        info_bar.setStyleSheet("QFrame#env_card { background: #f0f4f8; border-radius: 6px; }")
        info_layout = QHBoxLayout(info_bar)
        info_layout.setContentsMargins(14, 10, 14, 10)
        self.lbl_model = QLabel("当前模型: 未选择")
        self.lbl_model.setStyleSheet("font-weight: 600; font-size: 13px;")
        self.lbl_env = QLabel("环境: 未检测")
        self.lbl_env.setStyleSheet("font-size: 13px; color: #666;")
        info_layout.addWidget(self.lbl_model)
        info_layout.addWidget(QLabel("  |  "))
        info_layout.addWidget(self.lbl_env)
        info_layout.addStretch()
        layout.addWidget(info_bar)

        # ═══════════════════════════════════════
        # 智能推荐面板
        # ═══════════════════════════════════════
        self.recommend_group = QGroupBox("📊 智能推荐（来自环境检查）")
        self.recommend_group.hide()
        rec_layout = QHBoxLayout(self.recommend_group)
        rec_layout.setContentsMargins(14, 10, 14, 10)
        self.lbl_recommend = QLabel("尚未检测环境")
        self.lbl_recommend.setStyleSheet("color: #2c5aa0; font-weight: 500;")
        rec_layout.addWidget(self.lbl_recommend)
        rec_layout.addStretch()
        self.btn_apply_rec = QPushButton("应用推荐值")
        self.btn_apply_rec.setObjectName("btn_secondary")
        self.btn_apply_rec.setToolTip("一键将右侧推荐的参数应用到下方设置中")
        self.btn_apply_rec.clicked.connect(self._apply_recommendations)
        rec_layout.addWidget(self.btn_apply_rec)
        layout.addWidget(self.recommend_group)

        # ═══════════════════════════════════════
        # 主体：参数区域 + 提示区域（左右分栏）
        # ═══════════════════════════════════════
        body_layout = QHBoxLayout()
        body_layout.setSpacing(14)

        # ── 左侧：参数设置（可滚动） ──
        left_widget = QWidget()
        left_scroll = QVBoxLayout(left_widget)
        left_scroll.setSpacing(10)
        left_scroll.setContentsMargins(0, 0, 0, 0)

        # ┌──────────── 基本参数 ────────────┐
        basic_group = QGroupBox("基本参数")
        basic_group.setStyleSheet("QGroupBox { font-weight: 600; font-size: 14px; padding-top: 12px; }")
        basic_form = QFormLayout(basic_group)
        basic_form.setContentsMargins(14, 10, 14, 10)
        basic_form.setSpacing(8)
        basic_form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        basic_form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        basic_form.setHorizontalSpacing(10)

        # 数据集路径 + 浏览 + 检测
        ds_layout = QHBoxLayout()
        ds_layout.setSpacing(6)
        self.txt_data_yaml = QLineEdit()
        self.txt_data_yaml.setPlaceholderText("选择 data.yaml 文件...")
        self.txt_data_yaml.setToolTip(PARAM_TOOLTIPS["data_yaml"])
        ds_layout.addWidget(self.txt_data_yaml, 1)
        btn_browse = QPushButton("浏览...")
        btn_browse.setObjectName("btn_secondary")
        btn_browse.setToolTip("打开文件浏览器选择 data.yaml")
        btn_browse.setMaximumWidth(60)
        btn_browse.setMaximumHeight(26)
        btn_browse.clicked.connect(self._browse_data_yaml)
        ds_layout.addWidget(btn_browse)
        btn_check_ds = QPushButton("检测数据集")
        btn_check_ds.setObjectName("btn_secondary")
        btn_check_ds.setToolTip("验证数据集完整性：路径、图片数量、标签格式、类别数")
        btn_check_ds.setMaximumWidth(80)
        btn_check_ds.setMaximumHeight(26)
        btn_check_ds.clicked.connect(self._check_dataset)
        ds_layout.addWidget(btn_check_ds)
        lbl_data = QLabel("数据集路径:")
        lbl_data.setToolTip(PARAM_TOOLTIPS["data_yaml"])
        basic_form.addRow(lbl_data, ds_layout)

        # 数据集检测结果（初始隐藏）
        self.ds_result_frame = QFrame()
        self.ds_result_frame.setVisible(False)
        self.ds_result_frame.setStyleSheet(
            "QFrame { border: 1px solid #ddd; border-radius: 4px; background: #fafafa; }"
        )
        ds_result_layout = QVBoxLayout(self.ds_result_frame)
        ds_result_layout.setContentsMargins(8, 6, 8, 6)
        ds_result_layout.setSpacing(4)
        self.lbl_ds_status = QLabel()
        self.lbl_ds_status.setStyleSheet("font-weight: 600; font-size: 12px;")
        ds_result_layout.addWidget(self.lbl_ds_status)
        self.lbl_ds_detail = QLabel()
        self.lbl_ds_detail.setStyleSheet("font-size: 11px; color: #555;")
        self.lbl_ds_detail.setWordWrap(True)
        ds_result_layout.addWidget(self.lbl_ds_detail)
        basic_form.addRow("", self.ds_result_frame)

        # Epochs
        self.spin_epochs = QSpinBox()
        self.spin_epochs.setRange(1, 10000)
        self.spin_epochs.setValue(100)
        self.spin_epochs.setMaximumWidth(100)
        self.spin_epochs.setToolTip(PARAM_TOOLTIPS["epochs"])
        lbl_epochs = QLabel("Epochs:")
        lbl_epochs.setToolTip(PARAM_TOOLTIPS["epochs"])
        basic_form.addRow(lbl_epochs, self.spin_epochs)

        # Batch Size
        self.spin_batch = QSpinBox()
        self.spin_batch.setRange(1, 512)
        self.spin_batch.setValue(16)
        self.spin_batch.setMaximumWidth(100)
        self.spin_batch.setToolTip(PARAM_TOOLTIPS["batch_size"])
        lbl_batch = QLabel("Batch Size:")
        lbl_batch.setToolTip(PARAM_TOOLTIPS["batch_size"])
        basic_form.addRow(lbl_batch, self.spin_batch)

        # Image Size
        self.spin_imgsz = QSpinBox()
        self.spin_imgsz.setRange(32, 2048)
        self.spin_imgsz.setSingleStep(32)
        self.spin_imgsz.setValue(640)
        self.spin_imgsz.setMaximumWidth(100)
        self.spin_imgsz.setToolTip(PARAM_TOOLTIPS["img_size"])
        lbl_imgsz = QLabel("Image Size:")
        lbl_imgsz.setToolTip(PARAM_TOOLTIPS["img_size"])
        basic_form.addRow(lbl_imgsz, self.spin_imgsz)

        # Learning Rate
        self.spin_lr = QDoubleSpinBox()
        self.spin_lr.setRange(0.00001, 1.0)
        self.spin_lr.setSingleStep(0.001)
        self.spin_lr.setDecimals(5)
        self.spin_lr.setValue(0.01)
        self.spin_lr.setMaximumWidth(110)
        self.spin_lr.setToolTip(PARAM_TOOLTIPS["learning_rate"])
        lbl_lr = QLabel("Learning Rate:")
        lbl_lr.setToolTip(PARAM_TOOLTIPS["learning_rate"])
        basic_form.addRow(lbl_lr, self.spin_lr)

        # Device（自适应宽度）
        dev_layout = QHBoxLayout()
        dev_layout.setSpacing(6)
        self.cb_device = QComboBox()
        self.cb_device.addItems(["0", "1", "2", "3", "cpu"])
        self.cb_device.setMinimumWidth(200)  # 保证GPU名称能显示
        self.cb_device.setToolTip(PARAM_TOOLTIPS["device"])
        dev_layout.addWidget(self.cb_device, 1)
        self.btn_detect_gpu = QPushButton("检测 GPU")
        self.btn_detect_gpu.setObjectName("btn_secondary")
        self.btn_detect_gpu.setToolTip("重新扫描系统中的GPU设备")
        self.btn_detect_gpu.setMaximumWidth(80)
        self.btn_detect_gpu.setMaximumHeight(26)
        self.btn_detect_gpu.clicked.connect(self._detect_gpu)
        dev_layout.addWidget(self.btn_detect_gpu)
        lbl_device = QLabel("Device:")
        lbl_device.setToolTip(PARAM_TOOLTIPS["device"])
        basic_form.addRow(lbl_device, dev_layout)

        # 显示高级参数（放在基本参数组内部）
        self.chk_show_advanced = QCheckBox("显示高级参数 ▼")
        self.chk_show_advanced.setChecked(False)
        self.chk_show_advanced.setStyleSheet("font-weight: 500; color: #2c5aa0;")
        self.chk_show_advanced.setToolTip("展开/折叠高级训练参数设置")
        self.chk_show_advanced.stateChanged.connect(self._toggle_advanced)
        basic_form.addRow("", self.chk_show_advanced)

        left_scroll.addWidget(basic_group)

        # ┌──────────── 高级参数（可展开） ────────────┐
        self.advanced_group = QGroupBox("高级参数")
        self.advanced_group.setStyleSheet("QGroupBox { font-weight: 600; font-size: 13px; color: #555; padding-top: 8px; }")
        self.advanced_group.setVisible(False)
        adv_layout = QFormLayout(self.advanced_group)
        adv_layout.setContentsMargins(14, 8, 14, 10)
        adv_layout.setSpacing(6)
        adv_layout.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        adv_layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.FieldsStayAtSizeHint)
        adv_layout.setHorizontalSpacing(10)

        # 优化器
        self.cb_optimizer = QComboBox()
        self.cb_optimizer.addItems(OPTIMIZER_OPTIONS)
        self.cb_optimizer.setMaximumWidth(120)
        self.cb_optimizer.setToolTip(PARAM_TOOLTIPS["optimizer"])
        lbl_opt = QLabel("优化器:")
        lbl_opt.setToolTip(PARAM_TOOLTIPS["optimizer"])
        adv_layout.addRow(lbl_opt, self.cb_optimizer)

        # Weight Decay
        self.spin_wd = QDoubleSpinBox()
        self.spin_wd.setRange(0, 0.5)
        self.spin_wd.setDecimals(5)
        self.spin_wd.setValue(0.0005)
        self.spin_wd.setMaximumWidth(100)
        self.spin_wd.setToolTip(PARAM_TOOLTIPS["weight_decay"])
        lbl_wd = QLabel("Weight Decay:")
        lbl_wd.setToolTip(PARAM_TOOLTIPS["weight_decay"])
        adv_layout.addRow(lbl_wd, self.spin_wd)

        # Momentum
        self.spin_momentum = QDoubleSpinBox()
        self.spin_momentum.setRange(0, 1)
        self.spin_momentum.setDecimals(3)
        self.spin_momentum.setValue(0.937)
        self.spin_momentum.setMaximumWidth(100)
        self.spin_momentum.setToolTip(PARAM_TOOLTIPS["momentum"])
        lbl_mom = QLabel("Momentum:")
        lbl_mom.setToolTip(PARAM_TOOLTIPS["momentum"])
        adv_layout.addRow(lbl_mom, self.spin_momentum)

        # Warmup Epochs
        self.spin_warmup = QDoubleSpinBox()
        self.spin_warmup.setRange(0, 100)
        self.spin_warmup.setValue(3.0)
        self.spin_warmup.setMaximumWidth(100)
        self.spin_warmup.setToolTip(PARAM_TOOLTIPS["warmup"])
        lbl_warmup = QLabel("Warmup Epochs:")
        lbl_warmup.setToolTip(PARAM_TOOLTIPS["warmup"])
        adv_layout.addRow(lbl_warmup, self.spin_warmup)

        # Workers
        self.spin_workers = QSpinBox()
        self.spin_workers.setRange(0, 32)
        self.spin_workers.setValue(8)
        self.spin_workers.setMaximumWidth(100)
        self.spin_workers.setToolTip(PARAM_TOOLTIPS["workers"])
        lbl_workers = QLabel("Workers:")
        lbl_workers.setToolTip(PARAM_TOOLTIPS["workers"])
        adv_layout.addRow(lbl_workers, self.spin_workers)

        # 选项行 1
        opt_row1 = QHBoxLayout()
        self.cb_pretrained = QCheckBox("使用预训练权重")
        self.cb_pretrained.setChecked(True)
        self.cb_pretrained.setToolTip(PARAM_TOOLTIPS["pretrained"])
        opt_row1.addWidget(self.cb_pretrained)
        self.cb_augment = QCheckBox("数据增强")
        self.cb_augment.setChecked(True)
        self.cb_augment.setToolTip(PARAM_TOOLTIPS["augment"])
        opt_row1.addWidget(self.cb_augment)
        opt_row1.addStretch()
        adv_layout.addRow("", opt_row1)

        # 选项行 2
        opt_row2 = QHBoxLayout()
        self.cb_amp = QCheckBox("混合精度训练 (AMP)")
        self.cb_amp.setChecked(True)
        self.cb_amp.setToolTip(PARAM_TOOLTIPS["amp"])
        opt_row2.addWidget(self.cb_amp)
        self.cb_resume = QCheckBox("断点续训")
        self.cb_resume.setToolTip(PARAM_TOOLTIPS["resume"])
        opt_row2.addWidget(self.cb_resume)
        opt_row2.addStretch()
        adv_layout.addRow("", opt_row2)

        left_scroll.addWidget(self.advanced_group)
        left_scroll.addStretch(1)

        # 左侧滚动区域
        scroll_left = QScrollArea()
        scroll_left.setWidgetResizable(True)
        scroll_left.setWidget(left_widget)
        scroll_left.setFrameShape(QScrollArea.NoFrame)
        scroll_left.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        # ── 右侧：参数说明面板 ──
        right_widget = QWidget()
        right_panel = QVBoxLayout(right_widget)
        right_panel.setSpacing(8)
        right_panel.setContentsMargins(0, 0, 0, 0)

        tip_group = QGroupBox("💡 参数说明")
        tip_group.setStyleSheet("QGroupBox { font-weight: 600; font-size: 14px; color: #2c5aa0; padding-top: 10px; }")
        tip_layout = QVBoxLayout(tip_group)
        tip_layout.setContentsMargins(12, 8, 12, 12)
        tip_layout.setSpacing(6)

        self.lbl_tip_title = QLabel("鼠标悬停在左侧参数上查看说明")
        self.lbl_tip_title.setStyleSheet("font-weight: 600; color: #2c5aa0; font-size: 13px;")
        self.lbl_tip_title.setWordWrap(True)
        tip_layout.addWidget(self.lbl_tip_title)

        self.lbl_tip_content = QTextEdit()
        self.lbl_tip_content.setReadOnly(True)
        self.lbl_tip_content.setStyleSheet(
            "QTextEdit { border: none; background: transparent; font-size: 12px; line-height: 1.6; }"
        )
        self.lbl_tip_content.setPlaceholderText(
            "将鼠标悬停在左侧任意参数标签或输入框上，\n"
            "此处将显示该参数的详细说明、建议值和注意事项。"
        )
        tip_layout.addWidget(self.lbl_tip_content)

        right_panel.addWidget(tip_group)
        right_panel.addStretch(1)

        # 组装左右分栏
        body_layout.addWidget(scroll_left, 3)
        body_layout.addWidget(right_widget, 2)
        layout.addLayout(body_layout, 1)

        # ═══════════════════════════════════════
        # 训练控制按钮
        # ═══════════════════════════════════════
        ctrl_layout = QHBoxLayout()
        ctrl_layout.setSpacing(10)
        self.btn_train = QPushButton("🚀 开始训练")
        self.btn_train.setMinimumWidth(130)
        self.btn_train.setMinimumHeight(34)
        self.btn_train.setToolTip("使用当前配置启动模型训练（自动进行数据集预检）")
        self.btn_train.clicked.connect(self._start_training)
        ctrl_layout.addWidget(self.btn_train)

        self.btn_stop = QPushButton("⏹️ 停止")
        self.btn_stop.setObjectName("btn_danger")
        self.btn_stop.setMinimumWidth(90)
        self.btn_stop.setMinimumHeight(34)
        self.btn_stop.setToolTip("强制中断当前训练进程")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_training)
        ctrl_layout.addWidget(self.btn_stop)

        ctrl_layout.addStretch()
        layout.addLayout(ctrl_layout)

        # ═══════════════════════════════════════
        # 进度条
        # ═══════════════════════════════════════
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setMinimumHeight(20)
        layout.addWidget(self.progress_bar)

        # ═══════════════════════════════════════
        # 日志终端
        # ═══════════════════════════════════════
        log_header = QHBoxLayout()
        log_label = QLabel("📝 训练日志")
        log_label.setStyleSheet("font-weight: 600; font-size: 13px;")
        log_header.addWidget(log_label)
        log_header.addStretch()
        btn_clear_log = QPushButton("清空")
        btn_clear_log.setMaximumWidth(50)
        btn_clear_log.setMaximumHeight(22)
        btn_clear_log.setStyleSheet("font-size: 11px; padding: 2px 6px;")
        btn_clear_log.clicked.connect(lambda: self.log_console.clear())
        log_header.addWidget(btn_clear_log)
        layout.addLayout(log_header)

        self.log_console = QTextEdit()
        self.log_console.setObjectName("log_console")
        self.log_console.setReadOnly(True)
        self.log_console.setMinimumHeight(120)
        self.log_console.setMaximumHeight(180)
        layout.addWidget(self.log_console)

        # ═══════════════════════════════════════
        # 安装事件过滤器以捕获鼠标悬停
        # ═══════════════════════════════════════
        self._install_hover_tips()

    def _install_hover_tips(self):
        """为所有参数控件安装悬停提示事件"""
        tip_map = [
            (self.txt_data_yaml, "数据集路径", PARAM_TOOLTIPS["data_yaml"]),
            (self.spin_epochs, "Epochs", PARAM_TOOLTIPS["epochs"]),
            (self.spin_batch, "Batch Size", PARAM_TOOLTIPS["batch_size"]),
            (self.spin_imgsz, "Image Size", PARAM_TOOLTIPS["img_size"]),
            (self.spin_lr, "Learning Rate", PARAM_TOOLTIPS["learning_rate"]),
            (self.cb_device, "Device", PARAM_TOOLTIPS["device"]),
            (self.cb_optimizer, "优化器", PARAM_TOOLTIPS["optimizer"]),
            (self.spin_wd, "Weight Decay", PARAM_TOOLTIPS["weight_decay"]),
            (self.spin_momentum, "Momentum", PARAM_TOOLTIPS["momentum"]),
            (self.spin_warmup, "Warmup Epochs", PARAM_TOOLTIPS["warmup"]),
            (self.spin_workers, "Workers", PARAM_TOOLTIPS["workers"]),
            (self.cb_pretrained, "使用预训练权重", PARAM_TOOLTIPS["pretrained"]),
            (self.cb_augment, "数据增强", PARAM_TOOLTIPS["augment"]),
            (self.cb_amp, "混合精度训练 (AMP)", PARAM_TOOLTIPS["amp"]),
            (self.cb_resume, "断点续训", PARAM_TOOLTIPS["resume"]),
        ]
        for widget, title, content in tip_map:
            widget.enterEvent = lambda e, t=title, c=content: self._show_tip(t, c)
            widget.leaveEvent = lambda e: None

    def _show_tip(self, title: str, content: str):
        """在右侧提示面板显示参数说明"""
        self.lbl_tip_title.setText(f"📌 {title}")
        self.lbl_tip_content.setText(content)

    def _toggle_advanced(self, state):
        """展开/折叠高级参数"""
        show = (state == Qt.Checked)
        self.advanced_group.setVisible(show)
        self.chk_show_advanced.setText("隐藏高级参数 ▲" if show else "显示高级参数 ▼")

    def _connect_signals(self):
        """连接训练回调"""
        self.runner.on("on_train_start", lambda name: self._log(f"🚀 开始训练: {name}"))
        self.runner.on("on_train_end", self._on_train_end)

    def set_model_yaml(self, yaml_path: str):
        """接收从模型选择标签页传来的模型 YAML 路径"""
        self.model_yaml = yaml_path
        model_name = Path(yaml_path).stem if yaml_path else "未选择"
        self.lbl_model.setText(f"当前模型: {model_name}")
        logger.info(f"训练配置页已接收模型: {model_name}")

    def set_env_profile(self, profile: EnvironmentProfile):
        """接收环境检测结果"""
        self.env_profile = profile
        total_vram = profile.total_vram_mb
        vram_gb = total_vram / 1024 if total_vram >= 1024 else f"{total_vram}MB"
        gpu_name = profile.gpus[0].name if profile.gpus else "CPU Only"
        self.lbl_env.setText(f"环境: {gpu_name} ({vram_gb}) | 评级: {profile.env_grade}")

        self.lbl_recommend.setText(
            f"推荐 Batch: {profile.recommended_batch_size} | "
            f"ImgSize: {profile.recommended_img_size} | "
            f"Workers: {profile.recommended_workers} | "
            f"AMP: {'✅' if profile.use_amp else '❌'}"
        )
        self.recommend_group.show()

    def apply_env_recommendations(self, profile: EnvironmentProfile):
        """应用环境推荐参数"""
        self.spin_batch.setValue(profile.recommended_batch_size)
        self.spin_imgsz.setValue(profile.recommended_img_size)
        self.spin_workers.setValue(profile.recommended_workers)
        self.cb_amp.setChecked(profile.use_amp)
        self.lbl_env.setText(
            f"环境: {profile.gpus[0].name if profile.gpus else 'CPU'} | 推荐参数已应用"
        )
        self._log(f"✅ 已应用环境推荐参数: batch={profile.recommended_batch_size}, "
                 f"imgsz={profile.recommended_img_size}, workers={profile.recommended_workers}")

    def _apply_recommendations(self):
        """点击应用推荐值按钮"""
        if self.env_profile:
            self.apply_env_recommendations(self.env_profile)

    def _check_dataset(self):
        """检测数据集完整性"""
        yaml_path = self.txt_data_yaml.text().strip()
        if not yaml_path:
            QMessageBox.warning(self, "提示", "请先选择数据集路径 (data.yaml)")
            return

        self._log(f"🔍 正在检测数据集: {yaml_path}")
        result = validate_dataset(yaml_path)

        self.ds_result_frame.setVisible(True)

        if result.valid and not result.warnings:
            self.lbl_ds_status.setText("✅ 数据集验证通过")
            self.lbl_ds_status.setStyleSheet("font-weight: 600; font-size: 12px; color: #2e7d32;")
            self.ds_result_frame.setStyleSheet(
                "QFrame { border: 1px solid #a5d6a7; border-radius: 4px; background: #e8f5e9; }"
            )
        elif result.valid:
            self.lbl_ds_status.setText("⚠️ 数据集可用，但有警告")
            self.lbl_ds_status.setStyleSheet("font-weight: 600; font-size: 12px; color: #f57c00;")
            self.ds_result_frame.setStyleSheet(
                "QFrame { border: 1px solid #ffcc80; border-radius: 4px; background: #fff3e0; }"
            )
        else:
            self.lbl_ds_status.setText("❌ 数据集验证失败")
            self.lbl_ds_status.setStyleSheet("font-weight: 600; font-size: 12px; color: #c62828;")
            self.ds_result_frame.setStyleSheet(
                "QFrame { border: 1px solid #ef9a9a; border-radius: 4px; background: #ffebee; }"
            )

        details = []
        details.append(f"训练集: {result.train_images} 张")
        details.append(f"验证集: {result.val_images} 张")
        if result.test_images > 0:
            details.append(f"测试集: {result.test_images} 张")
        details.append(f"类别数: {result.num_classes}")
        if result.class_names:
            names = result.class_names[:5]
            if len(result.class_names) > 5:
                names.append("...")
            details.append(f"类别: {', '.join(names)}")

        if result.errors:
            details.append(f"\n❌ 错误 ({len(result.errors)}):")
            for err in result.errors:
                details.append(f"  • {err}")
        if result.warnings:
            details.append(f"\n⚠️ 警告 ({len(result.warnings)}):")
            for warn in result.warnings:
                details.append(f"  • {warn}")

        self.lbl_ds_detail.setText("\n".join(details))

        # 输出到日志
        for err in result.errors:
            self._log(f"  ❌ {err}")
        for warn in result.warnings:
            self._log(f"  ⚠️ {warn}")
        if result.valid:
            self._log(f"✅ 数据集检测完成: 训练{result.train_images}张, 验证{result.val_images}张, {result.num_classes}类")

    def get_train_config(self) -> TrainConfig:
        """获取当前配置"""
        return TrainConfig(
            data_yaml=self.txt_data_yaml.text().strip(),
            epochs=self.spin_epochs.value(),
            batch_size=self.spin_batch.value(),
            img_size=self.spin_imgsz.value(),
            learning_rate=self.spin_lr.value(),
            optimizer=self.cb_optimizer.currentText(),
            weight_decay=self.spin_wd.value(),
            momentum=self.spin_momentum.value(),
            warmup_epochs=self.spin_warmup.value(),
            device=self.cb_device.currentText(),
            workers=self.spin_workers.value(),
            pretrained=self.cb_pretrained.isChecked(),
            augment=self.cb_augment.isChecked(),
            amp=self.cb_amp.isChecked(),
            resume=self.cb_resume.isChecked(),
        )

    def _start_training(self):
        """启动训练"""
        config = self.get_train_config()
        if not config.data_yaml:
            QMessageBox.warning(self, "参数缺失", "请先选择数据集路径 (data.yaml)")
            return

        # 预检数据集
        result = validate_dataset(config.data_yaml)
        if not result.valid:
            err_msg = "\n".join(result.errors[:5])
            reply = QMessageBox.question(
                self, "数据集检测失败",
                f"数据集存在以下错误，是否仍要继续训练？\n\n{err_msg}",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No
            )
            if reply == QMessageBox.No:
                return

        # 获取模型 YAML（优先使用通过信号传递的，回退到模型选择 Tab）
        if self.model_yaml:
            config.model_yaml = self.model_yaml
        else:
            main_window = self.window()
            if hasattr(main_window, 'model_tab'):
                config.model_yaml = main_window.model_tab.get_selected_yaml()

        if not config.model_yaml:
            QMessageBox.warning(self, "参数缺失", "请先在「模型选择」标签页中选择一个模型，\n然后点击「使用此模型」按钮。")
            return

        self.btn_train.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)

        try:
            self.runner.start(config)
            self._log(f"训练已启动 — epochs={config.epochs}, batch={config.batch_size}, "
                     f"device={config.device}")
        except Exception as e:
            self._log(f"❌ 启动失败: {e}")
            self.btn_train.setEnabled(True)
            self.btn_stop.setEnabled(False)
            self.progress_bar.setVisible(False)

    def _stop_training(self):
        """停止训练"""
        self.runner.stop()
        self.btn_train.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_bar.setVisible(False)
        self._log("⏹️ 训练已停止")

    def _on_train_end(self, model_name: str, success: bool, result: dict):
        """训练结束回调"""
        self.btn_train.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.progress_bar.setVisible(False)
        if success:
            self._log(f"✅ 训练完成: {model_name}")
            QMessageBox.information(self, "训练完成", f"{model_name} 训练成功！")
        else:
            self._log(f"❌ 训练失败: {model_name} — {result.get('error', '未知错误')}")
            QMessageBox.warning(self, "训练失败", result.get("error", "未知错误"))

    def _browse_data_yaml(self):
        """浏览 data.yaml"""
        path, _ = QFileDialog.getOpenFileName(self, "选择数据集配置文件", "", "YAML 文件 (*.yaml *.yml)")
        if path:
            self.txt_data_yaml.setText(path)
            self.ds_result_frame.setVisible(False)  # 重置检测结果

    def _detect_gpu(self):
        """检测 GPU"""
        try:
            from utils.gpu_detector import detect_all_gpus
            gpus = detect_all_gpus()
            self.cb_device.clear()
            if gpus:
                for g in gpus:
                    self.cb_device.addItem(f"{g.index} ({g.name})", str(g.index))
            else:
                self.cb_device.addItem("cpu")
            self.cb_device.addItem("cpu")
        except Exception as e:
            self._log(f"GPU 检测失败: {e}")

    def _log(self, msg: str):
        """写入日志"""
        from datetime import datetime
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_console.append(f"[{ts}] {msg}")
