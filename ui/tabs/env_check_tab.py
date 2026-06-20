# YOLO 可视化训练工具 — 环境检查标签页
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QGroupBox, QRadioButton, QButtonGroup, QFrame, QGridLayout,
    QLineEdit, QSpinBox, QCheckBox, QMessageBox, QScrollArea,
    QComboBox, QApplication,
)
from PySide6.QtCore import Qt, Signal, QThread
from PySide6.QtGui import QFont

from core.env_detector import EnvironmentProfile
from services.environment_manager import EnvironmentManager
from utils.logger import logger


class DetectWorker(QThread):
    """后台环境检测线程"""
    finished = Signal(object)  # EnvironmentProfile
    error = Signal(str)

    def __init__(self, mode="auto", params=None):
        super().__init__()
        self.mode = mode
        self.params = params or {}

    def run(self):
        try:
            env_mgr = EnvironmentManager()
            if self.mode == "auto":
                profile = env_mgr.auto_detect()
            else:
                profile = env_mgr.manual_create(self.params)
            self.finished.emit(profile)
        except Exception as e:
            self.error.emit(str(e))


class EnvCheckTab(QWidget):
    """环境检查标签页 — 训练前置入口"""

    env_detected = Signal(object)     # 环境检测完成
    env_applied = Signal(object)      # 应用到训练配置

    def __init__(self):
        super().__init__()
        self.env_manager = EnvironmentManager()
        self.current_profile: EnvironmentProfile = None
        self._detect_worker = None
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        # 标题
        title = QLabel("🔍 环境检查 — 训练前的第一步")
        title.setObjectName("tab_title")
        title_font = QFont()
        title_font.setPointSize(16)
        title_font.setBold(True)
        title.setFont(title_font)
        layout.addWidget(title)

        desc = QLabel("在配置训练参数之前，先了解这台机器的能力边界。自动检测硬件/软件环境，获取最优训练参数推荐。")
        desc.setStyleSheet("color: #5f6368; font-size: 13px;")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        # ─── 模式选择 ───
        mode_group = QGroupBox("模式选择")
        mode_layout = QHBoxLayout(mode_group)

        self.rb_auto = QRadioButton("本机自动检测")
        self.rb_manual = QRadioButton("手动填写环境参数（远程/云端 GPU）")
        self.mode_group = QButtonGroup()
        self.mode_group.addButton(self.rb_auto, 0)
        self.mode_group.addButton(self.rb_manual, 1)
        self.rb_auto.setChecked(True)

        mode_layout.addWidget(self.rb_auto)
        mode_layout.addWidget(self.rb_manual)
        mode_layout.addStretch()

        self.cb_profiles = QComboBox()
        self.cb_profiles.setMinimumWidth(200)
        self.cb_profiles.addItem("加载已保存方案...")
        mode_layout.addWidget(QLabel(""))
        mode_layout.addWidget(self.cb_profiles)
        self.btn_load = QPushButton("加载")
        self.btn_load.setObjectName("btn_secondary")
        self.btn_load.setFixedWidth(60)
        self.btn_load.clicked.connect(self._load_profile)
        mode_layout.addWidget(self.btn_load)

        layout.addWidget(mode_group)

        # ─── 自动检测区域 ───
        self.auto_panel = QWidget()
        auto_layout = QVBoxLayout(self.auto_panel)
        auto_layout.setContentsMargins(0, 0, 0, 0)

        self.btn_detect = QPushButton("🔍 一键检测环境")
        self.btn_detect.setMinimumHeight(44)
        self.btn_detect.setObjectName("btn_success")
        self.btn_detect.clicked.connect(self._start_auto_detect)
        auto_layout.addWidget(self.btn_detect)

        self.lbl_detect_status = QLabel("点击按钮开始检测本机 GPU / CPU / 内存 / 磁盘 / 软件环境")
        self.lbl_detect_status.setStyleSheet("color: #5f6368; padding: 8px;")
        self.lbl_detect_status.setWordWrap(True)
        auto_layout.addWidget(self.lbl_detect_status)

        layout.addWidget(self.auto_panel)

        # ─── 手动填写区域 ───
        self.manual_panel = self._create_manual_panel()
        self.manual_panel.hide()
        layout.addWidget(self.manual_panel)

        # ─── 检测结果区域 ───
        self.result_panel = QGroupBox("检测结果")
        result_layout = QVBoxLayout(self.result_panel)

        self.result_content = QLabel("暂无检测结果")
        self.result_content.setWordWrap(True)
        self.result_content.setMinimumHeight(200)
        self.result_content.setStyleSheet("""
            QLabel {
                background-color: #ffffff;
                border: 1px solid #dadce0;
                border-radius: 6px;
                padding: 16px;
                font-size: 13px;
                line-height: 1.6;
            }
        """)
        result_layout.addWidget(self.result_content)

        # 操作按钮
        btn_row = QHBoxLayout()
        self.btn_save = QPushButton("💾 保存环境方案")
        self.btn_save.setObjectName("btn_secondary")
        self.btn_save.clicked.connect(self._save_profile)
        self.btn_save.setEnabled(False)
        btn_row.addWidget(self.btn_save)

        btn_row.addStretch()

        self.btn_apply = QPushButton("📋 应用到训练配置 →")
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self._apply_to_training)
        btn_row.addWidget(self.btn_apply)

        result_layout.addLayout(btn_row)
        layout.addWidget(self.result_panel)

        # 模式切换
        self.mode_group.buttonClicked.connect(self._on_mode_changed)

        # 加载已保存方案列表
        self._refresh_profile_list()

        layout.addStretch()

    def _create_manual_panel(self) -> QWidget:
        """创建手动填写面板"""
        panel = QWidget()
        layout = QVBoxLayout(panel)

        grid = QGridLayout()
        grid.setSpacing(10)

        # GPU 信息
        grid.addWidget(QLabel("<b>GPU 信息</b>"), 0, 0, 1, 2)
        grid.addWidget(QLabel("GPU 型号:"), 1, 0)
        self.txt_gpu_name = QLineEdit()
        self.txt_gpu_name.setPlaceholderText("如 RTX 4090")
        grid.addWidget(self.txt_gpu_name, 1, 1)

        grid.addWidget(QLabel("显存大小 (MB):"), 2, 0)
        self.spin_vram = QSpinBox()
        self.spin_vram.setRange(0, 999999)
        self.spin_vram.setValue(8192)
        self.spin_vram.setSingleStep(1024)
        grid.addWidget(self.spin_vram, 2, 1)

        grid.addWidget(QLabel("GPU 数量:"), 3, 0)
        self.spin_gpu_count = QSpinBox()
        self.spin_gpu_count.setRange(0, 8)
        self.spin_gpu_count.setValue(1)
        grid.addWidget(self.spin_gpu_count, 3, 1)

        # CPU / 内存
        grid.addWidget(QLabel("<b>CPU / 内存</b>"), 4, 0, 1, 2)
        grid.addWidget(QLabel("CPU 核心数:"), 5, 0)
        self.spin_cpu = QSpinBox()
        self.spin_cpu.setRange(1, 256)
        self.spin_cpu.setValue(8)
        grid.addWidget(self.spin_cpu, 5, 1)

        grid.addWidget(QLabel("内存大小 (GB):"), 6, 0)
        self.spin_ram = QSpinBox()
        self.spin_ram.setRange(1, 2048)
        self.spin_ram.setValue(16)
        grid.addWidget(self.spin_ram, 6, 1)

        # 磁盘
        grid.addWidget(QLabel("<b>磁盘</b>"), 7, 0, 1, 2)
        grid.addWidget(QLabel("可用空间 (GB):"), 8, 0)
        self.spin_disk = QSpinBox()
        self.spin_disk.setRange(1, 99999)
        self.spin_disk.setValue(100)
        grid.addWidget(self.spin_disk, 8, 1)

        # 软件（可选）
        grid.addWidget(QLabel("<b>软件环境（可选）</b>"), 9, 0, 1, 2)
        grid.addWidget(QLabel("CUDA 版本:"), 10, 0)
        self.txt_cuda = QLineEdit()
        self.txt_cuda.setPlaceholderText("如 12.4")
        grid.addWidget(self.txt_cuda, 10, 1)

        self.cb_cuda_available = QCheckBox("CUDA 可用")
        self.cb_cuda_available.setChecked(True)
        grid.addWidget(self.cb_cuda_available, 11, 1)

        layout.addLayout(grid)

        btn_row = QHBoxLayout()
        self.btn_manual_detect = QPushButton("校验并生成推荐方案 →")
        self.btn_manual_detect.clicked.connect(self._start_manual_detect)
        btn_row.addWidget(self.btn_manual_detect)

        self.btn_fill_current = QPushButton("从本机自动填充当前值")
        self.btn_fill_current.setObjectName("btn_secondary")
        self.btn_fill_current.clicked.connect(self._fill_from_current)
        btn_row.addWidget(self.btn_fill_current)

        layout.addLayout(btn_row)
        return panel

    # ─── 模式切换 ───

    def _on_mode_changed(self, btn):
        mode = self.mode_group.id(btn)
        self.auto_panel.setVisible(mode == 0)
        self.manual_panel.setVisible(mode == 1)

    # ─── 自动检测 ───

    def _start_auto_detect(self):
        """启动本机自动检测"""
        self.btn_detect.setEnabled(False)
        self.btn_detect.setText("⏳ 检测中...")
        self.lbl_detect_status.setText("正在检测 GPU / CPU / 内存 / 磁盘 / 软件环境...")
        QApplication.processEvents()

        self._detect_worker = DetectWorker(mode="auto")
        self._detect_worker.finished.connect(self._on_detect_finished)
        self._detect_worker.error.connect(self._on_detect_error)
        self._detect_worker.start()

    # ─── 手动检测 ───

    def _start_manual_detect(self):
        """启动手动填写检测"""
        params = {
            "gpu_name": self.txt_gpu_name.text().strip(),
            "vram_mb": self.spin_vram.value(),
            "cpu_cores": self.spin_cpu.value(),
            "ram_gb": self.spin_ram.value(),
            "disk_free_gb": self.spin_disk.value(),
            "cuda_version": self.txt_cuda.text().strip(),
            "cuda_available": self.cb_cuda_available.isChecked(),
        }
        self.btn_manual_detect.setEnabled(False)
        self.btn_manual_detect.setText("⏳ 检测中...")
        QApplication.processEvents()

        self._detect_worker = DetectWorker(mode="manual", params=params)
        self._detect_worker.finished.connect(self._on_detect_finished)
        self._detect_worker.error.connect(self._on_detect_error)
        self._detect_worker.start()

    def _on_detect_finished(self, profile: EnvironmentProfile):
        """检测完成"""
        self.current_profile = profile
        self._display_result(profile)
        self.env_detected.emit(profile)

        # 恢复按钮
        self.btn_detect.setEnabled(True)
        self.btn_detect.setText("🔍 重新检测")
        self.btn_manual_detect.setEnabled(True)
        self.btn_manual_detect.setText("校验并生成推荐方案 →")
        self.btn_save.setEnabled(True)
        self.btn_apply.setEnabled(True)

    def _on_detect_error(self, error_msg: str):
        """检测出错"""
        self.lbl_detect_status.setText(f"❌ 检测失败: {error_msg}")
        self.btn_detect.setEnabled(True)
        self.btn_detect.setText("🔍 重试检测")
        self.btn_manual_detect.setEnabled(True)
        self.btn_manual_detect.setText("校验并生成推荐方案 →")

    # ─── 结果显示 ───

    def _display_result(self, profile: EnvironmentProfile):
        """显示检测结果"""
        grade_colors = {
            "优秀": "#1e8e3e", "良好": "#188038", "可用": "#f9ab00",
            "勉强": "#e37400", "不足": "#ea4335",
        }
        grade_color = grade_colors.get(profile.env_grade, "#5f6368")

        # GPU 信息
        gpu_lines = []
        if profile.gpus:
            for g in profile.gpus:
                gpu_lines.append(
                    f"  <b>GPU[{g.index}]</b>: {g.name} | 显存: {g.vram_total_mb}MB "
                    f"| CUDA: {g.cuda_version} | 算力: {g.compute_capability}"
                )
        else:
            gpu_lines.append("  <b>GPU</b>: ❌ 未检测到独立显卡")

        # CPU 信息
        cpu_str = "未检测"
        if profile.cpu:
            cpu_str = (
                f"  <b>CPU</b>: {profile.cpu.model}<br>"
                f"  核心: {profile.cpu.physical_cores}物理/{profile.cpu.logical_cores}逻辑 | "
                f"内存: {profile.cpu.ram_total_gb}GB (可用 {profile.cpu.ram_free_gb}GB)"
            )

        # 磁盘
        disk_str = "未检测"
        if profile.disk:
            disk_str = f"  <b>磁盘</b>: {profile.disk.mount_point} | 可用 {profile.disk.free_gb}GB / 总计 {profile.disk.total_gb}GB"

        # 软件
        sw_str = "未检测"
        if profile.software:
            sw = profile.software
            sw_str = (
                f"  Python {sw.python_version} | PyTorch {sw.pytorch_version}<br>"
                f"  CUDA: {'✅ ' + sw.cuda_version if sw.cuda_available else '❌ 不可用'} | "
                f"ultralytics {sw.ultralytics_version}"
            )

        # 推荐参数
        scales_str = "、".join(profile.recommended_model_scales)
        rec_str = (
            f"<b>📊 推荐训练参数</b><br>"
            f"  Batch Size: <b>{profile.recommended_batch_size}</b> | "
            f"Image Size: <b>{profile.recommended_img_size}</b> | "
            f"Workers: <b>{profile.recommended_workers}</b> | "
            f"AMP: <b>{'✅ 开启' if profile.use_amp else '❌ 关闭'}</b><br>"
            f"  可用模型规模: <b>{scales_str}</b>"
        )

        # 警告
        warnings_html = ""
        if profile.warnings:
            warnings_html = "<br><b>⚠️ 注意事项</b><br>"
            for w in profile.warnings:
                warnings_html += f"  • {w.replace(chr(10), '<br>    ')}<br>"

        html = f"""
        <div style="line-height: 1.8;">
        <h3 style="color: {grade_color};">🏷️ 环境评级: {profile.env_grade}</h3>

        <p><b>🎮 显卡</b><br>{'<br>'.join(gpu_lines)}</p>

        <p><b>🖥️ 处理器 & 内存</b><br>{cpu_str}</p>

        <p><b>💾 存储</b><br>{disk_str}</p>

        <p><b>📋 软件环境</b><br>{sw_str}</p>

        <hr style="border: 1px solid #e8eaed;">

        <p>{rec_str}</p>
        {warnings_html}
        </div>
        """
        self.result_content.setText(html)
        self.lbl_detect_status.setText(f"✅ 检测完成 — 环境评级: {profile.env_grade}")

    # ─── 保存 / 加载方案 ───

    def _save_profile(self):
        if not self.current_profile:
            return
        try:
            self.current_profile.name = f"环境方案-{self.current_profile.env_grade}"
            profile_id = self.env_manager.save_profile(self.current_profile)
            QMessageBox.information(self, "保存成功", f"环境方案已保存 (ID: {profile_id})")
            self._refresh_profile_list()
        except Exception as e:
            QMessageBox.warning(self, "保存失败", str(e))

    def _load_profile(self):
        idx = self.cb_profiles.currentIndex()
        if idx <= 0:
            return
        profile_name = self.cb_profiles.currentText()
        profiles = self.env_manager.list_profiles()
        for p in profiles:
            if p.name == profile_name:
                self.current_profile = p
                self._display_result(p)
                self.env_detected.emit(p)
                self.btn_save.setEnabled(True)
                self.btn_apply.setEnabled(True)
                break

    def _refresh_profile_list(self):
        self.cb_profiles.clear()
        self.cb_profiles.addItem("加载已保存方案...")
        try:
            profiles = self.env_manager.list_profiles()
            for p in profiles:
                self.cb_profiles.addItem(p.name)
        except Exception:
            pass

    # ─── 应用到训练配置 ───

    def _apply_to_training(self):
        if not self.current_profile:
            QMessageBox.warning(self, "提示", "请先完成环境检测")
            return
        self.env_applied.emit(self.current_profile)

    # ─── 辅助 ───

    def _fill_from_current(self):
        """从本机自动填充手动表单"""
        try:
            profile = self.env_manager.auto_detect()
            if profile.gpus:
                g = profile.gpus[0]
                self.txt_gpu_name.setText(g.name)
                self.spin_vram.setValue(g.vram_total_mb)
                self.spin_gpu_count.setValue(len(profile.gpus))
            if profile.cpu:
                self.spin_cpu.setValue(profile.cpu.logical_cores)
                self.spin_ram.setValue(int(profile.cpu.ram_total_gb))
            if profile.disk:
                self.spin_disk.setValue(int(profile.disk.free_gb))
            if profile.software:
                if profile.software.cuda_version:
                    self.txt_cuda.setText(profile.software.cuda_version)
                self.cb_cuda_available.setChecked(profile.software.cuda_available)
            QMessageBox.information(self, "已填充", "已从本机自动读取当前环境参数")
        except Exception as e:
            QMessageBox.warning(self, "读取失败", f"无法读取本机环境: {e}")
