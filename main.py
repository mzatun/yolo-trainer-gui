#!/usr/bin/env python3
# YOLO 可视化训练工具 — 主入口
import sys
import os
from pathlib import Path

# 确保项目根目录在 path 中
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QTabWidget, QStatusBar,
    QMessageBox, QWidget, QVBoxLayout, QMenuBar, QMenu,
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QIcon, QAction

from config.settings import WINDOW_TITLE, WINDOW_WIDTH, WINDOW_HEIGHT, APP_VERSION
from ui.styles import STYLE_QSS
from ui.tabs.env_check_tab import EnvCheckTab
from ui.tabs.model_tab import ModelTab
from ui.tabs.train_tab import TrainTab
from ui.tabs.stats_tab import StatsTab
from ui.tabs.toolbox_tab import ToolboxTab
from utils.logger import logger


class MainWindow(QMainWindow):
    """YOLO 可视化训练工具 — 主窗口"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(WINDOW_WIDTH, WINDOW_HEIGHT)
        self.setMinimumSize(1200, 700)

        # 环境检测数据（全局共享）
        self.env_profile = None
        self.env_manager = None  # 延迟导入

        self._init_ui()
        self._init_statusbar()
        self._apply_styles()

        # 启动后自动执行快速环境检测
        QTimer.singleShot(500, self._auto_env_check)

    def _init_ui(self):
        """初始化 UI"""
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # 标签页
        self.tab_widget = QTabWidget()

        # Tab 0: 环境检查 ⭐
        self.env_tab = EnvCheckTab()
        self.env_tab.env_detected.connect(self._on_env_ready)
        self.env_tab.env_applied.connect(self._on_env_applied)
        self.tab_widget.addTab(self.env_tab, "🔍 环境检查")

        # Tab 1: 模型选择
        self.model_tab = ModelTab()
        self.model_tab.model_selected.connect(self._on_model_selected)
        self.tab_widget.addTab(self.model_tab, "📦 模型选择")

        # Tab 2: 训练配置
        self.train_tab = TrainTab()
        self.tab_widget.addTab(self.train_tab, "⚙️ 训练配置")

        # Tab 3: 统计分析
        self.stats_tab = StatsTab()
        self.tab_widget.addTab(self.stats_tab, "📊 统计分析")

        # Tab 4: 模型工具箱
        self.toolbox_tab = ToolboxTab()
        self.tab_widget.addTab(self.toolbox_tab, "🧰 模型工具箱")

        layout.addWidget(self.tab_widget)

        # 默认显示环境检查 Tab
        self.tab_widget.setCurrentIndex(0)

        # 菜单栏
        self._init_menubar()

    def _init_menubar(self):
        """初始化菜单栏"""
        menubar = self.menuBar()

        # 帮助菜单
        help_menu = menubar.addMenu("帮助(&H)")

        # 关于
        about_action = QAction("关于(&A)", self)
        about_action.setStatusTip("查看软件版本和版权信息")
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _show_about(self):
        """显示关于对话框"""
        about_text = (
            f"<h2>YOLO 可视化训练工具</h2>"
            f"<p><b>版本：</b>v{APP_VERSION}</p>"
            f"<p><b>开发团队：</b>嘉应学院钟广锐老师团队</p>"
            f"<p><b>联系邮箱：</b>mzatun@qq.com</p>"
            f"<hr>"
            f"<p style='font-size:12px; color:#666;'>"
            f"本软件基于 PySide6 + Ultralytics 构建，"
            f"用于简化 YOLO 目标检测模型的训练、评估和部署流程。<br>"
            f"支持 260+ 种改进模型，提供环境自动检测、智能参数推荐、"
            f"训练可视化、模型导出等一站式功能。"
            f"</p>"
        )
        QMessageBox.about(self, f"关于 YOLO 可视化训练工具 v{APP_VERSION}", about_text)

    def _init_statusbar(self):
        """初始化状态栏"""
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        self.statusbar.showMessage("🟢 就绪 | 请先检测运行环境")

    def _apply_styles(self):
        """应用全局样式"""
        self.setStyleSheet(STYLE_QSS)

    def _auto_env_check(self):
        """自动执行快速环境检测（更新状态栏）"""
        try:
            from core.env_detector import EnvironmentDetector
            detector = EnvironmentDetector()
            info = detector.quick_check()

            gpu_str = info["gpu_name"] if info["gpu_name"] else "CPU Only"
            vram_str = info["vram"]
            grade = info["grade"]

            self.statusbar.showMessage(
                f"🟢 就绪 | GPU: {gpu_str} ({vram_str}) | 评级: {grade} | v{APP_VERSION}"
            )
        except Exception as e:
            logger.warning(f"自动环境检测失败: {e}")
            self.statusbar.showMessage(f"🟡 就绪 | 环境待检测 | v{APP_VERSION}")

    def _on_env_ready(self, profile):
        """环境检测完成回调"""
        self.env_profile = profile
        logger.info(f"环境就绪: 评级={profile.env_grade}, VRAM={profile.total_vram_mb}MB")

        # 更新状态栏
        gpu_name = profile.gpus[0].name if profile.gpus else "CPU Only"
        vram = f"{profile.total_vram_mb // 1024}GB" if profile.total_vram_mb >= 1024 else f"{profile.total_vram_mb}MB"
        self.statusbar.showMessage(
            f"🟢 环境就绪 | GPU: {gpu_name} ({vram}) | 评级: {profile.env_grade} | v{APP_VERSION}"
        )

        # 传递环境信息给模型选择 Tab（用于过滤不支持的模型规模）
        self.model_tab.set_env_profile(profile)
        # 传递环境信息给训练配置 Tab
        self.train_tab.set_env_profile(profile)

    def _on_env_applied(self, profile):
        """环境方案应用到训练配置"""
        # 切换到训练配置 Tab
        self.tab_widget.setCurrentIndex(2)
        self.train_tab.apply_env_recommendations(profile)

    def _on_model_selected(self, yaml_path: str):
        """模型选择回调"""
        self.train_tab.set_model_yaml(yaml_path)


def launch():
    """启动 GUI 应用"""
    app = QApplication(sys.argv)
    app.setApplicationName("YOLOTrainer")
    app.setApplicationVersion(APP_VERSION)

    # Windows 任务栏图标
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("yolo_trainer_gui")
        except Exception:
            pass

    window = MainWindow()
    window.show()

    logger.info(f"YOLO 可视化训练工具 v{APP_VERSION} 已启动")
    sys.exit(app.exec())


if __name__ == "__main__":
    launch()
