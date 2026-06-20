# YOLO 可视化训练工具 — UI 全局样式表 (QSS)
STYLE_QSS = """
/* ─── 全局 ─── */
QMainWindow {
    background-color: #f8f9fa;
}

QWidget {
    font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif;
    font-size: 13px;
    color: #202124;
}

/* ─── 标签页 ─── */
QTabWidget::pane {
    border: 1px solid #dadce0;
    background-color: #ffffff;
    border-radius: 4px;
}

QTabBar::tab {
    background-color: #f1f3f4;
    border: 1px solid #dadce0;
    padding: 8px 20px;
    margin-right: 2px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    font-size: 13px;
    font-weight: 500;
    color: #5f6368;
}

QTabBar::tab:selected {
    background-color: #ffffff;
    border-bottom: 2px solid #1a73e8;
    color: #1a73e8;
    font-weight: 600;
}

QTabBar::tab:hover:!selected {
    background-color: #e8eaed;
}

/* ─── 按钮 ─── */
QPushButton {
    background-color: #1a73e8;
    color: white;
    border: none;
    padding: 8px 16px;
    border-radius: 4px;
    font-weight: 500;
    font-size: 13px;
}

QPushButton:hover {
    background-color: #1557b0;
}

QPushButton:pressed {
    background-color: #0d47a1;
}

QPushButton:disabled {
    background-color: #dadce0;
    color: #80868b;
}

QPushButton#btn_secondary {
    background-color: #ffffff;
    color: #1a73e8;
    border: 1px solid #1a73e8;
}

QPushButton#btn_secondary:hover {
    background-color: #e8f0fe;
}

QPushButton#btn_danger {
    background-color: #ea4335;
}

QPushButton#btn_danger:hover {
    background-color: #d33426;
}

QPushButton#btn_success {
    background-color: #34a853;
}

QPushButton#btn_success:hover {
    background-color: #2d9249;
}

/* ─── 输入框 ─── */
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    border: 1px solid #dadce0;
    border-radius: 4px;
    padding: 6px 10px;
    background-color: #ffffff;
    font-size: 13px;
}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {
    border: 2px solid #1a73e8;
}

QComboBox::drop-down {
    border: none;
    padding-right: 8px;
}

/* ─── 表格 ─── */
QTableWidget {
    border: 1px solid #dadce0;
    gridline-color: #e8eaed;
    background-color: #ffffff;
    selection-background-color: #e8f0fe;
    selection-color: #202124;
}

QHeaderView::section {
    background-color: #f8f9fa;
    border: none;
    border-bottom: 2px solid #dadce0;
    padding: 8px;
    font-weight: 600;
    font-size: 13px;
}

/* ─── 文本框（日志） ─── */
QTextEdit#log_console {
    background-color: #1e1e1e;
    color: #d4d4d4;
    font-family: "Cascadia Code", "Consolas", "Courier New", monospace;
    font-size: 12px;
    border: 1px solid #333333;
    border-radius: 4px;
    padding: 8px;
}

/* ─── 分组框 ─── */
QGroupBox {
    border: 1px solid #dadce0;
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 16px;
    font-weight: 600;
    color: #202124;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}

/* ─── 复选框 ─── */
QCheckBox {
    spacing: 8px;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 2px solid #5f6368;
    border-radius: 2px;
}

QCheckBox::indicator:checked {
    background-color: #1a73e8;
    border-color: #1a73e8;
}

/* ─── 滚动条 ─── */
QScrollBar:vertical {
    background-color: #f8f9fa;
    width: 10px;
    border-radius: 5px;
}

QScrollBar::handle:vertical {
    background-color: #dadce0;
    border-radius: 5px;
    min-height: 30px;
}

QScrollBar::handle:vertical:hover {
    background-color: #bdc1c6;
}

/* ─── 进度条 ─── */
QProgressBar {
    border: 1px solid #dadce0;
    border-radius: 4px;
    text-align: center;
    background-color: #f1f3f4;
    height: 20px;
}

QProgressBar::chunk {
    background-color: #1a73e8;
    border-radius: 3px;
}

/* ─── 状态栏 ─── */
QStatusBar {
    background-color: #f8f9fa;
    border-top: 1px solid #dadce0;
    color: #5f6368;
    font-size: 12px;
}

/* ─── 工具提示 ─── */
QToolTip {
    background-color: #202124;
    color: #ffffff;
    border: none;
    border-radius: 4px;
    padding: 6px 10px;
    font-size: 12px;
}

/* ─── 环境卡片样式 ─── */
QFrame#env_card {
    background-color: #ffffff;
    border: 1px solid #dadce0;
    border-radius: 8px;
    padding: 16px;
}

QFrame#env_card:hover {
    border-color: #1a73e8;
    box-shadow: 0 2px 8px rgba(26, 115, 232, 0.15);
}

/* 等级颜色 */
QLabel#grade_excellent { color: #1e8e3e; font-weight: 700; }
QLabel#grade_good { color: #188038; font-weight: 600; }
QLabel#grade_adequate { color: #f9ab00; font-weight: 600; }
QLabel#grade_minimal { color: #e37400; font-weight: 600; }
QLabel#grade_insufficient { color: #ea4335; font-weight: 700; }
"""
