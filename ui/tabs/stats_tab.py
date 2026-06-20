# YOLO 可视化训练工具 — 统计分析标签页
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QTableWidget, QTableWidgetItem, QHeaderView, QFileDialog,
    QMessageBox, QComboBox, QGroupBox,
)
from PySide6.QtCore import Qt
import pandas as pd

from services.database import DatabaseService
from utils.logger import logger


class StatsTab(QWidget):
    """统计分析标签页"""

    def __init__(self):
        super().__init__()
        self.db = DatabaseService()
        self._init_ui()
        self._load_records()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        # 顶部操作栏
        top_bar = QHBoxLayout()

        self.cb_filter = QComboBox()
        self.cb_filter.addItems(["全部", "已完成", "失败", "已停止"])
        self.cb_filter.currentTextChanged.connect(self._load_records)
        top_bar.addWidget(QLabel("筛选:"))
        top_bar.addWidget(self.cb_filter)

        top_bar.addStretch()

        self.btn_export = QPushButton("📥 导出 CSV")
        self.btn_export.setObjectName("btn_secondary")
        self.btn_export.clicked.connect(self._export_csv)
        top_bar.addWidget(self.btn_export)

        layout.addLayout(top_bar)

        # 训练记录表格
        self.table = QTableWidget()
        self.table.setColumnCount(9)
        self.table.setHorizontalHeaderLabels([
            "ID", "模型名称", "状态", "mAP50", "mAP50-95",
            "Precision", "Recall", "Epochs", "创建时间"
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        layout.addWidget(self.table)

        # 底部操作
        bottom_bar = QHBoxLayout()
        self.btn_compare = QPushButton("📊 对比选中模型")
        self.btn_compare.clicked.connect(self._compare_models)
        bottom_bar.addWidget(self.btn_compare)

        self.btn_delete = QPushButton("🗑️ 删除记录")
        self.btn_delete.setObjectName("btn_danger")
        self.btn_delete.clicked.connect(self._delete_record)
        bottom_bar.addWidget(self.btn_delete)

        bottom_bar.addStretch()

        self.lbl_stats = QLabel("暂无训练记录")
        bottom_bar.addWidget(self.lbl_stats)

        layout.addLayout(bottom_bar)

    def _load_records(self):
        """加载训练记录"""
        filter_text = self.cb_filter.currentText()
        filters = {}
        if filter_text != "全部":
            filters["status"] = filter_text

        records = self.db.get_train_records(filters)

        self.table.setRowCount(len(records))
        for i, r in enumerate(records):
            self.table.setItem(i, 0, QTableWidgetItem(str(r.get("id", ""))))
            self.table.setItem(i, 1, QTableWidgetItem(r.get("model_name", "")))
            self.table.setItem(i, 2, QTableWidgetItem(r.get("status", "")))
            self.table.setItem(i, 3, QTableWidgetItem(str(round(r.get("mAP50", 0), 4))))
            self.table.setItem(i, 4, QTableWidgetItem(str(round(r.get("mAP50_95", 0), 4))))
            self.table.setItem(i, 5, QTableWidgetItem(str(round(r.get("precision", 0), 4))))
            self.table.setItem(i, 6, QTableWidgetItem(str(round(r.get("recall", 0), 4))))
            self.table.setItem(i, 7, QTableWidgetItem(str(r.get("epochs", ""))))
            self.table.setItem(i, 8, QTableWidgetItem(r.get("created_at", "")))

        self.lbl_stats.setText(f"共 {len(records)} 条记录")

    def _export_csv(self):
        """导出 CSV"""
        path, _ = QFileDialog.getSaveFileName(self, "导出 CSV", "training_records.csv", "CSV 文件 (*.csv)")
        if not path:
            return
        try:
            records = self.db.get_train_records()
            df = pd.DataFrame(records)
            df.to_csv(path, index=False, encoding="utf-8-sig")
            QMessageBox.information(self, "导出成功", f"已导出到:\n{path}")
        except Exception as e:
            QMessageBox.warning(self, "导出失败", str(e))

    def _compare_models(self):
        """对比选中模型"""
        selected_rows = set()
        for item in self.table.selectedItems():
            selected_rows.add(item.row())

        if len(selected_rows) < 2:
            QMessageBox.information(self, "提示", "请至少选择 2 条记录进行对比")
            return

        QMessageBox.information(self, "模型对比", f"已选择 {len(selected_rows)} 个模型，对比功能开发中...")

    def _delete_record(self):
        """删除记录"""
        row = self.table.currentRow()
        if row < 0:
            return

        record_id = int(self.table.item(row, 0).text())
        reply = QMessageBox.question(
            self, "确认删除", f"确定要删除记录 #{record_id} 吗？",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.db.delete_train_record(record_id)
            self._load_records()
            logger.info(f"已删除训练记录 #{record_id}")

    def refresh(self):
        """刷新数据（供外部调用）"""
        self._load_records()
