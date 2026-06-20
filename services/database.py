# YOLO 可视化训练工具 — SQLite 数据库服务
import sqlite3
import json
from pathlib import Path
from typing import Optional, List, Dict
from threading import Lock
from config.settings import DATABASE_PATH
from utils.logger import logger


class DatabaseService:
    """SQLite 数据库服务（线程安全单例）"""

    _instance = None
    _lock = Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if hasattr(self, "_initialized"):
            return
        self._initialized = True
        self._conn = sqlite3.connect(str(DATABASE_PATH), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()
        logger.info(f"数据库已连接: {DATABASE_PATH}")

    def _create_tables(self):
        """创建所有表"""
        cursor = self._conn.cursor()

        # 环境档案表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS environment_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'auto',
                gpu_json TEXT,
                cpu_json TEXT,
                disk_json TEXT,
                software_json TEXT,
                env_grade TEXT,
                total_vram_mb INTEGER DEFAULT 0,
                can_train INTEGER DEFAULT 1,
                warnings_json TEXT,
                recommended_params_json TEXT,
                created_at TEXT DEFAULT (datetime('now', 'localtime')),
                updated_at TEXT DEFAULT (datetime('now', 'localtime'))
            )
        """)

        # 训练记录表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS train_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                yaml_path TEXT NOT NULL,
                data_yaml TEXT NOT NULL,
                epochs INTEGER DEFAULT 100,
                batch_size INTEGER DEFAULT 16,
                img_size INTEGER DEFAULT 640,
                lr REAL DEFAULT 0.01,
                optimizer TEXT DEFAULT 'SGD',
                device TEXT DEFAULT '0',
                start_time TEXT,
                end_time TEXT,
                duration_seconds REAL,
                status TEXT DEFAULT 'pending',
                best_epoch INTEGER,
                mAP50 REAL,
                mAP50_95 REAL,
                precision REAL,
                recall REAL,
                best_pt_path TEXT,
                last_pt_path TEXT,
                results_csv TEXT,
                notes TEXT,
                env_profile_id INTEGER,
                created_at TEXT DEFAULT (datetime('now', 'localtime')),
                FOREIGN KEY (env_profile_id) REFERENCES environment_profiles(id)
            )
        """)

        # 训练配置预设表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS train_configs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                config_json TEXT NOT NULL,
                created_at TEXT DEFAULT (datetime('now', 'localtime'))
            )
        """)

        # 批量训练任务表
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS batch_tasks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                model_ids TEXT NOT NULL,
                status TEXT DEFAULT 'pending',
                created_at TEXT DEFAULT (datetime('now', 'localtime')),
                completed_at TEXT
            )
        """)

        # 索引
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_records_model ON train_records(model_name)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_records_status ON train_records(status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_records_created ON train_records(created_at)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_env_profiles_name ON environment_profiles(name)")

        self._conn.commit()

    # ─── 环境档案操作 ───

    def save_env_profile(self, profile_data: dict) -> int:
        """保存环境档案"""
        cursor = self._conn.cursor()
        cursor.execute("""
            INSERT INTO environment_profiles
                (name, source, gpu_json, cpu_json, disk_json, software_json,
                 env_grade, total_vram_mb, can_train, warnings_json, recommended_params_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            profile_data.get("name", "默认环境"),
            profile_data.get("source", "auto"),
            profile_data.get("gpu_json", "[]"),
            profile_data.get("cpu_json", "{}"),
            profile_data.get("disk_json", "{}"),
            profile_data.get("software_json", "{}"),
            profile_data.get("env_grade", ""),
            profile_data.get("total_vram_mb", 0),
            profile_data.get("can_train", 1),
            profile_data.get("warnings_json", "[]"),
            profile_data.get("recommended_params_json", "{}"),
        ))
        self._conn.commit()
        return cursor.lastrowid

    def get_env_profiles(self) -> List[Dict]:
        """获取所有环境档案"""
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM environment_profiles ORDER BY created_at DESC")
        return [dict(row) for row in cursor.fetchall()]

    def get_env_profile(self, profile_id: int) -> Optional[Dict]:
        """获取单个环境档案"""
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM environment_profiles WHERE id = ?", (profile_id,))
        row = cursor.fetchone()
        return dict(row) if row else None

    def delete_env_profile(self, profile_id: int):
        """删除环境档案"""
        cursor = self._conn.cursor()
        cursor.execute("DELETE FROM environment_profiles WHERE id = ?", (profile_id,))
        self._conn.commit()

    # ─── 训练记录操作 ───

    def save_train_record(self, record: dict) -> int:
        """保存训练记录"""
        cursor = self._conn.cursor()
        cursor.execute("""
            INSERT INTO train_records
                (model_name, yaml_path, data_yaml, epochs, batch_size, img_size,
                 lr, optimizer, device, start_time, end_time, duration_seconds,
                 status, best_epoch, mAP50, mAP50_95, precision, recall,
                 best_pt_path, last_pt_path, results_csv, notes, env_profile_id)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            record.get("model_name", ""),
            record.get("yaml_path", ""),
            record.get("data_yaml", ""),
            record.get("epochs", 100),
            record.get("batch_size", 16),
            record.get("img_size", 640),
            record.get("lr", 0.01),
            record.get("optimizer", "SGD"),
            record.get("device", "0"),
            record.get("start_time", ""),
            record.get("end_time", ""),
            record.get("duration_seconds", 0),
            record.get("status", "pending"),
            record.get("best_epoch", 0),
            record.get("mAP50", 0),
            record.get("mAP50_95", 0),
            record.get("precision", 0),
            record.get("recall", 0),
            record.get("best_pt_path", ""),
            record.get("last_pt_path", ""),
            record.get("results_csv", ""),
            record.get("notes", ""),
            record.get("env_profile_id"),
        ))
        self._conn.commit()
        return cursor.lastrowid

    def get_train_records(self, filters: dict = None) -> List[Dict]:
        """查询训练记录"""
        cursor = self._conn.cursor()
        query = "SELECT * FROM train_records"
        params = []

        if filters:
            conditions = []
            if "status" in filters:
                conditions.append("status = ?")
                params.append(filters["status"])
            if "model_name" in filters:
                conditions.append("model_name LIKE ?")
                params.append(f"%{filters['model_name']}%")
            if conditions:
                query += " WHERE " + " AND ".join(conditions)

        query += " ORDER BY created_at DESC"
        cursor.execute(query, params)
        return [dict(row) for row in cursor.fetchall()]

    def get_train_record(self, record_id: int) -> Optional[Dict]:
        """获取单条训练记录"""
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM train_records WHERE id = ?", (record_id,))
        row = cursor.fetchone()
        return dict(row) if row else None

    def delete_train_record(self, record_id: int):
        """删除训练记录"""
        cursor = self._conn.cursor()
        cursor.execute("DELETE FROM train_records WHERE id = ?", (record_id,))
        self._conn.commit()

    def update_train_record(self, record_id: int, updates: dict):
        """更新训练记录"""
        set_clause = ", ".join(f"{k} = ?" for k in updates.keys())
        values = list(updates.values()) + [record_id]
        cursor = self._conn.cursor()
        cursor.execute(f"UPDATE train_records SET {set_clause} WHERE id = ?", values)
        self._conn.commit()

    # ─── 统计查询 ───

    def get_training_success_rate(self, days: int = 30) -> float:
        """获取近 N 天训练成功率"""
        cursor = self._conn.cursor()
        cursor.execute("""
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN status = '已完成' THEN 1 ELSE 0 END) as completed
            FROM train_records
            WHERE created_at >= datetime('now', ? || ' days')
        """, (f"-{days}",))
        row = cursor.fetchone()
        if row and row["total"] > 0:
            return round(row["completed"] / row["total"] * 100, 1)
        return 0.0

    def close(self):
        """关闭数据库连接"""
        if self._conn:
            self._conn.close()
