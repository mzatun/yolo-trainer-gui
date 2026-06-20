# YOLO 可视化训练工具 — 环境管理服务
import json
from typing import List, Optional
from dataclasses import asdict

from core.env_detector import EnvironmentDetector, EnvironmentProfile, GPUInfo, CPUInfo
from services.param_recommender import ParamRecommender
from services.database import DatabaseService
from utils.logger import logger


class EnvironmentManager:
    """环境管理服务 — 协调检测、推荐、持久化"""

    def __init__(self):
        self.detector = EnvironmentDetector()
        self.recommender = ParamRecommender()
        self.db = DatabaseService()

    def auto_detect(self) -> EnvironmentProfile:
        """一键自动检测 → 评估 → 推荐参数"""
        profile = self.detector.detect_all()
        profile = self.detector.evaluate(profile)
        profile = self.recommender.recommend(profile)
        return profile

    def manual_create(self, params: dict) -> EnvironmentProfile:
        """用户手动填写环境参数 → 构建档案 → 评估 → 推荐"""
        profile = self.detector.build_from_template(params)
        profile = self.detector.evaluate(profile)
        profile = self.recommender.recommend(profile)
        return profile

    def save_profile(self, profile: EnvironmentProfile) -> int:
        """保存环境方案到数据库"""
        profile_data = self._profile_to_db_dict(profile)
        profile_id = self.db.save_env_profile(profile_data)
        profile.id = profile_id
        logger.info(f"环境方案已保存: id={profile_id}, name={profile.name}")
        return profile_id

    def load_profile(self, profile_id: int) -> Optional[EnvironmentProfile]:
        """从数据库加载环境方案"""
        data = self.db.get_env_profile(profile_id)
        if not data:
            return None
        return self._db_dict_to_profile(data)

    def load_latest_profile(self) -> Optional[EnvironmentProfile]:
        """加载最近一次保存的环境方案"""
        profiles = self.db.get_env_profiles()
        if profiles:
            return self._db_dict_to_profile(profiles[0])
        return None

    def list_profiles(self) -> List[EnvironmentProfile]:
        """列出所有已保存的环境方案"""
        profiles_data = self.db.get_env_profiles()
        return [self._db_dict_to_profile(p) for p in profiles_data]

    def delete_profile(self, profile_id: int):
        """删除环境方案"""
        self.db.delete_env_profile(profile_id)

    def apply_to_train_config(self, profile: EnvironmentProfile) -> dict:
        """将环境推荐参数导出为训练配置字典"""
        return {
            "batch_size": profile.recommended_batch_size,
            "img_size": profile.recommended_img_size,
            "workers": profile.recommended_workers,
            "device": profile.recommended_device,
            "amp": profile.use_amp,
            "recommended_scales": profile.recommended_model_scales,
        }

    def _profile_to_db_dict(self, profile: EnvironmentProfile) -> dict:
        """EnvironmentProfile → 数据库字典"""
        return {
            "name": profile.name,
            "source": profile.source,
            "gpu_json": json.dumps([asdict(g) if hasattr(g, '__dict__') else g for g in profile.gpus], ensure_ascii=False),
            "cpu_json": json.dumps(asdict(profile.cpu) if profile.cpu and hasattr(profile.cpu, '__dict__') else {}, ensure_ascii=False),
            "disk_json": json.dumps(asdict(profile.disk) if profile.disk and hasattr(profile.disk, '__dict__') else {}, ensure_ascii=False),
            "software_json": json.dumps(asdict(profile.software) if profile.software and hasattr(profile.software, '__dict__') else {}, ensure_ascii=False),
            "env_grade": profile.env_grade,
            "total_vram_mb": profile.total_vram_mb,
            "can_train": 1 if profile.can_train else 0,
            "warnings_json": json.dumps(profile.warnings, ensure_ascii=False),
            "recommended_params_json": json.dumps(self.apply_to_train_config(profile), ensure_ascii=False),
        }

    def _db_dict_to_profile(self, data: dict) -> EnvironmentProfile:
        """数据库字典 → EnvironmentProfile"""
        gpus = []
        try:
            for g in json.loads(data.get("gpu_json", "[]")):
                gpus.append(GPUInfo(**g))
        except (json.JSONDecodeError, TypeError):
            pass

        cpu = None
        try:
            cpu_dict = json.loads(data.get("cpu_json", "{}"))
            if cpu_dict:
                cpu = CPUInfo(**cpu_dict)
        except (json.JSONDecodeError, TypeError):
            pass

        # 推荐参数
        rec = json.loads(data.get("recommended_params_json", "{}"))

        return EnvironmentProfile(
            id=data.get("id"),
            name=data.get("name", "默认环境"),
            source=data.get("source", "auto"),
            created_at=data.get("created_at", ""),
            gpus=gpus,
            cpu=cpu,
            env_grade=data.get("env_grade", "未知"),
            total_vram_mb=data.get("total_vram_mb", 0),
            can_train=bool(data.get("can_train", 1)),
            warnings=json.loads(data.get("warnings_json", "[]")),
            recommended_batch_size=rec.get("batch_size", 16),
            recommended_img_size=rec.get("img_size", 640),
            recommended_workers=rec.get("workers", 4),
            recommended_device=rec.get("device", "cpu"),
            use_amp=rec.get("amp", False),
            recommended_model_scales=rec.get("recommended_scales", ["n"]),
        )
