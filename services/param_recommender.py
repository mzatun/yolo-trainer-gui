# YOLO 可视化训练工具 — 训练参数智能推荐引擎
from typing import List
from config.constants import VRAM_BATCH_MAP, VRAM_SCALE_MAP
from core.env_detector import EnvironmentProfile
from utils.logger import logger


class ParamRecommender:
    """根据环境 Profile 智能推荐训练参数。

    核心原则：宁可保守推荐，不给激进参数导致 OOM。
    """

    # ─── VRAM → batch_size ───
    @staticmethod
    def recommend_batch_size(vram_mb: int) -> int:
        """根据显存推荐 batch_size"""
        for threshold, batch in VRAM_BATCH_MAP:
            if vram_mb >= threshold:
                return batch
        return 1

    # ─── VRAM → 可用模型规模 ───
    @staticmethod
    def recommend_model_scales(vram_mb: int) -> List[str]:
        """根据显存推荐可用的模型规模列表"""
        for threshold, scales in VRAM_SCALE_MAP:
            if vram_mb >= threshold:
                return scales
        return ["n"]

    # ─── VRAM → image size ───
    @staticmethod
    def recommend_img_size(vram_mb: int) -> int:
        """推荐 image size"""
        if vram_mb >= 16000:
            return 1280
        elif vram_mb >= 8000:
            return 640
        else:
            return 640

    # ─── CPU 核心数 → workers ───
    @staticmethod
    def recommend_workers(cpu_cores: int) -> int:
        """推荐 DataLoader workers 数量"""
        return max(1, min(cpu_cores // 4, 16))

    # ─── 是否推荐混合精度 ───
    @staticmethod
    def recommend_amp(vram_mb: int) -> bool:
        """VRAM >= 8GB 时建议开启混合精度训练"""
        return vram_mb >= 8000

    # ─── 推荐 device ───
    @staticmethod
    def recommend_device(gpu_count: int) -> str:
        """推荐训练设备"""
        return "0" if gpu_count > 0 else "cpu"

    # ─── 综合推荐 ───
    def recommend(self, profile: EnvironmentProfile) -> EnvironmentProfile:
        """核心方法：基于环境 Profile 生成完整推荐参数"""
        vram = profile.total_vram_mb
        cpu_cores = profile.cpu.logical_cores if profile.cpu else 4

        profile.recommended_batch_size = self.recommend_batch_size(vram)
        profile.recommended_img_size = self.recommend_img_size(vram)
        profile.recommended_workers = self.recommend_workers(cpu_cores)
        profile.recommended_device = self.recommend_device(len(profile.gpus))
        profile.use_amp = self.recommend_amp(vram)
        profile.recommended_model_scales = self.recommend_model_scales(vram)

        logger.info(
            f"参数推荐: batch={profile.recommended_batch_size}, "
            f"imgsz={profile.recommended_img_size}, "
            f"workers={profile.recommended_workers}, "
            f"device={profile.recommended_device}, "
            f"amp={profile.use_amp}, "
            f"scales={profile.recommended_model_scales}"
        )
        return profile

    def get_recommendation_summary(self, profile: EnvironmentProfile) -> dict:
        """生成推荐摘要字典（便于 UI 展示）"""
        return {
            "batch_size": profile.recommended_batch_size,
            "img_size": profile.recommended_img_size,
            "workers": profile.recommended_workers,
            "device": profile.recommended_device,
            "use_amp": profile.use_amp,
            "model_scales": profile.recommended_model_scales,
            "unsupported_scales": self._unsupported_scales(profile.recommended_model_scales),
        }

    @staticmethod
    def _unsupported_scales(supported: List[str]) -> List[str]:
        """返回不推荐的模型规模"""
        all_scales = ["n", "s", "m", "l", "x"]
        return [s for s in all_scales if s not in supported]
