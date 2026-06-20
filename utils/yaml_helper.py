# YOLO 可视化训练工具 — YAML 解析/校验工具
import yaml
from pathlib import Path
from typing import Tuple, Optional, Dict


class YAMLHelper:
    """YAML 配置文件的解析、校验、合并工具"""

    @staticmethod
    def read_file(yaml_path: str) -> str:
        """读取 YAML 文件原始内容"""
        with open(yaml_path, "r", encoding="utf-8") as f:
            return f.read()

    @staticmethod
    def parse(yaml_path: str) -> Dict:
        """解析 YAML 为字典"""
        with open(yaml_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    @staticmethod
    def parse_content(content: str) -> Dict:
        """解析 YAML 字符串为字典"""
        return yaml.safe_load(content)

    @staticmethod
    def validate(yaml_path: str) -> Tuple[bool, str, Optional[Dict]]:
        """
        验证 YAML 结构合法性
        Returns:
            (is_valid, message, parsed_dict)
        """
        try:
            data = YAMLHelper.parse(yaml_path)
        except yaml.YAMLError as e:
            return False, f"YAML 语法错误: {e}", None
        except Exception as e:
            return False, f"文件读取失败: {e}", None

        if not isinstance(data, dict):
            return False, "YAML 根节点必须是字典", None

        # 检查必需字段
        if "nc" not in data:
            return False, "缺少 nc（类别数）字段", data

        # 检查模型结构
        has_backbone = "backbone" in data
        has_head = "head" in data
        has_scales = "scales" in data

        if not has_scales and not (has_backbone and has_head):
            return False, "缺少 scales 或 backbone/head 定义", data

        return True, "YAML 结构合法", data

    @staticmethod
    def write_yaml(data: Dict, output_path: str):
        """将字典写入 YAML 文件"""
        with open(output_path, "w", encoding="utf-8") as f:
            yaml.dump(data, f, default_flow_style=False, allow_unicode=True)

    @staticmethod
    def merge_configs(base_yaml: str, modules_yaml: str) -> str:
        """合并基础模型和改造模块的 YAML"""
        base = YAMLHelper.parse(base_yaml)
        modules = YAMLHelper.parse(modules_yaml)

        # 简单合并策略
        merged = {**base, **modules}
        return yaml.dump(merged, default_flow_style=False, allow_unicode=True)

    @staticmethod
    def get_model_scale_info(yaml_path: str) -> Dict:
        """提取模型结构摘要信息"""
        data = YAMLHelper.parse(yaml_path)
        scales = data.get("scales", {})
        return {
            "nc": data.get("nc", 0),
            "scales": list(scales.keys()) if scales else [],
            "has_backbone": "backbone" in data,
            "has_head": "head" in data,
        }
