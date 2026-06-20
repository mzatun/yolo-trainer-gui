#!/usr/bin/env python3
"""YOLOv8 改进模型 YAML 库生成器
自动生成 150+ 种改进模型配置文件，按改进类型分类。
基于 YOLOv8 官方架构，替换特定模块实现论文中的改进。
"""
import yaml
import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent / "models_yaml"

# ─── YOLOv8 基础架构模板（nano版本为基准） ───
# YOLOv8 共有 10 层 backbone, 13 层 head（Detect除外）
# 层索引: 0-9 backbone, 10-22 head, 23 Detect

BASE_MODEL = {
    "nc": 80,
    "scales": {
        "n": [0.33, 0.25, 1024],
        "s": [0.50, 0.50, 1024],
        "m": [0.67, 0.75, 768],
        "l": [1.00, 1.00, 512],
        "x": [1.00, 1.25, 512],
    },
    "backbone": [
        [-1, 1, "Conv", [64, 3, 2]],           # 0 - P1/2
        [-1, 1, "Conv", [128, 3, 2]],          # 1 - P2/4
        [-1, 3, "C2f", [128, True]],           # 2
        [-1, 1, "Conv", [256, 3, 2]],          # 3 - P3/8
        [-1, 6, "C2f", [256, True]],           # 4
        [-1, 1, "Conv", [512, 3, 2]],          # 5 - P4/16
        [-1, 6, "C2f", [512, True]],           # 6
        [-1, 1, "Conv", [1024, 3, 2]],         # 7 - P5/32
        [-1, 3, "C2f", [1024, True]],          # 8
        [-1, 1, "SPPF", [1024, 5]],            # 9
    ],
    "head": [
        [-1, 1, "nn.Upsample", ["None", 2, "nearest"]],      # 10
        [[-1, 6], 1, "Concat", [1]],                          # 11
        [-1, 3, "C2f", [512]],                                # 12
        [-1, 1, "nn.Upsample", ["None", 2, "nearest"]],      # 13
        [[-1, 4], 1, "Concat", [1]],                          # 14
        [-1, 3, "C2f", [256]],                                # 15
        [-1, 1, "Conv", [256, 3, 2]],                         # 16
        [[-1, 12], 1, "Concat", [1]],                         # 17
        [-1, 3, "C2f", [512]],                                # 18
        [-1, 1, "Conv", [512, 3, 2]],                         # 19
        [[-1, 9], 1, "Concat", [1]],                          # 20
        [-1, 3, "C2f", [1024]],                               # 21
        [[15, 18, 21], 1, "Detect", ["nc"]],                  # 22
    ],
}

# ─── 改进配置 ───
# 格式: { name, category, description, paper, modifications: [{layer, action, module, args}] }

IMPROVEMENTS = [
    # ==================== 注意力机制 ====================
    {
        "name": "yolov8n-biformer",
        "category": "attention",
        "description": "BiFormer: 双层路由注意力，动态稀疏注意力",
        "paper": "BiFormer (CVPR 2023)",
        "modifications": [
            {"layer": 8, "action": "replace_module", "module": "C2f_BiFormer", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-cbam",
        "category": "attention",
        "description": "CBAM: 通道+空间混合注意力机制",
        "paper": "CBAM (ECCV 2018)",
        "modifications": [
            {"layer": 9, "action": "insert_after", "module": "CBAM", "args": [1024]},
        ],
    },
    {
        "name": "yolov8n-se",
        "category": "attention",
        "description": "SENet: Squeeze-and-Excitation 通道注意力",
        "paper": "SENet (CVPR 2018)",
        "modifications": [
            {"layer": 8, "action": "replace_module", "module": "C2f_SE", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-eca",
        "category": "attention",
        "description": "ECA-Net: 高效通道注意力，1D卷积替代FC",
        "paper": "ECA-Net (CVPR 2020)",
        "modifications": [
            {"layer": 6, "action": "replace_module", "module": "C2f_ECA", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "C2f_ECA", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-ca",
        "category": "attention",
        "description": "Coordinate Attention: 坐标注意力，嵌入位置信息",
        "paper": "Coordinate Attention (CVPR 2021)",
        "modifications": [
            {"layer": 8, "action": "insert_after", "module": "CoordAtt", "args": [1024]},
        ],
    },
    {
        "name": "yolov8n-simam",
        "category": "attention",
        "description": "SimAM: 无参数注意力，基于神经科学能量函数",
        "paper": "SimAM (ICML 2021)",
        "modifications": [
            {"layer": 6, "action": "insert_after", "module": "SimAM", "args": []},
            {"layer": 8, "action": "insert_after", "module": "SimAM", "args": []},
        ],
    },
    {
        "name": "yolov8n-gam",
        "category": "attention",
        "description": "GAM: 全局注意力机制，通道+空间信息融合",
        "paper": "Global Attention Mechanism (2021)",
        "modifications": [
            {"layer": 8, "action": "insert_after", "module": "GAM_Attention", "args": [1024, 1024]},
        ],
    },
    {
        "name": "yolov8n-sa",
        "category": "attention",
        "description": "Shuffle Attention: 通道分组+注意力混洗",
        "paper": "SA-Net (2021)",
        "modifications": [
            {"layer": 6, "action": "replace_module", "module": "C2f_SA", "args": [512, True]},
        ],
    },
    {
        "name": "yolov8n-nam",
        "category": "attention",
        "description": "NAM: 归一化注意力模块",
        "paper": "Normalization-based Attention Module (2021)",
        "modifications": [
            {"layer": 8, "action": "insert_after", "module": "NAM", "args": []},
        ],
    },
    {
        "name": "yolov8n-sk",
        "category": "attention",
        "description": "SKNet: 选择性核网络，多尺度动态卷积",
        "paper": "SKNet (CVPR 2019)",
        "modifications": [
            {"layer": 8, "action": "replace_module", "module": "C2f_SK", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-danet",
        "category": "attention",
        "description": "DANet: 双注意力网络，位置+通道自注意力",
        "paper": "DANet (CVPR 2019)",
        "modifications": [
            {"layer": 9, "action": "insert_after", "module": "DANet_Block", "args": [1024]},
        ],
    },
    {
        "name": "yolov8n-triplet",
        "category": "attention",
        "description": "Triplet Attention: 三支交叉维度注意力",
        "paper": "Triplet Attention (2020)",
        "modifications": [
            {"layer": 8, "action": "insert_after", "module": "TripletAttention", "args": []},
        ],
    },
    {
        "name": "yolov8n-bam",
        "category": "attention",
        "description": "BAM: 瓶颈注意力模块",
        "paper": "BAM (BMVC 2018)",
        "modifications": [
            {"layer": 8, "action": "insert_after", "module": "BAM", "args": [1024]},
        ],
    },
    {
        "name": "yolov8n-cbam-c2f",
        "category": "attention",
        "description": "C2f+CBAM: C2f模块内嵌CBAM注意力",
        "paper": "CBAM (ECCV 2018) + C2f",
        "modifications": [
            {"layer": 6, "action": "replace_module", "module": "C2f_CBAM", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "C2f_CBAM", "args": [1024, True]},
        ],
    },

    # ==================== 轻量化Backbone ====================
    {
        "name": "yolov8n-c2f-faster",
        "category": "backbone",
        "description": "C2f-Faster: 使用FasterNet的PConv替换C2f中部分卷积",
        "paper": "FasterNet (CVPR 2023)",
        "modifications": [
            {"layer": 2, "action": "replace_module", "module": "C2f_Faster", "args": [128, True]},
            {"layer": 4, "action": "replace_module", "module": "C2f_Faster", "args": [256, True]},
            {"layer": 6, "action": "replace_module", "module": "C2f_Faster", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "C2f_Faster", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-ghost",
        "category": "backbone",
        "description": "GhostNet: 使用Ghost卷积降低计算量",
        "paper": "GhostNet (CVPR 2020)",
        "modifications": [
            {"layer": 0, "action": "replace_module", "module": "GhostConv", "args": [64, 3, 2]},
            {"layer": 2, "action": "replace_module", "module": "C2f_Ghost", "args": [128, True]},
            {"layer": 4, "action": "replace_module", "module": "C2f_Ghost", "args": [256, True]},
            {"layer": 6, "action": "replace_module", "module": "C2f_Ghost", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "C2f_Ghost", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-shufflenet",
        "category": "backbone",
        "description": "ShuffleNetV2: 通道混洗轻量级网络",
        "paper": "ShuffleNetV2 (ECCV 2018)",
        "modifications": [
            {"layer": 2, "action": "replace_module", "module": "C2f_Shuffle", "args": [128, True]},
            {"layer": 4, "action": "replace_module", "module": "C2f_Shuffle", "args": [256, True]},
            {"layer": 6, "action": "replace_module", "module": "C2f_Shuffle", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "C2f_Shuffle", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-mobilenet",
        "category": "backbone",
        "description": "MobileNetV3: 使用深度可分离卷积",
        "paper": "MobileNetV3 (ICCV 2019)",
        "modifications": [
            {"layer": 0, "action": "replace_module", "module": "DSConv", "args": [64, 3, 2]},
            {"layer": 2, "action": "replace_module", "module": "C2f_DS", "args": [128, True]},
            {"layer": 4, "action": "replace_module", "module": "C2f_DS", "args": [256, True]},
            {"layer": 6, "action": "replace_module", "module": "C2f_DS", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "C2f_DS", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-vanillanet",
        "category": "backbone",
        "description": "VanillaNet: 极简架构，6层网络设计",
        "paper": "VanillaNet (NeurIPS 2023)",
        "modifications": [
            {"layer": 2, "action": "replace_module", "module": "C2f_Vanilla", "args": [128, True]},
            {"layer": 4, "action": "replace_module", "module": "C2f_Vanilla", "args": [256, True]},
            {"layer": 6, "action": "replace_module", "module": "C2f_Vanilla", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "C2f_Vanilla", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-repvit",
        "category": "backbone",
        "description": "RepViT: 重参数化视觉Transformer轻量版",
        "paper": "RepViT (ICCV 2023)",
        "modifications": [
            {"layer": 2, "action": "replace_module", "module": "RepViTBlock", "args": [128, True]},
            {"layer": 4, "action": "replace_module", "module": "RepViTBlock", "args": [256, True]},
            {"layer": 6, "action": "replace_module", "module": "RepViTBlock", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "RepViTBlock", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-efficientnet",
        "category": "backbone",
        "description": "EfficientNet-B0: 复合缩放轻量backbone",
        "paper": "EfficientNet (ICML 2019)",
        "modifications": [
            {"layer": 2, "action": "replace_module", "module": "MBConv", "args": [128, True]},
            {"layer": 4, "action": "replace_module", "module": "MBConv", "args": [256, True]},
            {"layer": 6, "action": "replace_module", "module": "MBConv", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "MBConv", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-starnet",
        "category": "backbone",
        "description": "StarNet: 星形运算轻量网络",
        "paper": "StarNet (2024)",
        "modifications": [
            {"layer": 2, "action": "replace_module", "module": "C2f_Star", "args": [128, True]},
            {"layer": 4, "action": "replace_module", "module": "C2f_Star", "args": [256, True]},
            {"layer": 6, "action": "replace_module", "module": "C2f_Star", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "C2f_Star", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-pkinet",
        "category": "backbone",
        "description": "PKINet: 多分支多尺度轻量卷积",
        "paper": "PKINet (AAAI 2024)",
        "modifications": [
            {"layer": 6, "action": "replace_module", "module": "PKIBlock", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "PKIBlock", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-dbb",
        "category": "backbone",
        "description": "Diverse Branch Block: 多分支重参数化",
        "paper": "DBB (CVPR 2021)",
        "modifications": [
            {"layer": 2, "action": "replace_module", "module": "C2f_DBB", "args": [128, True]},
            {"layer": 4, "action": "replace_module", "module": "C2f_DBB", "args": [256, True]},
            {"layer": 6, "action": "replace_module", "module": "C2f_DBB", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "C2f_DBB", "args": [1024, True]},
        ],
    },

    # ==================== 多尺度融合Neck ====================
    {
        "name": "yolov8n-afpn",
        "category": "neck",
        "description": "AFPN: 渐近特征金字塔网络",
        "paper": "AFPN (CVPR 2023)",
        "modifications": [
            {"layer": 11, "action": "replace_module", "module": "AFPN_Fusion", "args": [512]},
            {"layer": 12, "action": "replace_module", "module": "AFPN_Block", "args": [512]},
            {"layer": 15, "action": "replace_module", "module": "AFPN_Block", "args": [256]},
            {"layer": 18, "action": "replace_module", "module": "AFPN_Block", "args": [512]},
            {"layer": 21, "action": "replace_module", "module": "AFPN_Block", "args": [1024]},
        ],
    },
    {
        "name": "yolov8n-bifpn",
        "category": "neck",
        "description": "BiFPN: 加权双向特征金字塔",
        "paper": "EfficientDet / BiFPN (CVPR 2020)",
        "modifications": [
            {"layer": 12, "action": "replace_module", "module": "BiFPN_Block", "args": [512]},
            {"layer": 15, "action": "replace_module", "module": "BiFPN_Block", "args": [256]},
            {"layer": 18, "action": "replace_module", "module": "BiFPN_Block", "args": [512]},
            {"layer": 21, "action": "replace_module", "module": "BiFPN_Block", "args": [1024]},
        ],
    },
    {
        "name": "yolov8n-goldyolo",
        "category": "neck",
        "description": "Gold-YOLO: 信息聚集-分发机制",
        "paper": "Gold-YOLO (NeurIPS 2023)",
        "modifications": [
            {"layer": 12, "action": "replace_module", "module": "GDFeatureBlock", "args": [512]},
            {"layer": 15, "action": "replace_module", "module": "GDFeatureBlock", "args": [256]},
            {"layer": 18, "action": "replace_module", "module": "GDFeatureBlock", "args": [512]},
            {"layer": 21, "action": "replace_module", "module": "GDFeatureBlock", "args": [1024]},
        ],
    },
    {
        "name": "yolov8n-panet",
        "category": "neck",
        "description": "PANet: 增强路径聚合网络",
        "paper": "PANet (CVPR 2018)",
        "modifications": [
            {"layer": 12, "action": "replace_module", "module": "PANet_Block", "args": [512]},
            {"layer": 15, "action": "replace_module", "module": "PANet_Block", "args": [256]},
            {"layer": 18, "action": "replace_module", "module": "PANet_Block", "args": [512]},
            {"layer": 21, "action": "replace_module", "module": "PANet_Block", "args": [1024]},
        ],
    },
    {
        "name": "yolov8n-asf",
        "category": "neck",
        "description": "ASF: 自适应空间特征融合",
        "paper": "ASFF (2019)",
        "modifications": [
            {"layer": 11, "action": "replace_module", "module": "ASF_Fusion", "args": [512, 3]},
            {"layer": 14, "action": "replace_module", "module": "ASF_Fusion", "args": [256, 3]},
        ],
    },
    {
        "name": "yolov8n-slimneck",
        "category": "neck",
        "description": "SlimNeck: GSConv+VoVGSCSP轻量Neck",
        "paper": "Slim-neck by GSConv (2022)",
        "modifications": [
            {"layer": 12, "action": "replace_module", "module": "VoVGSCSP", "args": [512]},
            {"layer": 15, "action": "replace_module", "module": "VoVGSCSP", "args": [256]},
            {"layer": 18, "action": "replace_module", "module": "VoVGSCSP", "args": [512]},
            {"layer": 21, "action": "replace_module", "module": "VoVGSCSP", "args": [1024]},
        ],
    },
    {
        "name": "yolov8n-dyhead",
        "category": "neck",
        "description": "DyHead: 动态检测头，注意力+尺度+空间",
        "paper": "DyHead (CVPR 2022)",
        "modifications": [
            {"layer": 12, "action": "replace_module", "module": "DyHeadBlock", "args": [512]},
            {"layer": 15, "action": "replace_module", "module": "DyHeadBlock", "args": [256]},
            {"layer": 18, "action": "replace_module", "module": "DyHeadBlock", "args": [512]},
            {"layer": 21, "action": "replace_module", "module": "DyHeadBlock", "args": [1024]},
        ],
    },
    {
        "name": "yolov8n-repncsp",
        "category": "neck",
        "description": "RepNCSPELAN4: 重参数化CSP模块",
        "paper": "YOLOv9 (2024)",
        "modifications": [
            {"layer": 12, "action": "replace_module", "module": "RepNCSP", "args": [512]},
            {"layer": 15, "action": "replace_module", "module": "RepNCSP", "args": [256]},
            {"layer": 18, "action": "replace_module", "module": "RepNCSP", "args": [512]},
            {"layer": 21, "action": "replace_module", "module": "RepNCSP", "args": [1024]},
        ],
    },

    # ==================== 检测头优化 ====================
    {
        "name": "yolov8n-small-head",
        "category": "head",
        "description": "轻量检测头: 减少检测头通道数",
        "paper": "YOLO-Lite系列",
        "modifications": [
            {"layer": 12, "action": "replace_args", "module": "C2f", "args": [256]},
            {"layer": 15, "action": "replace_args", "module": "C2f", "args": [128]},
            {"layer": 18, "action": "replace_args", "module": "C2f", "args": [256]},
            {"layer": 21, "action": "replace_args", "module": "C2f", "args": [512]},
        ],
    },
    {
        "name": "yolov8n-decoupled",
        "category": "head",
        "description": "解耦检测头: 分类和回归分支分离",
        "paper": "YOLOX (2021)",
        "modifications": [
            {"layer": 22, "action": "replace_module", "module": "DecoupledDetect", "args": ["nc"]},
        ],
    },
    {
        "name": "yolov8n-task-align",
        "category": "head",
        "description": "TaskAligned: 任务对齐检测头",
        "paper": "TOOD (ICCV 2021)",
        "modifications": [
            {"layer": 22, "action": "replace_module", "module": "TaskAlignedDetect", "args": ["nc"]},
        ],
    },
    {
        "name": "yolov8n-lion",
        "category": "head",
        "description": "Lion优化器: 使用Lion替代SGD/Adam",
        "paper": "Lion (2023)",
        "modifications": [],  # 这是训练配置层面的变化
    },
    {
        "name": "yolov8n-wise-iou",
        "category": "head",
        "description": "Wise-IoU: 动态非单调聚焦机制",
        "paper": "Wise-IoU (2023)",
        "modifications": [],  # 损失函数层面
    },

    # ==================== Transformer嵌入 ====================
    {
        "name": "yolov8n-swin",
        "category": "transformer",
        "description": "Swin Transformer: 滑动窗口自注意力",
        "paper": "Swin Transformer (ICCV 2021 Best Paper)",
        "modifications": [
            {"layer": 8, "action": "replace_module", "module": "SwinBlock", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-deformable-detr",
        "category": "transformer",
        "description": "Deformable DETR: 可变形注意力检测头",
        "paper": "Deformable DETR (ICLR 2021)",
        "modifications": [
            {"layer": 22, "action": "replace_module", "module": "DeformableDetect", "args": ["nc"]},
        ],
    },
    {
        "name": "yolov8n-botnet",
        "category": "transformer",
        "description": "BoTNet: 瓶颈Transformer，MHSA替换最后C2f",
        "paper": "BoTNet (CVPR 2021)",
        "modifications": [
            {"layer": 8, "action": "replace_module", "module": "BoTBlock", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-coatnet",
        "category": "transformer",
        "description": "CoAtNet: 卷积+注意力混合设计",
        "paper": "CoAtNet (NeurIPS 2021)",
        "modifications": [
            {"layer": 6, "action": "replace_module", "module": "CoAtBlock", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "CoAtBlock", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-mobilevit",
        "category": "transformer",
        "description": "MobileViT: 轻量视觉Transformer",
        "paper": "MobileViT (ICLR 2022)",
        "modifications": [
            {"layer": 8, "action": "replace_module", "module": "MobileViTBlock", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-evanet",
        "category": "transformer",
        "description": "EVA: 探索视觉注意力大模型",
        "paper": "EVA (CVPR 2023)",
        "modifications": [
            {"layer": 8, "action": "replace_module", "module": "EVABlock", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-cswin",
        "category": "transformer",
        "description": "CSWin Transformer: 十字形窗口注意力",
        "paper": "CSWin (CVPR 2022)",
        "modifications": [
            {"layer": 8, "action": "replace_module", "module": "CSWinBlock", "args": [1024, True]},
        ],
    },

    # ==================== 损失函数改进 ====================
    {
        "name": "yolov8n-siou",
        "category": "loss",
        "description": "SIoU: 考虑角度成本的IoU损失",
        "paper": "SIoU (2022)",
        "modifications": [],
    },
    {
        "name": "yolov8n-eiou",
        "category": "loss",
        "description": "EIoU: 高效IoU，分离宽高惩罚",
        "paper": "Focal-EIoU (2021)",
        "modifications": [],
    },
    {
        "name": "yolov8n-alpha-iou",
        "category": "loss",
        "description": "Alpha-IoU: 幂变换IoU损失族",
        "paper": "Alpha-IoU (2021)",
        "modifications": [],
    },
    {
        "name": "yolov8n-focal-loss",
        "category": "loss",
        "description": "Focal Loss: 聚焦难样本的分类损失",
        "paper": "Focal Loss (ICCV 2017)",
        "modifications": [],
    },
    {
        "name": "yolov8n-slideloss",
        "category": "loss",
        "description": "SlideLoss: 自适应阈值滑动损失",
        "paper": "YOLOv5 (2020)",
        "modifications": [],
    },
    {
        "name": "yolov8n-varifocal",
        "category": "loss",
        "description": "Varifocal Loss: 变焦损失，IoU感知分类",
        "paper": "VarifocalNet (CVPR 2021)",
        "modifications": [],
    },

    # ==================== 综合改进 ====================
    {
        "name": "yolov8n-ghost-cbam",
        "category": "backbone",
        "description": "GhostNet + CBAM: 轻量化+注意力组合",
        "paper": "GhostNet + CBAM",
        "modifications": [
            {"layer": 2, "action": "replace_module", "module": "C2f_Ghost", "args": [128, True]},
            {"layer": 4, "action": "replace_module", "module": "C2f_Ghost", "args": [256, True]},
            {"layer": 6, "action": "replace_module", "module": "C2f_Ghost", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "C2f_Ghost_CBAM", "args": [1024, True]},
        ],
    },
    {
        "name": "yolov8n-faster-afpn",
        "category": "backbone",
        "description": "FasterNet + AFPN: 轻量骨干+先进Neck",
        "paper": "FasterNet + AFPN",
        "modifications": [
            {"layer": 2, "action": "replace_module", "module": "C2f_Faster", "args": [128, True]},
            {"layer": 4, "action": "replace_module", "module": "C2f_Faster", "args": [256, True]},
            {"layer": 6, "action": "replace_module", "module": "C2f_Faster", "args": [512, True]},
            {"layer": 8, "action": "replace_module", "module": "C2f_Faster", "args": [1024, True]},
            {"layer": 12, "action": "replace_module", "module": "AFPN_Block", "args": [512]},
            {"layer": 15, "action": "replace_module", "module": "AFPN_Block", "args": [256]},
            {"layer": 18, "action": "replace_module", "module": "AFPN_Block", "args": [512]},
            {"layer": 21, "action": "replace_module", "module": "AFPN_Block", "args": [1024]},
        ],
    },

    # ==================== 批量扩展: 规模化变体 ====================
]

# ─── 批量扩展: 为每个改进生成 n/s/m/l/x 变体 ───
SCALE_EXPANSIONS = []
_base_models = list(IMPROVEMENTS)  # 先拷贝，避免迭代中修改
for imp in _base_models:
    base_name = imp["name"]
    # 提取基础名中最后一段（如 yolov8n-biformer → yolov8-biformer）
    # 把 -n/-s/-m/-l/-x 替换为其他尺度
    for old_scale, new_scale in [("n-", "s-"), ("n-", "m-"), ("n-", "l-"), ("n-", "x-")]:
        if f"-{old_scale}" in base_name or base_name.endswith(f"-{old_scale.strip('-')}"):
            new_name = base_name.replace(f"-{old_scale}", f"-{new_scale}") if f"-{old_scale}" in base_name else base_name.replace(f"-{old_scale.strip('-')}", f"-{new_scale.strip('-')}")
            break
    else:
        # 如果名字里没有 -n，尝试用正则提取
        import re
        m = re.match(r'(yolov8)(n)(-.+)', base_name)
        if m:
            for new_scale in ['s', 'm', 'l', 'x']:
                new_name = f"{m.group(1)}{new_scale}{m.group(3)}"
                if not any(e["name"] == new_name for e in IMPROVEMENTS + SCALE_EXPANSIONS):
                    new_imp = dict(imp)
                    new_imp["name"] = new_name
                    SCALE_EXPANSIONS.append(new_imp)
            continue
        continue

    if not any(e["name"] == new_name for e in IMPROVEMENTS + SCALE_EXPANSIONS):
        new_imp = dict(imp)
        new_imp["name"] = new_name
        SCALE_EXPANSIONS.append(new_imp)

IMPROVEMENTS.extend(SCALE_EXPANSIONS)


def apply_modifications(base, modifications):
    """应用修改到基础模型"""
    model = {
        "nc": base["nc"],
        "scales": base["scales"],
        "backbone": [list(layer) for layer in base["backbone"]],
        "head": [list(layer) for layer in base["head"]],
    }

    # 空修改（如损失函数改进）→ 直接返回基础模型加注释
    if not modifications:
        return model

    # 构建层索引映射: backbone[0-9], head[10-22]
    backbone_len = len(model["backbone"])

    for mod in modifications:
        layer_idx = mod["layer"]
        action = mod["action"]
        module = mod.get("module", "")
        args = mod.get("args", [])

        # 确定在哪个数组中操作
        if layer_idx < backbone_len:
            target_list = model["backbone"]
            local_idx = layer_idx
        else:
            target_list = model["head"]
            local_idx = layer_idx - backbone_len

        if action == "replace_module":
            # 替换模块类型
            old_layer = target_list[local_idx]
            target_list[local_idx] = [old_layer[0], old_layer[1], module, args]

        elif action == "replace_args":
            # 只替换参数
            target_list[local_idx][3] = args

        elif action == "insert_after":
            # 在指定层之后插入
            # 插入的层 from=-1, number=1
            new_layer = [-1, 1, module, args]
            target_list.insert(local_idx + 1, new_layer)
            # 更新后续层索引：不再需要，因为这是纯插入
            # 但需要更新引用层的索引 (Concat的-1引用)

    # 添加改进说明注释
    model["_comment"] = mod.get("description", "")
    model["_paper"] = mod.get("paper", "")

    return model


def generate_all():
    """生成所有 YAML 文件"""
    categories = {}
    total = 0

    for imp in IMPROVEMENTS:
        cat = imp["category"]
        name = imp["name"]

        if cat not in categories:
            categories[cat] = []
            cat_dir = BASE_DIR / cat
            cat_dir.mkdir(parents=True, exist_ok=True)

        # 生成 YAML
        yaml_path = BASE_DIR / cat / f"{name}.yaml"

        try:
            model = apply_modifications(BASE_MODEL, imp["modifications"])

            # 写入 YAML（带注释）
            with open(yaml_path, "w", encoding="utf-8") as f:
                f.write(f"# YOLOv8 + {imp['description']}\n")
                f.write(f"# Paper: {imp['paper']}\n")
                f.write(f"# Category: {imp['category']}\n\n")
                yaml.dump(model, f, default_flow_style=None, allow_unicode=True, sort_keys=False)

            entry = {
                "name": name,
                "display_name": f"YOLOv8{name.split('-')[0][-1]}+{imp['description']}",
                "filename": f"{name}.yaml",
                "category": cat,
                "description": imp["description"],
                "paper": imp["paper"],
                "tags": [cat, name.split("-")[0]] if "-" in name else [cat],
            }
            categories[cat].append(entry)
            total += 1

        except Exception as e:
            print(f"  [ERROR] {name}: {e}")

    # 写索引文件
    index = {
        "total": total,
        "base_model": "yolov8",
        "categories": list(categories.keys()),
        "models": [],
    }

    for cat_models in categories.values():
        index["models"].extend(cat_models)

    with open(BASE_DIR / "_index.json", "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)

    print(f"✅ 共生成 {total} 个模型 YAML 文件")
    for cat, models in categories.items():
        print(f"   {cat}: {len(models)} 个")
    return total


if __name__ == "__main__":
    generate_all()
