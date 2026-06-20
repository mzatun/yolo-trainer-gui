# YOLO 可视化训练工具 — 软件开发方案

> **基于微信公众号"目标检测数据集合"推文的功能分析与完整复现方案**
>
> 推文链接：https://mp.weixin.qq.com/s/rLCtB7h9gwSWD60kiDZYAg
>
> 方案编制日期：2026-06-05 | 版本：V1.1

---

## 目录

1. [产品概述](#1-产品概述)
2. [需求分析](#2-需求分析)
3. [系统架构设计](#3-系统架构设计)
4. [模块详细设计](#4-模块详细设计)
   - 4.0 [环境检查模块（EnvironmentManager）](#40-环境检查模块environmentmanager) ⭐ 新增
   - 4.1 [模型管理模块](#41-模型管理模块modelmanager)
   - 4.2 [训练管理模块](#42-训练管理模块trainmanager)
   - 4.3 [统计分析模块](#43-统计分析模块statsmanager)
   - 4.4 [模型工具箱模块](#44-模型工具箱模块toolboxmanager)
   - 4.5 [Grad-CAM 热力图引擎](#45-grad-cam-热力图引擎)
   - 4.6 [YAML 解析与校验](#46-yaml-解析与校验)
   - 4.7 [环境参数推荐引擎](#47-环境参数推荐引擎) ⭐ 新增
5. [技术选型](#5-技术选型)
6. [数据库设计](#6-数据库设计)
7. [接口设计](#7-接口设计)
8. [UI/UX 设计](#8-uiux-设计)
9. [开发计划与里程碑](#9-开发计划与里程碑)
10. [测试策略](#10-测试策略)
11. [部署与运维](#11-部署与运维)
12. [风险与应对](#12-风险与应对)
13. [复现路线图](#13-复现路线图)

---

## 1. 产品概述

### 1.1 产品定义

**YOLO 可视化训练工具**是一套基于 ultralytics 框架的零代码、全图形化 YOLO 模型训练与评估平台。面向目标检测领域的毕设学生、科研人员、算法工程师和 AI 教育场景，将 YOLO 模型训练从"命令行+代码修改"降维为"点点鼠标即可完成"。**独创环境检查前置模块**，自动检测本机 GPU/CPU/内存并生成适配当前硬件的训练参数推荐，从根源上解决新手 OOM 难题。

### 1.2 目标用户

| 用户角色 | 核心诉求 | 典型场景 |
|---------|---------|---------|
| 计算机毕设学生 | 快速搭模型、出图表、写论文 | 安全帽/火灾/手语/船只等通用数据集 |
| 科研研究生 | 批量消融实验、SOTA 对比、论文配图 | YOLO 改进结构对比、损失曲线导出 |
| 算法工程师 | 快速原型验证、性能评估、模型部署 | 企业数据集验证 + ONNX/TensorRT 导出 |
| AI 培训机构/教师 | 零门槛教学、可视化演示 | 课堂实训，学生无代码完成训练 |

### 1.3 核心价值主张

> "让 YOLO 模型训练像使用 APP 一样简单"

- **智能环境适配**：自动检测本机 GPU/CPU/内存，一键生成最优训练参数，新手不再被 OOM 卡死
- **零代码**：完全 GUI 操作，无需手写 `yaml` / `py` / 命令行
- **内置 157 种改进结构**：覆盖 Biformer、AFPN、ASFF、C2f 轻量化、注意力模块等主流改进
- **批量训练**：一次勾选多种模型，自动轮番训练，消融实验效率提升 10 倍
- **全链路工具集**：从训练 → 评估 → 对比 → 热力图 → 部署导出，一站式完成

---

## 2. 需求分析

### 2.1 功能性需求

#### F0 — 环境检查模块 ⭐（训练前置入口）

> **设计意图**：这是整个工具的"第一步"。无论新手还是老手，在配置训练参数之前，都必须先明确运行环境的能力边界。本模块自动检测硬件/软件环境，并据此生成**适配当前机器的训练参数推荐方案**，从根源上避免 OOM（显存溢出）、参数不合理等常见问题。

| 编号 | 需求 | 优先级 |
|------|------|--------|
| F0.1 | **自动检测硬件**：GPU 型号/数量/显存、CPU 型号/核心数、系统内存、磁盘可用空间 | P0 |
| F0.2 | **自动检测软件**：Python 版本、PyTorch 版本、CUDA 版本/cuDNN 版本、ultralytics 版本 | P0 |
| F0.3 | **生成环境摘要报告**：以可视化卡片展示检测结果，标注各项"是否满足训练最低要求" | P0 |
| F0.4 | **手动环境参数填写**：提供环境参数模板界面，用户可手动输入/修改任意硬件参数（适配远程服务器、云端 GPU 等无法直接检测的场景） | P0 |
| F0.5 | **智能训练参数推荐**：根据 GPU 显存/CPU 核心数，自动计算推荐的 Batch Size、Image Size、Workers、是否启用混合精度（AMP） | P0 |
| F0.6 | **模型规模适配建议**：根据显存大小推荐可用的模型尺度（n/s/m/l/x），并标注哪些模型可能 OOM | P0 |
| F0.7 | **环境配置保存/加载**：检测结果和手动填写的环境参数可保存为"环境方案"，后续训练时一键加载 | P1 |
| F0.8 | **不满足条件的警告**：当显存 < 2GB、磁盘 < 10GB、PyTorch 无 CUDA 时，给出明确警告和替代建议（如使用 CPU 模式、减小模型） | P0 |

#### F1 — 模型管理模块

| 编号 | 需求 | 优先级 |
|------|------|--------|
| F1.1 | 展示内置的 157 种改进模型 YAML 配置文件列表，支持分类筛选 | P0 |
| F1.2 | 选中模型时，右侧实时预览该模型的 YAML 源码 | P0 |
| F1.3 | 支持用户导入自定义 YAML 配置文件 | P1 |
| F1.4 | 支持对 YAML 进行语法校验和结构可视化 | P2 |
| F1.5 | 模型按改进类型分类：注意力机制、轻量化 Backbone、检测头优化、多尺度融合、Transformer 嵌入等 | P0 |

#### F2 — 训练配置模块

| 编号 | 需求 | 优先级 |
|------|------|--------|
| F2.1 | 可视化配置数据集路径（data.yaml 选择或字段填写） | P0 |
| F2.2 | 可视化配置 Batch Size、Learning Rate、Epochs、Image Size | P0 |
| F2.3 | GPU/CPU 设备选择（自动检测可用 GPU） | P0 |
| F2.4 | 高级超参数配置（优化器、权重衰减、warmup、数据增强参数） | P1 |
| F2.5 | 配置保存/加载（预设方案一键复用） | P1 |
| F2.6 | 多模型批量训练勾选与队列管理 | P0 |

#### F3 — 训练执行模块

| 编号 | 需求 | 优先级 |
|------|------|--------|
| F3.1 | 单模型训练启动、暂停、停止控制 | P0 |
| F3.2 | 实时训练日志输出（终端风格） | P0 |
| F3.3 | 实时损失曲线（loss/mAP 动态更新） | P0 |
| F3.4 | 批量训练队列 — 按勾选顺序自动依次执行 | P0 |
| F3.5 | 训练进度条 + 预估剩余时间 | P1 |
| F3.6 | GPU 显存/利用率实时监控 | P2 |

#### F4 — 统计分析模块

| 编号 | 需求 | 优先级 |
|------|------|--------|
| F4.1 | 自动记录每次训练的超参数、模型名、起止时间、最终指标 | P0 |
| F4.2 | 多模型指标对比表格（mAP@50、mAP@50-95、Precision、Recall） | P0 |
| F4.3 | 训练成功率统计汇总 | P1 |
| F4.4 | 导出 CSV 报表 | P1 |
| F4.5 | 训练记录搜索/筛选/排序 | P1 |

#### F5 — 模型工具箱模块

| 编号 | 需求 | 优先级 |
|------|------|--------|
| F5.1 | 图片推理检测：上传图片 → 可视化框选结果 | P0 |
| F5.2 | 视频推理检测：上传视频 → 可视化检测结果 | P0 |
| F5.3 | 摄像头实时推理检测 | P1 |
| F5.4 | Grad-CAM 注意力热力图生成 | P0 |
| F5.5 | 多模型损失/精度曲线对比绘图（可导出高清图） | P0 |
| F5.6 | FPS 测速（CPU/GPU 推理性能测试） | P1 |
| F5.7 | pt 模型导出为 ONNX / TensorRT / OpenVINO / RKNN | P0 |

### 2.2 非功能性需求

| 编号 | 需求 | 描述 |
|------|------|------|
| NF1 | 易用性 | 新手 30 分钟内可独立完成一次训练 |
| NF2 | 性能 | 训练过程不增加超过 5% 的额外开销 |
| NF3 | 稳定性 | 批量训练中单个模型失败不影响后续任务 |
| NF4 | 兼容性 | 支持 Windows 10/11，Linux (Ubuntu 20.04+) |
| NF5 | 可扩展性 | 新增改进结构只需添加 YAML 文件，无需修改代码 |
| NF6 | 数据持久化 | 训练记录使用 SQLite 本地存储，支持导出 |

### 2.3 用例图

```
┌──────────────────────────────────────────────────┐
│               YOLO 可视化训练工具                    │
│                                                    │
│  ┌─────────┐    ⓪ 检测/填写运行环境（前置入口）       │
│  │         │─────────────────────────────────────│
│  │  用户   │    ① 选择/预览模型 YAML               │
│  │ (学生/  │─────────────────────────────────────│
│  │  科研/  │    ② 接收智能参数推荐 → 配置训练参数    │
│  │  工程)  │─────────────────────────────────────│
│  │         │    ③ 启动单次/批量训练                  │
│  │         │─────────────────────────────────────│
│  │         │    ④ 查看/对比训练结果                  │
│  │         │─────────────────────────────────────│
│  │         │    ⑤ 推理检测/热力图/导出模型           │
│  └─────────┘                                     │
│                                                    │
│  ┌─────────┐    管理内置模型库                      │
│  │  管理员  │─────────────────────────────────────│
│  └─────────┘                                     │
└──────────────────────────────────────────────────┘
```

---

## 3. 系统架构设计

### 3.1 整体架构

采用**桌面应用架构**（非 Web），分为四层：

```
┌─────────────────────────────────────────────────────────────────┐
│                    表示层 (Presentation)                          │
│  ┌────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐│
│  │ ⭐环境  │ │ 模型选择  │ │ 训练配置  │ │ 统计分析  │ │ 工具箱页  ││
│  │  检查   │ │   Tab    │ │   Tab    │ │   Tab    │ │   Tab    ││
│  │  Tab    │ └──────────┘ └──────────┘ └──────────┘ └──────────┘│
│  └────────┘                                                      │
│        PySide6 / PyQt6 + Matplotlib + QtCharts                    │
├─────────────────────────────────────────────────────────────────┤
│                    业务逻辑层 (Business)                           │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐│
│  │⭐EnvMgr  │ │ ModelMgr │ │ TrainMgr │ │ StatsMgr │ │ToolboxMgr││
│  │ 环境管理  │ │ 模型管理  │ │ 训练管理  │ │ 统计管理  │ │ 工具箱管理 ││
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘ └──────────┘│
│             ┌──────────┐ ┌───────────┐ ┌──────────────┐          │
│             │YAML Parser│ │ DB Service │ │⭐ParamRecommender│      │
│             └──────────┘ └───────────┘ └──────────────┘          │
├─────────────────────────────────────────────────────────────────┤
│                    核心引擎层 (Engine)                             │
│  ┌──────────────┐ ┌──────────────────────────────────────────┐  │
│  │⭐EnvDetector  │ │        ultralytics YOLO Engine           │  │
│  │ 硬件扫描引擎   │ │   train() / val() / predict() / export() │  │
│  └──────────────┘ └──────────────────────────────────────────┘  │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────────┐           │
│  │  ONNX    │ │TensorRT  │ │  RKNN / OpenVINO     │           │
│  │  Export  │ │ Export   │ │  Export              │           │
│  └──────────┘ └──────────┘ └──────────────────────┘           │
│  ┌──────────────────────────────────────────────────┐         │
│  │  Grad-CAM / 热力图引擎 (pytorch-grad-cam)          │         │
│  └──────────────────────────────────────────────────┘         │
├─────────────────────────────────────────────────────────────────┤
│                    数据持久层 (Data)                              │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────────┐           │
│  │  SQLite  │ │  FileSys │ │  ~/.yolo_trainer/    │           │
│  │ (训练记录+│ │ (YAML库) │ │  (用户数据目录)       │           │
│  │  环境方案)│ └──────────┘ └──────────────────────┘           │
│  └──────────┘                                                   │
└─────────────────────────────────────────────────────────────────┘
```

### 3.2 设计模式

| 模式 | 应用场景 |
|------|---------|
| **MVC** | 整体架构：Model（数据层）、View（Qt界面）、Controller（业务逻辑） |
| **Observer** | 训练状态变化 → 自动更新 UI（进度条、损失曲线） |
| **Strategy** | 不同模型导出策略（ONNX / TensorRT / RKNN） |
| **Command** | 训练任务的启动/暂停/停止操作 |
| **Singleton** | 训练管理器、数据库连接 |
| **Factory** | 模型加载工厂（根据 yaml 创建对应的 YOLO 模型） |

### 3.3 项目目录结构

```
yolo_trainer_gui/
├── main.py                      # 应用入口
├── start.py                     # 一键启动脚本
├── requirements.txt             # 依赖清单
├── setup.py                     # 打包配置
├── README.md                    # 使用说明
│
├── config/
│   ├── settings.py              # 全局配置（路径、默认参数）
│   └── constants.py             # 常量定义
│
├── models_yaml/                  # 内置 157 种改进模型 YAML 库
│   ├── yolov8n.yaml             # 基础模型模板
│   ├── attention/               # 注意力改进类
│   │   ├── yolov8n-biformer.yaml
│   │   ├── yolov8n-cbam.yaml
│   │   ├── yolov8n-se.yaml
│   │   └── ...
│   ├── neck/                    # Neck 改进类
│   │   ├── yolov8n-afpn.yaml
│   │   ├── yolov8n-asff.yaml
│   │   └── ...
│   ├── backbone/                # Backbone 轻量化类
│   │   ├── yolov8n-c2f-faster.yaml
│   │   ├── yolov8n-ghost.yaml
│   │   └── ...
│   ├── head/                    # 检测头优化类
│   │   ├── yolov8n-dyhead.yaml
│   │   └── ...
│   └── transformer/             # Transformer 嵌入类
│       ├── yolov8n-goldyolo.yaml
│       └── ...
│
├── core/                         # 核心引擎层
│   ├── __init__.py
│   ├── env_detector.py           # ⭐ 环境检测引擎（GPU/CPU/RAM/磁盘/CUDA）
│   ├── trainer.py               # 训练执行器（封装 ultralytics）
│   ├── predictor.py             # 推理执行器
│   ├── exporter.py              # 模型导出器
│   ├── grad_cam.py              # Grad-CAM 热力图引擎
│   └── fps_benchmark.py         # FPS 性能测试
│
├── services/                     # 业务逻辑层
│   ├── __init__.py
│   ├── environment_manager.py    # ⭐ 环境管理服务（检测→报告→推荐）
│   ├── param_recommender.py      # ⭐ 训练参数智能推荐引擎
│   ├── model_manager.py         # 模型 YAML 管理服务
│   ├── train_manager.py         # 训练流程管理服务
│   ├── stats_manager.py         # 统计分析服务
│   ├── toolbox_manager.py       # 工具箱功能服务
│   └── database.py              # SQLite 数据库服务
│
├── models/                       # 数据模型
│   ├── __init__.py
│   ├── environment_profile.py   # ⭐ 环境配置档案数据类
│   ├── train_record.py          # 训练记录数据类
│   ├── model_entry.py           # 模型条目数据类
│   └── train_config.py          # 训练配置数据类
│
├── ui/                           # 表示层 (View)
│   ├── __init__.py
│   ├── main_window.py           # 主窗口框架
│   ├── styles.py                # 全局样式表 (QSS)
│   ├── widgets/
│   │   ├── __init__.py
│   │   ├── model_selector.py    # 模型选择面板
│   │   ├── yaml_preview.py      # YAML 预览组件
│   │   ├── train_config_panel.py # 训练配置面板
│   │   ├── train_progress.py    # 训练进度组件
│   │   ├── loss_chart.py        # 实时损失曲线
│   │   ├── stats_table.py       # 统计表格组件
│   │   └── log_console.py       # 日志终端组件
│   ├── tabs/
│   │   ├── __init__.py
│   │   ├── env_check_tab.py      # ⭐【环境检查】标签页（前置入口）
│   │   ├── model_tab.py         # 【模型选择】标签页
│   │   ├── train_tab.py         # 【训练配置】标签页
│   │   ├── stats_tab.py         # 【统计分析】标签页
│   │   └── toolbox_tab.py       # 【模型工具箱】标签页
│   └── dialogs/
│       ├── __init__.py
│       ├── manual_env_dialog.py  # ⭐ 手动环境参数填写对话框
│       ├── batch_train_dialog.py # 批量训练对话框
│       ├── export_dialog.py      # 模型导出对话框
│       └── about_dialog.py       # 关于对话框
│
├── utils/                        # 工具函数
│   ├── __init__.py
│   ├── yaml_helper.py           # YAML 解析/校验/修改
│   ├── gpu_detector.py          # GPU 检测工具（被 env_detector 调用）
│   ├── sys_info.py              # ⭐ 系统信息采集工具（CPU/RAM/磁盘）
│   ├── file_utils.py            # 文件路径工具
│   └── logger.py                # 日志工具
│
├── resources/                    # 静态资源
│   ├── icons/                   # 图标文件
│   ├── images/                  # 图片资源
│   └── qss/                     # QSS 样式文件
│
├── tests/                        # 测试用例
│   ├── __init__.py
│   ├── test_env_detector.py       # ⭐ 环境检测测试
│   ├── test_param_recommender.py  # ⭐ 参数推荐测试
│   ├── test_trainer.py
│   ├── test_model_manager.py
│   ├── test_exporter.py
│   └── test_database.py
│
└── docs/                         # 文档
    ├── user_guide.md            # 用户手册
    ├── dev_guide.md             # 开发指南
    └── changelog.md             # 更新日志
```

---

## 4. 模块详细设计

### 4.0 环境检查模块（EnvironmentManager）⭐ 训练前置入口

**定位**：整个工具链的**第一步**。在用户选模型、配参数之前，先回答一个关键问题——**"这台机器能跑什么样的训练？"**

**核心价值**：
- 消除"配置了半天参数，一跑就 OOM"的挫败感
- 让新手不需要查 GPU 天梯图就知道该设多大 batch size
- 支持远程/云端环境的参数模板填写，不依赖物理检测

#### 4.0.1 核心类设计

```python
# models/environment_profile.py

from dataclasses import dataclass, field
from typing import List, Optional, Dict
from enum import Enum

class EnvSource(Enum):
    """环境信息来源"""
    AUTO_DETECT = "auto"      # 本机自动检测
    MANUAL_INPUT = "manual"   # 用户手动填写
    REMOTE_TEMPLATE = "remote"# 远程环境模板

class EnvGrade(Enum):
    """环境等级评估"""
    EXCELLENT = "优秀"       # 显存 ≥ 24GB，适合大模型大规模训练
    GOOD = "良好"           # 显存 8-16GB，适合常规训练
    ADEQUATE = "可用"       # 显存 4-8GB，需适当调小参数
    MINIMAL = "勉强"        # 显存 2-4GB，仅推荐 nano 模型 + 小 batch
    INSUFFICIENT = "不足"   # 显存 < 2GB 或 CPU only，训练将非常缓慢

@dataclass
class GPUInfo:
    """单张 GPU 信息"""
    index: int               # GPU 编号
    name: str                # 如 "NVIDIA GeForce RTX 4060"
    vram_total_mb: int       # 总显存 (MB)
    vram_free_mb: int        # 当前空闲显存 (MB)
    compute_capability: str  # 如 "8.9"
    cuda_version: str        # 如 "12.4"
    driver_version: str      # 如 "551.86"

@dataclass
class CPUInfo:
    """CPU 信息"""
    model: str               # 如 "Intel Core i7-13700K"
    physical_cores: int      # 物理核心数
    logical_cores: int       # 逻辑核心数
    ram_total_gb: float      # 系统总内存 (GB)
    ram_free_gb: float       # 当前空闲内存 (GB)

@dataclass
class SoftwareEnv:
    """软件环境信息"""
    python_version: str      # 如 "3.10.11"
    pytorch_version: str     # 如 "2.2.1+cu121"
    cuda_available: bool     # PyTorch 是否检测到 CUDA
    cuda_version: str        # CUDA 工具包版本
    cudnn_version: str       # cuDNN 版本
    ultralytics_version: str # ultralytics 版本
    opencv_version: str      # OpenCV 版本

@dataclass
class DiskInfo:
    """磁盘信息"""
    workspace_path: str      # 工作空间路径
    total_gb: float          # 磁盘总容量 (GB)
    free_gb: float           # 可用空间 (GB)
    is_ssd: bool             # 是否 SSD

@dataclass
class EnvironmentProfile:
    """完整环境档案"""
    id: Optional[int] = None
    name: str = "默认环境"    # 方案名称
    source: EnvSource = EnvSource.AUTO_DETECT
    created_at: str = ""
    updated_at: str = ""
    
    # 硬件信息
    gpus: List[GPUInfo] = field(default_factory=list)
    cpu: Optional[CPUInfo] = None
    disks: List[DiskInfo] = field(default_factory=list)
    software: Optional[SoftwareEnv] = None
    
    # 评估结果
    env_grade: EnvGrade = EnvGrade.ADEQUATE
    total_vram_mb: int = 0
    can_train: bool = True
    warnings: List[str] = field(default_factory=list)
    
    # 推荐的训练参数
    recommended_batch_size: int = 16
    recommended_img_size: int = 640
    recommended_workers: int = 8
    recommended_device: str = "0"
    use_amp: bool = True              # 混合精度训练
    recommended_model_scales: List[str] = field(default_factory=list)  # ["n", "s", "m"]
    
    def get_summary(self) -> str:
        """生成环境摘要文本"""
        ...
```

```python
# core/env_detector.py

class EnvironmentDetector:
    """硬件/软件环境检测引擎
    
    支持两种模式：
    1. 本机自动检测 —— 调用 torch.cuda / psutil / nvidia-smi / subprocess
    2. 手动参数校验 —— 用户填入数值后做合理性校验
    """
    
    def detect_all(self) -> EnvironmentProfile:
        """一键全量检测：GPU → CPU → RAM → 磁盘 → 软件 → 评估"""
        profile = EnvironmentProfile(source=EnvSource.AUTO_DETECT)
        profile.gpus = self._detect_gpus()
        profile.cpu = self._detect_cpu()
        profile.disks = self._detect_disks()
        profile.software = self._detect_software()
        profile = self._evaluate_profile(profile)
        return profile
    
    def _detect_gpus(self) -> List[GPUInfo]:
        """
        GPU 检测策略（优先级递减）：
        1. torch.cuda (PyTorch 视角) — 最可靠
        2. nvidia-smi (系统视角) — 补充驱动/显存信息
        3. GPUtil / pynvml — 备选方案
        """
        gpus = []
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                gpus.append(GPUInfo(
                    index=i,
                    name=props.name,
                    vram_total_mb=props.total_memory // (1024 * 1024),
                    vram_free_mb=self._get_free_vram(i),
                    compute_capability=f"{props.major}.{props.minor}",
                    cuda_version=torch.version.cuda or "N/A",
                    driver_version=self._get_nvidia_driver_version(),
                ))
        return gpus
    
    def _detect_cpu(self) -> CPUInfo:
        """检测 CPU 和内存信息 (psutil)"""
        import psutil
        return CPUInfo(
            model=self._get_cpu_model(),
            physical_cores=psutil.cpu_count(logical=False),
            logical_cores=psutil.cpu_count(logical=True),
            ram_total_gb=psutil.virtual_memory().total / (1024**3),
            ram_free_gb=psutil.virtual_memory().available / (1024**3),
        )
    
    def _detect_software(self) -> SoftwareEnv:
        """检测 Python / PyTorch / CUDA / ultralytics 版本"""
        ...
    
    def _detect_disks(self) -> List[DiskInfo]:
        """检测工作目录所在磁盘空间"""
        ...
    
    def evaluate_profile(self, profile: EnvironmentProfile) -> EnvironmentProfile:
        """根据硬件参数评估环境等级 + 生成警告
        
        评估规则：
        ┌─────────────────┬──────────┬──────────────────────┐
        │ 条件             │ 等级     │ 含义                  │
        ├─────────────────┼──────────┼──────────────────────┤
        │ VRAM ≥ 24GB     │ 优秀     │ 大模型、大batch无压力  │
        │ VRAM 12-24GB    │ 良好     │ 常规训练舒适区         │
        │ VRAM 6-12GB     │ 可用     │ 需适当调参             │
        │ VRAM 2-6GB      │ 勉强     │ 仅推荐nano模型         │
        │ VRAM < 2GB/CPU  │ 不足     │ 训练困难，建议升级     │
        └─────────────────┴──────────┴──────────────────────┘
        """
        ...
```

```python
# services/environment_manager.py

class EnvironmentManager:
    """环境管理服务（业务逻辑层）
    
    协调 EnvDetector（检测）和 ParamRecommender（推荐），
    为 UI 层提供统一的环境管理接口。
    """
    
    def __init__(self):
        self.detector = EnvironmentDetector()
        self.recommender = ParamRecommender()
        self.db = DatabaseService()
    
    def auto_detect(self) -> EnvironmentProfile:
        """一键自动检测 → 评估 → 推荐参数"""
        profile = self.detector.detect_all()
        profile = self.detector.evaluate_profile(profile)
        profile = self.recommender.recommend(profile)
        return profile
    
    def manual_create(self, params: dict) -> EnvironmentProfile:
        """
        用户手动填写环境参数 → 构建档案 → 评估 → 推荐
        
        params 格式：
        {
            "gpu_name": "NVIDIA RTX 4090",
            "vram_mb": 24576,
            "cpu_cores": 16,
            "ram_gb": 64,
            "disk_free_gb": 500,
            "cuda_version": "12.4",
            ...
        }
        """
        profile = self._build_from_template(params)
        profile.source = EnvSource.MANUAL_INPUT
        profile = self.detector.evaluate_profile(profile)
        profile = self.recommender.recommend(profile)
        return profile
    
    def save_profile(self, profile: EnvironmentProfile) -> int:
        """保存环境方案到数据库"""
        ...
    
    def load_profile(self, profile_id: int) -> EnvironmentProfile:
        """从数据库加载已保存的环境方案"""
        ...
    
    def list_profiles(self) -> List[EnvironmentProfile]:
        """列出所有已保存的环境方案"""
        ...
    
    def delete_profile(self, profile_id: int):
        """删除环境方案"""
        ...
    
    def apply_to_train_config(self, profile: EnvironmentProfile) -> dict:
        """将环境推荐参数自动填充到训练配置字典
        
        Returns:
            {
                "batch_size": 16,
                "img_size": 640,
                "workers": 8,
                "device": "0",
                "amp": True,
                "recommended_scales": ["n", "s", "m"],
            }
        """
        ...
```

#### 4.0.2 关键业务流程

**流程 A：本机自动检测 → 获得推荐参数**

```
用户点击 [🔍 一键检测环境]
    │
    ├── 1. EnvDetector.detect_all()
    │     ├── GPU: torch.cuda + nvidia-smi → GPUInfo[]
    │     ├── CPU: psutil → CPUInfo
    │     ├── RAM: psutil → CPUInfo.ram
    │     ├── Disk: shutil/psutil → DiskInfo
    │     └── Software: importlib → SoftwareEnv
    │
    ├── 2. EnvDetector.evaluate_profile()
    │     ├── 评级: 优秀 / 良好 / 可用 / 勉强 / 不足
    │     └── 警告: VRAM不足 / 磁盘不足 / 无CUDA
    │
    ├── 3. ParamRecommender.recommend()
    │     ├── batch_size: 根据 VRAM 计算
    │     ├── model_scales: 推荐可用模型规模
    │     ├── workers: 根据 CPU 核心数
    │     └── amp: VRAM ≥ 8GB 时建议开启
    │
    └── 4. UI 展示环境摘要卡片 + 推荐参数
          └── 用户确认 → 自动填充到训练配置
```

**流程 B：手动填写环境参数模板**

```
用户点击 [📝 手动填写环境参数]
    │
    ├── 弹出手动填写对话框 (manual_env_dialog.py)
    │   ├── GPU 型号 / 显存大小
    │   ├── CPU 核心数 / 内存大小
    │   ├── 磁盘可用空间
    │   ├── CUDA 版本 (可选)
    │   └── Python/PyTorch 版本 (可选)
    │
    ├── 用户填写 → 点击 [校验并生成推荐]
    │     └── 校验: 显存值范围 / CPU核心数 > 0 等基础校验
    │
    ├── 调用 EnvironmentManager.manual_create(params)
    │     ├── → Detector 构建 profile + 评估
    │     └── → Recommender 生成推荐参数
    │
    └── UI 展示环境摘要 + 推荐参数
```

---

### 4.7 环境参数推荐引擎 ⭐

```python
# services/param_recommender.py

class ParamRecommender:
    """根据环境 Profile 智能推荐训练参数
    
    推荐逻辑基于实际工程经验 + ultralytics 官方建议。
    核心原则：宁可保守推荐、不给激进参数导致 OOM。
    """
    
    # 显存 → 推荐 batch_size 映射表
    # 假设 img_size=640, model scale=n, 单张图片约占用 1.5-3GB
    VRAM_BATCH_MAP = [
        (24000, 64),   # ≥ 24GB → batch=64 (RTX 4090/A100)
        (16000, 32),   # ≥ 16GB → batch=32 (RTX 4080)
        (12000, 24),   # ≥ 12GB → batch=24 (RTX 4070/3080)
        (8000,  16),   # ≥ 8GB  → batch=16 (RTX 4060/3070)
        (6000,  8),    # ≥ 6GB  → batch=8  (RTX 3060/2060)
        (4000,  4),    # ≥ 4GB  → batch=4  (GTX 1650/1060)
        (2000,  2),    # ≥ 2GB  → batch=2
        (0,     1),    # CPU only → batch=1
    ]
    
    # 显存 → 推荐可用模型规模
    VRAM_SCALE_MAP = [
        (24000, ["n", "s", "m", "l", "x"]),
        (16000, ["n", "s", "m", "l"]),
        (12000, ["n", "s", "m", "l"]),
        (8000,  ["n", "s", "m"]),
        (6000,  ["n", "s"]),
        (4000,  ["n"]),
        (2000,  ["n"]),         # 仅 nano，且 batch=2
        (0,     ["n"]),         # CPU only
    ]
    
    def recommend(self, profile: EnvironmentProfile) -> EnvironmentProfile:
        """核心方法：基于环境 Profile 生成完整推荐"""
        vram = profile.total_vram_mb
        
        # 1. 推荐 batch_size
        profile.recommended_batch_size = self._recommend_batch(vram)
        
        # 2. 推荐 img_size（默认 640，大显存可推荐 1280）
        profile.recommended_img_size = 1280 if vram >= 16000 else 640
        
        # 3. 推荐 workers（CPU 逻辑核心 / 4，上限 16）
        if profile.cpu:
            profile.recommended_workers = min(profile.cpu.logical_cores // 4, 16)
        else:
            profile.recommended_workers = 4
        
        # 4. 推荐 device
        if profile.gpus:
            # 选空闲显存最大的 GPU
            best_gpu = max(profile.gpus, key=lambda g: g.vram_free_mb)
            profile.recommended_device = str(best_gpu.index)
        else:
            profile.recommended_device = "cpu"
        
        # 5. 推荐混合精度
        profile.use_amp = (vram >= 8000)
        
        # 6. 推荐模型规模
        profile.recommended_model_scales = self._recommend_scales(vram)
        
        # 7. 生成警告
        self._generate_warnings(profile)
        
        return profile
    
    def _recommend_batch(self, vram_mb: int) -> int:
        for threshold, batch in self.VRAM_BATCH_MAP:
            if vram_mb >= threshold:
                return batch
        return 1
    
    def _recommend_scales(self, vram_mb: int) -> List[str]:
        for threshold, scales in self.VRAM_SCALE_MAP:
            if vram_mb >= threshold:
                return scales
        return ["n"]
    
    def _generate_warnings(self, profile: EnvironmentProfile):
        if profile.total_vram_mb < 2000:
            profile.warnings.append(
                "⚠️ 显存严重不足 (< 2GB)，训练将非常缓慢且容易 OOM。"
                "建议：1) 使用云端 GPU；2) 仅使用 yolov8n；3) batch_size 设为 1"
            )
        if not profile.gpus and profile.cpu:
            profile.warnings.append(
                "⚠️ 未检测到 GPU，将使用 CPU 训练。"
                "CPU 训练速度约为 GPU 的 1/50-1/100，不建议训练超过 10 个 epoch。"
            )
        if profile.disks and profile.disks[0].free_gb < 10:
            profile.warnings.append(
                "⚠️ 磁盘可用空间不足 10GB，数据集 + 训练权重可能需要 20GB+"
            )
    
    def compare_profiles(self, profiles: List[EnvironmentProfile]) -> dict:
        """对比多个环境方案，生成迁移建议"""
        ...
```

---

### 4.1 模型管理模块（ModelManager）

**职责**：管理 157 种内置改进模型 YAML 的加载、分类、预览、导入。

**核心类设计**：

```python
# services/model_manager.py

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import List, Optional

class ImprovementType(Enum):
    """改进类型枚举"""
    ATTENTION = "注意力机制"      # Biformer, CBAM, SE, ECA, SimAM, GAM...
    BACKBONE = "轻量化Backbone"   # GhostNet, MobileNet, ShuffleNet, FasterNet...
    NECK = "多尺度融合Neck"       # AFPN, ASFF, BiFPN, Gold-YOLO...
    HEAD = "检测头优化"           # DyHead, DecoupledHead...
    TRANSFORMER = "Transformer嵌入"# Swin, Deformable DETR head...
    LOSS = "损失函数改进"         # WIoU, EIoU, SIoU...
    OTHER = "其他改进"

@dataclass
class ModelEntry:
    """模型条目"""
    id: str              # 唯一标识
    name: str            # 显示名称，如 "YOLOv8n + Biformer"
    filename: str        # YAML 文件名
    yaml_path: Path      # 完整路径
    category: ImprovementType
    description: str     # 简要说明
    paper_ref: str       # 参考论文
    tags: List[str]      # 标签

class ModelManager:
    """模型管理服务"""
    
    def scan_models(self) -> List[ModelEntry]:
        """扫描 models_yaml/ 目录，加载所有模型"""
        ...
    
    def get_by_category(self, category: ImprovementType) -> List[ModelEntry]:
        """按改进类型筛选"""
        ...
    
    def search(self, keyword: str) -> List[ModelEntry]:
        """按关键词搜索"""
        ...
    
    def load_yaml_content(self, entry: ModelEntry) -> str:
        """读取 YAML 文件内容，用于预览"""
        ...
    
    def validate_yaml(self, yaml_path: Path) -> Tuple[bool, str]:
        """验证 YAML 语法和结构合法性"""
        ...
    
    def import_custom_yaml(self, source_path: Path) -> ModelEntry:
        """导入用户自定义 YAML"""
        ...
    
    def get_default_model(self) -> ModelEntry:
        """获取 baseline 模型（yolov8n.pt）"""
        ...
```

**YAML 分类存储结构**：

```
models_yaml/
├── _index.json              # 模型索引文件（元数据）
├── attention/               # 40+ 种
│   ├── biformer.yaml
│   ├── cbam.yaml
│   ├── se.yaml
│   ├── eca.yaml
│   ├── simam.yaml
│   ├── gam.yaml
│   ├── ca.yaml             # Coordinate Attention
│   ├── sa.yaml             # Shuffle Attention
│   └── ...
├── backbone/                # 30+ 种
│   ├── c2f-faster.yaml
│   ├── c2f-ghost.yaml
│   ├── c2f-odconv.yaml
│   ├── c2f-dbb.yaml
│   └── ...
├── neck/                    # 30+ 种
│   ├── afpn.yaml
│   ├── asff.yaml
│   ├── bifpn.yaml
│   ├── goldyolo.yaml
│   └── ...
├── head/                    # 20+ 种
│   ├── dyhead.yaml
│   ├── decoupled.yaml
│   └── ...
├── transformer/             # 20+ 种
│   ├── swin-transformer.yaml
│   ├── deformable-detr.yaml
│   └── ...
└── loss/                    # 10+ 种
    ├── wiou.yaml
    ├── eiou.yaml
    └── ...
```

---

### 4.2 训练管理模块（TrainManager）

**职责**：封装 ultralytics 训练 API，管理训练生命周期，提供回调机制。

**核心类设计**：

```python
# services/train_manager.py

from enum import Enum
from dataclasses import dataclass, field
from typing import Callable, Optional, List
import threading

class TrainStatus(Enum):
    IDLE = "空闲"
    RUNNING = "训练中"
    PAUSED = "已暂停"
    COMPLETED = "已完成"
    FAILED = "失败"
    STOPPED = "已停止"

@dataclass
class TrainConfig:
    """训练配置"""
    model_yaml: str          # 模型 YAML 路径
    data_yaml: str           # 数据集 data.yaml 路径
    epochs: int = 100
    batch_size: int = 16
    img_size: int = 640
    learning_rate: float = 0.01
    optimizer: str = "SGD"
    weight_decay: float = 0.0005
    momentum: float = 0.937
    warmup_epochs: float = 3.0
    device: str = "0"        # GPU ID 或 "cpu"
    workers: int = 8
    pretrained: bool = True
    resume: bool = False
    augment: bool = True     # 数据增强
    patience: int = 50       # 早停 patience
    
@dataclass
class TrainProgress:
    """训练进度"""
    current_epoch: int = 0
    total_epochs: int = 100
    status: TrainStatus = TrainStatus.IDLE
    metrics: dict = field(default_factory=dict)  # 当前 epoch 指标
    elapsed_time: float = 0.0
    estimated_remaining: float = 0.0

class TrainManager:
    """训练流程管理服务（单例）"""
    
    def __init__(self):
        self.current_progress = TrainProgress()
        self._callbacks: List[Callable] = []
        self._stop_flag = threading.Event()
    
    def start_training(self, config: TrainConfig, 
                       on_epoch_end: Callable = None,
                       on_train_end: Callable = None):
        """启动单次训练"""
        ...
    
    def start_batch_training(self, configs: List[TrainConfig],
                             on_model_end: Callable = None,
                             on_batch_end: Callable = None):
        """启动批量训练（按顺序依次执行）"""
        ...
    
    def pause_training(self):
        """暂停训练（保存 checkpoint）"""
        ...
    
    def resume_training(self):
        """恢复训练"""
        ...
    
    def stop_training(self):
        """停止训练"""
        self._stop_flag.set()
    
    def get_progress(self) -> TrainProgress:
        """获取当前训练进度"""
        ...
    
    def _run_single_train(self, config: TrainConfig) -> dict:
        """执行单个模型训练的内部方法"""
        from ultralytics import YOLO
        
        model = YOLO(config.model_yaml)
        results = model.train(
            data=config.data_yaml,
            epochs=config.epochs,
            batch=config.batch_size,
            imgsz=config.img_size,
            lr0=config.learning_rate,
            optimizer=config.optimizer,
            device=config.device,
            workers=config.workers,
            pretrained=config.pretrained,
            resume=config.resume,
            augment=config.augment,
            patience=config.patience,
            verbose=True,
        )
        return results
```

**批量训练核心流程**：

```
start_batch_training(configs)
    │
    ├── for each config in configs:
    │     ├── 1. 更新 UI → "正在训练: {model_name} ({i}/{total})"
    │     ├── 2. 调用 _run_single_train(config)
    │     ├── 3. 训练成功 → 记录结果到数据库
    │     ├── 4. 训练失败 → 记录失败日志，继续下一个
    │     └── 5. 检查 _stop_flag → 中断批量训练
    │
    └── 所有模型完成 → 触发 on_batch_end 回调
```

---

### 4.3 统计分析模块（StatsManager）

**职责**：训练记录的持久化、查询、对比、导出。

**核心类设计**：

```python
# services/stats_manager.py

@dataclass
class TrainRecord:
    """训练记录"""
    id: int
    model_name: str
    yaml_path: str
    data_yaml: str
    epochs: int
    batch_size: int
    img_size: int
    lr: float
    device: str
    start_time: str
    end_time: str
    duration_seconds: float
    status: str                    # completed / failed / stopped
    best_epoch: int
    metrics: dict                  # {"mAP50": 0.85, "mAP50-95": 0.62, ...}
    best_pt_path: str              # best.pt 路径
    last_pt_path: str              # last.pt 路径
    csv_results_path: str          # results.csv 路径
    
class StatsManager:
    """统计分析服务"""
    
    def save_record(self, record: TrainRecord):
        """保存训练记录到 SQLite"""
        ...
    
    def get_records(self, filters: dict = None) -> List[TrainRecord]:
        """查询训练记录（支持筛选/排序/分页）"""
        ...
    
    def get_record_by_id(self, record_id: int) -> TrainRecord:
        """获取单条记录"""
        ...
    
    def compare_models(self, record_ids: List[int]) -> pd.DataFrame:
        """对比多个模型的指标"""
        ...
    
    def export_csv(self, records: List[TrainRecord], save_path: str):
        """导出 CSV 报表"""
        ...
    
    def get_success_rate(self, days: int = 30) -> float:
        """获取近 N 天训练成功率"""
        ...
    
    def delete_record(self, record_id: int):
        """删除训练记录"""
        ...
```

---

### 4.4 模型工具箱模块（ToolboxManager）

**职责**：集成推理检测、热力图、FPS 测试、模型导出等实用功能。

**核心类设计**：

```python
# services/toolbox_manager.py

class ToolboxManager:
    """工具箱功能服务"""
    
    # ─── 推理检测 ───
    def infer_image(self, model_path: str, image_path: str, 
                    conf: float = 0.25, iou: float = 0.45) -> np.ndarray:
        """图片推理，返回标注后的图像数组"""
        ...
    
    def infer_video(self, model_path: str, video_path: str,
                    output_path: str, conf: float = 0.25) -> str:
        """视频推理，输出带检测框的视频"""
        ...
    
    def infer_camera(self, model_path: str, camera_id: int = 0):
        """实时摄像头推理（需要独立线程）"""
        ...
    
    # ─── Grad-CAM 热力图 ───
    def generate_heatmap(self, model_path: str, image_path: str,
                         target_layer: str = None) -> np.ndarray:
        """生成 Grad-CAM 注意力热力图"""
        ...
    
    def batch_heatmaps(self, model_paths: List[str], image_path: str) -> Dict:
        """批量热力图对比（多模型同图）"""
        ...
    
    # ─── 损失/精度曲线对比 ───
    def plot_loss_curves(self, record_ids: List[int], 
                         metric: str = "loss") -> plt.Figure:
        """绘制多模型损失/精度曲线对比图"""
        ...
    
    def plot_multi_metric_comparison(self, record_ids: List[int]) -> plt.Figure:
        """多指标雷达图/柱状图对比"""
        ...
    
    # ─── FPS 测速 ───
    def benchmark_fps(self, model_path: str, 
                      device: str = "0",
                      img_size: int = 640,
                      iterations: int = 100) -> dict:
        """FPS 性能测试，返回 {avg_fps, min_fps, max_fps, latency_ms}"""
        ...
    
    # ─── 模型导出 ───
    def export_model(self, model_path: str, 
                     format: str = "onnx",  # onnx | tensorrt | openvino | rknn
                     **kwargs) -> str:
        """模型导出，返回导出文件路径"""
        ...
```

---

### 4.5 Grad-CAM 热力图引擎

**核心实现方案**（基于 `pytorch-grad-cam`）：

```python
# core/grad_cam.py

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import cv2
import numpy as np

class YOLOGradCAM:
    """YOLO 模型的 Grad-CAM 热力图生成器"""
    
    def __init__(self, model_path: str, device: str = "cuda"):
        self.model = YOLO(model_path)
        self.device = device
        # 选取 YOLOv8 最后一层卷积作为目标层
        self.target_layers = [self.model.model.model[-2]]
    
    def generate(self, image_path: str, 
                 class_idx: int = None,
                 alpha: float = 0.4) -> np.ndarray:
        """
        生成 Grad-CAM 热力图
        Args:
            image_path: 输入图像路径
            class_idx: 目标类别索引（None 则取置信度最高）
            alpha: 热力图叠加透明度
        Returns:
            叠加了热力图的 RGB 图像数组
        """
        ...
    
    def batch_generate(self, image_path: str,
                       model_paths: List[str]) -> Dict[str, np.ndarray]:
        """多模型同图热力图对比"""
        ...
```

---

### 4.6 YAML 解析与校验

```python
# utils/yaml_helper.py

class YAMLHelper:
    """YAML 配置文件的解析、校验、合成工具"""
    
    @staticmethod
    def parse(yaml_path: str) -> dict:
        """解析 YAML 为字典"""
        ...
    
    @staticmethod
    def validate(yaml_path: str) -> Tuple[bool, str, Optional[dict]]:
        """
        验证 YAML 结构合法性
        检查项：
        - 必须有 nc（类别数）
        - 必须有 scales 或定义模型结构
        - Backbone/Head/Neck 结构完整性
        """
        ...
    
    @staticmethod
    def merge_configs(base_yaml: str, modules_yaml: str) -> str:
        """合并基础模型和改造模块的 YAML，生成新的配置"""
        ...
    
    @staticmethod 
    def extract_structure(yaml_path: str) -> dict:
        """提取模型结构摘要信息（层数、参数量等）"""
        ...
```

---

## 5. 技术选型

### 5.1 技术栈总览

| 层次 | 技术 | 版本 | 选型理由 |
|------|------|------|---------|
| **UI 框架** | PySide6 / PyQt6 | 6.6+ | 最成熟的 Python 桌面 GUI 框架，原生性能，丰富组件 |
| **深度学习引擎** | ultralytics | 8.2+ | YOLOv8 官方库，统一 API（train/val/predict/export） |
| **热力图** | pytorch-grad-cam | 1.5+ | 社区最活跃的 Grad-CAM 实现，支持 YOLO |
| **数据可视化** | matplotlib + seaborn | 3.8+ | 损失曲线、对比图表 |
| **数据存储** | SQLite (sqlite3) | 内置 | 零配置、单文件、足够轻量 |
| **YAML 处理** | PyYAML | 6.0+ | 配置文件解析 |
| **图像处理** | OpenCV (cv2) | 4.9+ | 图像读写、检测框绘制 |
| **数据处理** | pandas + numpy | 2.2+ | 数据分析和 CSV 导出 |
| **GPU 检测** | torch.cuda / nvidia-smi / pynvml | - | GPU 状态监控 |
| **系统信息** | psutil | 5.9+ | CPU/内存/磁盘检测 |
| **模型导出** | ultralytics export | - | 原生支持 ONNX/TensorRT/OpenVINO |
| **打包分发** | PyInstaller | 6.0+ | 单文件可执行程序打包 |

### 5.2 关键依赖版本锁定

```txt
# requirements.txt
ultralytics>=8.2.0,<9.0.0
PySide6>=6.6.0
PyYAML>=6.0
matplotlib>=3.8.0
seaborn>=0.13.0
pandas>=2.2.0
numpy>=1.26.0,<2.0.0
opencv-python>=4.9.0
pytorch-grad-cam>=1.5.0
torch>=2.2.0
torchvision>=0.17.0
Pillow>=10.0.0
psutil>=5.9.0
pynvml>=11.0.0
```

### 5.3 为什么不选 Web 架构

| 维度 | 桌面应用 (PySide6) | Web 应用 |
|------|-------------------|----------|
| 部署复杂度 | 一键安装 exe | 需要 Python 环境 + 浏览器 |
| GPU 访问 | 原生直接调用 | 需要额外配置 |
| 文件系统访问 | 原生 | 受限 |
| 离线使用 | ✅ | 需要本地服务器 |
| 实时日志 | 原生多线程 | 需要 WebSocket |
| 目标用户的计算机基础 | 较低（学生） | 需要一定基础 |

**结论**：桌面应用更适合目标用户群体（毕设学生、科研人员）。

---

## 6. 数据库设计

### 6.1 ER 图

```
┌──────────────────────┐
│  environment_profiles │  ⭐ 新增
├──────────────────────┤
│ PK id                │
│    name              │
│    source            │  -- auto / manual / remote
│    gpu_json          │  -- GPU 信息 JSON
│    cpu_json          │  -- CPU/内存 信息 JSON
│    disk_json         │  -- 磁盘信息 JSON
│    software_json     │  -- 软件版本 JSON
│    env_grade         │  -- 优秀/良好/可用/勉强/不足
│    total_vram_mb     │
│    can_train         │
│    warnings_json     │
│    recommended_params│  -- 推荐参数 JSON
│    created_at        │
│    updated_at        │
└──────────────────────┘
         │
         │ (训练时关联)
         ▼
┌─────────────────┐
│   train_records  │
├─────────────────┤
│ PK id           │
│    model_name   │──────────────┐
│    yaml_path    │              │
│    data_yaml    │              │
│    epochs       │              │
│    batch_size   │              │
│    img_size     │              │
│    lr           │              │
│    optimizer    │              │
│    device       │              │
│    start_time   │              │
│    end_time     │              │
│    duration_sec │              │
│    status       │              │
│    best_epoch   │              │
│    mAP50        │              │
│    mAP50_95     │              │
│    precision    │              │
│    recall       │              │
│    best_pt_path │              │
│    last_pt_path │              │
│    results_csv  │              │
│    notes        │              │
│    env_profile_id│ ⭐ FK ──────┘
└─────────────────┘              
                                 
┌─────────────────┐              
│  train_configs   │              
├─────────────────┤              
│ PK id           │              
│    name         │              
│    record_id FK ├──────────────┘
│    config_json  │  (完整配置JSON)
│    created_at   │
└─────────────────┘
```

### 6.2 SQL Schema

```sql
-- ⭐ 环境档案表（新增）
CREATE TABLE IF NOT EXISTS environment_profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'auto',  -- auto / manual / remote
    gpu_json TEXT,                        -- JSON: [GPUInfo, ...]
    cpu_json TEXT,                        -- JSON: CPUInfo
    disk_json TEXT,                       -- JSON: [DiskInfo, ...]
    software_json TEXT,                   -- JSON: SoftwareEnv
    env_grade TEXT,                       -- 优秀 / 良好 / 可用 / 勉强 / 不足
    total_vram_mb INTEGER DEFAULT 0,
    can_train INTEGER DEFAULT 1,          -- 0/1
    warnings_json TEXT,                   -- JSON: [warning_str, ...]
    recommended_params_json TEXT,         -- JSON: {batch_size, img_size, workers, ...}
    created_at TEXT DEFAULT (datetime('now', 'localtime')),
    updated_at TEXT DEFAULT (datetime('now', 'localtime'))
);

-- 训练记录表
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
    env_profile_id INTEGER,              -- ⭐ FK → environment_profiles.id
    created_at TEXT DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (env_profile_id) REFERENCES environment_profiles(id)
);

-- 训练配置预设表
CREATE TABLE IF NOT EXISTS train_configs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    config_json TEXT NOT NULL,  -- 完整配置 JSON
    created_at TEXT DEFAULT (datetime('now', 'localtime'))
);

-- 批量训练任务表
CREATE TABLE IF NOT EXISTS batch_tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    model_ids TEXT NOT NULL,     -- JSON 数组，记录包含的模型
    status TEXT DEFAULT 'pending',
    created_at TEXT DEFAULT (datetime('now', 'localtime')),
    completed_at TEXT
);

-- 索引
CREATE INDEX idx_records_model ON train_records(model_name);
CREATE INDEX idx_records_status ON train_records(status);
CREATE INDEX idx_records_created ON train_records(created_at);
```

---

## 7. 接口设计

### 7.1 UI 层 → 业务层接口

采用**信号-槽机制**（Qt 风格），业务层通过回调通知 UI 层：

```python
# 训练进度回调协议
class TrainCallback(Protocol):
    def on_epoch_end(self, epoch: int, metrics: dict):
        """每个 epoch 结束回调"""
        ...
    
    def on_train_start(self, model_name: str):
        """训练开始回调"""
        ...
    
    def on_train_end(self, model_name: str, success: bool, result: dict):
        """训练结束回调"""
        ...
    
    def on_batch_end(self, completed: int, total: int):
        """批量训练进度回调"""
        ...
```

### 7.2 核心 API 接口

```python
# 训练管理器对外接口
class ITrainManager(ABC):
    @abstractmethod
    def start_single(self, config: TrainConfig) -> TrainRecord: ...
    
    @abstractmethod
    def start_batch(self, configs: List[TrainConfig]) -> List[TrainRecord]: ...
    
    @abstractmethod
    def pause(self) -> bool: ...
    
    @abstractmethod
    def resume(self) -> bool: ...
    
    @abstractmethod
    def stop(self) -> bool: ...
    
    @abstractmethod
    def get_status(self) -> TrainProgress: ...

# 工具箱对外接口
class IToolboxManager(ABC):
    @abstractmethod
    def predict_image(self, model: str, image: str) -> np.ndarray: ...
    
    @abstractmethod
    def predict_video(self, model: str, video: str, output: str) -> str: ...
    
    @abstractmethod
    def generate_heatmap(self, model: str, image: str) -> np.ndarray: ...
    
    @abstractmethod
    def compare_curves(self, record_ids: List[int]) -> plt.Figure: ...
    
    @abstractmethod
    def benchmark_fps(self, model: str) -> dict: ...
    
    @abstractmethod
    def export_model(self, model: str, fmt: str) -> str: ...
```

---

## 8. UI/UX 设计

### 8.1 主窗口布局

```
┌───────────────────────────────────────────────────────────┐
│  🏷️ YOLO 可视化训练工具          [关于] [设置] [最小化] [×] │
├───────────────────────────────────────────────────────────┤
│  ┌────────┬──────────┬──────────┬──────────┬──────────┐  │
│  │⭐环境检查│ 模型选择  │ 训练配置  │ 统计分析  │ 模型工具箱│  │
│  └────────┴──────────┴──────────┴──────────┴──────────┘  │
│                                                           │
│  ┌─ 标签页内容区域 ─────────────────────────────────────┐  │
│  │                                                      │  │
│  │   ┌─────────────────┐  ┌──────────────────────────┐  │  │
│  │   │                 │  │                          │  │  │
│  │   │  左侧面板        │  │  右侧内容区域             │  │  │
│  │   │  (列表/配置)     │  │  (预览/图表/终端)         │  │  │
│  │   │                 │  │                          │  │  │
│  │   └─────────────────┘  └──────────────────────────┘  │  │
│  │                                                      │  │
│  └──────────────────────────────────────────────────────┘  │
│                                                           │
│  ┌─ 状态栏 ────────────────────────────────────────────┐  │
│  │  🟢 就绪  |  GPU: NVIDIA RTX 4060 (8GB)  |  模型: -  │  │
│  └──────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────┘
```

### 8.2 五大标签页设计

#### Tab 0 — 环境检查 ⭐（训练前置入口，自动检测 + 手动模板双模式）

```
┌──────────────────────────────────────────────────────────────┐
│  🔍 环境检查 — 训练前的第一步                                  │
│                                                              │
│  ┌─ 模式选择 ─────────────────────────────────────────────┐  │
│  │  ● 本机自动检测    ○ 手动填写环境参数  [加载已保存方案 ▼] │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌─ 硬件检测结果 ─────────────────────────────────────────┐  │
│  │                                                        │  │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐     │  │
│  │  │ 🎮 GPU       │  │ 🖥️ CPU      │  │ 💾 磁盘      │     │  │
│  │  │             │  │             │  │             │     │  │
│  │  │ RTX 4060    │  │ i7-13700K   │  │ D: 总512GB  │     │  │
│  │  │ 显存: 8GB   │  │ 16核(24线程)│  │ 可用: 320GB │     │  │
│  │  │ CUDA: 12.4  │  │ 内存: 32GB  │  │ SSD: ✅     │     │  │
│  │  │ ✅           │  │ ✅          │  │ ✅          │     │  │
│  │  └─────────────┘  └─────────────┘  └─────────────┘     │  │
│  │                                                        │  │
│  │  ┌──────────────────────────────────────────────┐      │  │
│  │  │ 📋 软件环境                                   │      │  │
│  │  │ Python 3.10 | PyTorch 2.2.1+cu121 | CUDA ✅  │      │  │
│  │  │ ultralytics 8.2.0 | OpenCV 4.9.0             │      │  │
│  │  └──────────────────────────────────────────────┘      │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌─ 环境评估 ─────────────────────────────────────────────┐  │
│  │                                                        │  │
│  │  评级: 🟢 良好 (可用显存 8GB，适合常规训练)              │  │
│  │                                                        │  │
│  │  ⚠️ 注意事项:                                           │  │
│  │  • 显存 8GB，建议 batch_size ≤ 16，避免 OOM             │  │
│  │  • 推荐使用混合精度训练 (AMP) 以减少显存占用             │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌─ 智能推荐 ─────────────────────────────────────────────┐  │
│  │                                                        │  │
│  │  📊 推荐训练参数                                        │  │
│  │  ┌────────────┬──────────┬──────────┬──────────────┐  │  │
│  │  │ Batch Size │ Img Size │ Workers  │ 混合精度 AMP │  │  │
│  │  ├────────────┼──────────┼──────────┼──────────────┤  │  │
│  │  │    16      │   640    │    6     │    ✅ 开启    │  │  │
│  │  └────────────┴──────────┴──────────┴──────────────┘  │  │
│  │                                                        │  │
│  │  🏗️ 推荐可用模型规模                                      │  │
│  │  ✅ YOLOv8n (nano)     ✅ YOLOv8s (small)               │  │
│  │  ✅ YOLOv8m (medium)   ⚠️ YOLOv8l (需 ≥12GB，可能OOM)   │  │
│  │  ❌ YOLOv8x (需 ≥16GB)                                  │  │
│  │                                                        │  │
│  │  [🔍 重新检测]  [💾 保存环境方案]  [📋 应用到训练配置 →] │  │
│  └────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────┘
```

**手动填写模式**（切换后显示）：

```
┌──────────────────────────────────────────────────────────────┐
│  📝 手动环境参数模板                                           │
│                                                              │
│  ┌─ GPU 信息 ─────────────────────────────────────────────┐  │
│  │  GPU 型号:  [_________________________] (如 RTX 4090)  │  │
│  │  显存大小:  [____] MB  (如 24576)                      │  │
│  │  GPU 数量:  [__]                                       │  │
│  │  CUDA 版本: [________] (如 12.4，可选)                 │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌─ CPU / 内存 ──────────────────────────────────────────┐  │
│  │  CPU 核心数: [____] (逻辑核心，如 24)                   │  │
│  │  内存大小:   [____] GB (如 64)                         │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌─ 磁盘 ────────────────────────────────────────────────┐  │
│  │  可用空间: [____] GB (如 500)                          │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  ┌─ 软件环境 (可选) ─────────────────────────────────────┐  │
│  │  Python 版本:   [________] (如 3.10)                   │  │
│  │  PyTorch 版本:  [________] (如 2.2.1)                  │  │
│  │  ☐ 有 CUDA 支持                                       │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
│  [重置]  [从本机自动填充当前值]  [校验并生成推荐方案 →]       │
└──────────────────────────────────────────────────────────────┘
```

**设计要点**：
1. **默认 Tab 0**：软件启动后默认显示环境检查页，引导用户先完成环境检测
2. **自动/手动双模式**：本机 GPU 可自动检测；远程服务器/云端 GPU 用手动模板
3. **评级可视化**：用颜色编码（绿/黄/橙/红）直观展示环境等级
4. **模型规模过滤**：检测后自动标记哪些模型规模可用，避免用户选了 OOM 的模型
5. **一键应用**：点击"应用到训练配置"后，自动跳转 Tab 2（训练配置）并填充推荐值

#### Tab 1 — 模型选择

```
┌─────────────────────────────────────────────────────────┐
│  🔍 [搜索模型...]           [分类筛选 ▼]  [导入自定义YAML] │
├────────────────────┬────────────────────────────────────┤
│  模型列表（左侧）    │  📄 YAML 预览（右侧）               │
│                    │                                    │
│  ▼ 注意力机制 (42)   │  # YOLOv8n-BiFormer               │
│    ☐ Biformer      │  nc: 80                            │
│    ☐ CBAM          │  scales:                           │
│    ☐ SE            │    n: [0.33, 0.25, 1024]           │
│    ☐ ECA           │  backbone:                         │
│    ☐ CA            │    - [-1, 1, Conv, [64, 3, 2]]     │
│    ...              │    - [-1, 1, BiFormer, []]         │
│                    │    ...                              │
│  ▼ 轻量化Backbone   │                                    │
│    ☐ C2f-Faster    │                                    │
│    ☐ GhostNet      │                                    │
│    ...              │                                    │
│                    │                                    │
│  ▼ 多尺度融合Neck   │                                    │
│    ...              │                                    │
│                    │                                    │
│  ☐ 全选            │    [使用此模型]                      │
└────────────────────┴────────────────────────────────────┘
```

#### Tab 2 — 训练配置

```
┌─────────────────────────────────────────────────────────┐
│  当前模型: YOLOv8n + Biformer    📊 环境: RTX 4060 (8GB)│  ← ⭐ 显示当前环境
│                                                         │
│  ┌─ 智能推荐（来自环境检查）⭐ ─────────────────────┐  │
│  │  推荐 Batch Size: 16  |  Image Size: 640          │  │
│  │  推荐 Workers: 6      |  AMP: ✅                  │  │
│  │  [应用推荐值]  [忽略，手动配置]                    │  │
│  └──────────────────────────────────────────────────┘  │
│                                                         │
│  ┌─ 基本参数 ────────────────────────────────────────┐  │
│  │  数据集路径: [________________] [浏览...]          │  │
│  │  Epochs:     [100        ]                        │  │
│  │  Batch Size: [16         ] ← ⭐ 环保检查推荐值      │  │
│  │  Image Size: [640        ]                        │  │
│  │  Learning Rate: [0.01    ]                        │  │
│  │  Device:     [GPU 0 ▼]   [检测GPU]                │  │
│  └──────────────────────────────────────────────────┘  │
│                                                         │
│  ┌─ 高级参数（展开/折叠）────────────────────────────┐  │
│  │  优化器:      [SGD ▼]                             │  │
│  │  Weight Decay: [0.0005  ]                         │  │
│  │  Momentum:     [0.937   ]                         │  │
│  │  Warmup Epochs:[3.0     ]                         │  │
│  │  Workers:      [8       ]                         │  │
│  │  ☑ 使用预训练权重  ☑ 数据增强  ☐ 断点续训           │  │
│  └──────────────────────────────────────────────────┘  │
│                                                         │
│  ┌─ 批量训练 ────────────────────────────────────────┐  │
│  │  ☑ 启用批量训练  [管理队列...]                     │  │
│  │  已选模型: 5 个 (YOLOv8n+Biformer, ...)           │  │
│  └──────────────────────────────────────────────────┘  │
│                                                         │
│  [保存配置]  [加载配置]          [🚀 开始训练]           │
└─────────────────────────────────────────────────────────┘
```

#### Tab 3 — 统计分析

```
┌─────────────────────────────────────────────────────────┐
│  [筛选: 全部 ▼] [时间范围: 最近30天 ▼] [导出CSV]         │
│                                                         │
│  ┌───────────────────────────────────────────────────┐  │
│  │ 训练记录表格                                        │  │
│  │ ┌─────┬──────────┬──────┬──────┬──────┬──────┬───┐│  │
│  │ │选择 │ 模型名称  │mAP50 │mAP50-│ Prec │ Rec  │...││  │
│  │ │     │          │      │  95  │      │      │   ││  │
│  │ ├─────┼──────────┼──────┼──────┼──────┼──────┼───┤│  │
│  │ │ ☑   │Biformer  │0.852 │0.621 │0.873 │0.791 │   ││  │
│  │ │ ☐   │CBAM      │0.847 │0.615 │0.868 │0.784 │   ││  │
│  │ │ ☐   │AFPN      │0.861 │0.633 │0.881 │0.802 │   ││  │
│  │ │ ☐   │Baseline  │0.835 │0.602 │0.856 │0.771 │   ││  │
│  │ └─────┴──────────┴──────┴──────┴──────┴──────┴───┘│  │
│  └───────────────────────────────────────────────────┘  │
│                                                         │
│  [对比选中模型]  [查看详情]  [删除记录]  [导出选中为CSV]   │
└─────────────────────────────────────────────────────────┘
```

#### Tab 4 — 模型工具箱

```
┌─────────────────────────────────────────────────────────┐
│  ┌─ 推理检测 ────────────────────────────────────────┐  │
│  │  模型: [选择训练记录 ▼] 或 [选择 .pt 文件...]       │  │
│  │  输入: ○ 图片  ○ 视频  ○ 摄像头                    │  │
│  │  置信度阈值: [0.25____]  IoU: [0.45____]           │  │
│  │  [开始推理]                                         │  │
│  └──────────────────────────────────────────────────┘  │
│                                                         │
│  ┌─ 热力图 ──────────────────────────────────────────┐  │
│  │  图片: [选择图片...]                                │  │
│  │  模型: [选择 .pt 文件...]  [多模型对比...]         │  │
│  │  [生成热力图]                                       │  │
│  └──────────────────────────────────────────────────┘  │
│                                                         │
│  ┌─ 曲线对比 ────────────────────────────────────────┐  │
│  │  选择训练记录（多选）:                               │  │
│  │  ☑ YOLOv8n+Biformer  ☑ YOLOv8n+CBAM               │  │
│  │  对比指标: [mAP50 ▼]                               │  │
│  │  [生成对比图]  [导出高清图]                         │  │
│  └──────────────────────────────────────────────────┘  │
│                                                         │
│  ┌─ 性能测试 & 模型导出 ────────────────────────────┐  │
│  │  FPS 测试: 模型 [选择...]  设备 [GPU ▼]  [测速]    │  │
│  │  模型导出: 模型 [选择...]                           │  │
│  │  格式: ☐ ONNX  ☐ TensorRT  ☐ OpenVINO  ☐ RKNN    │  │
│  │  [导出模型]                                         │  │
│  └──────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

### 8.3 颜色方案与视觉规范

| 元素 | 色值 | 用途 |
|------|------|------|
| 主色调 | `#1a73e8` (Google Blue) | 按钮、选中、链接 |
| 成功色 | `#34a853` | 训练完成、指标达标 |
| 警告色 | `#fbbc04` | 训练中、需要注意 |
| 错误色 | `#ea4335` | 训练失败、错误提示 |
| 背景色 | `#f8f9fa` | 页面背景 |
| 卡片色 | `#ffffff` | 面板/卡片背景 |
| 字体主色 | `#202124` | 正文 |
| 字体辅色 | `#5f6368` | 说明文字 |

---

## 9. 开发计划与里程碑

### 9.1 总体时间线

```
Phase 0: 项目初始化       ██░░░░░░░░░░  2 天
Phase 1: 核心引擎+环境检测 █████░░░░░░░  8 天  ⭐ 含环境检测
Phase 2: UI框架搭建       ██████░░░░░░  5 天
Phase 3: 环境检查模块     ███████░░░░░  5 天  ⭐ 新增
Phase 4: 模型管理模块     █████████░░░  5 天
Phase 5: 训练执行模块     ██████████░░  7 天
Phase 6: 统计分析模块     ████████████  5 天
Phase 7: 模型工具箱       █████████████ 7 天
Phase 8: 批量训练+联调    █████████████ 7 天
Phase 9: 模型库构建       █████████████ 10 天
Phase 10: 测试+打包       █████████████ 7 天
Phase 11: 文档+发布       █████████████ 3 天
────────────────────────────────────────────
总计: ~71 天 (约 10 周)
```

### 9.2 详细里程碑

#### Phase 0 — 项目初始化 (Day 1-2)
| 任务 | 产出 | 负责人 |
|------|------|--------|
| 创建项目目录结构 | 完整目录 | Dev |
| 初始化 Git 仓库 + .gitignore | Git repo | Dev |
| 配置虚拟环境 + requirements.txt | venv | Dev |
| 编写开发规范（代码风格、命名约定） | CONTRIBUTING.md | Dev |
| 搭建日志系统 | utils/logger.py | Dev |

#### Phase 1 — 核心引擎+环境检测 (Day 3-10) ⭐
| 任务 | 产出 | 负责人 |
|------|------|--------|
| 封装 ultralytics 训练 API | core/trainer.py | Dev |
| 封装推理 API | core/predictor.py | Dev |
| 封装模型导出 API | core/exporter.py | Dev |
| Grad-CAM 热力图引擎 | core/grad_cam.py | Dev |
| FPS 基准测试引擎 | core/fps_benchmark.py | Dev |
| YAML 解析与校验工具 | utils/yaml_helper.py | Dev |
| **GPU 检测工具** | utils/gpu_detector.py | Dev |
| **系统信息采集工具 (CPU/RAM/Disk)** | utils/sys_info.py | Dev |
| **⭐ 环境检测引擎 (EnvDetector)** | core/env_detector.py | Dev |
| **⭐ 参数推荐引擎 (ParamRecommender)** | services/param_recommender.py | Dev |

#### Phase 2 — UI 框架搭建 (Day 11-15)
| 任务 | 产出 | 负责人 |
|------|------|--------|
| PySide6 主窗口框架 | ui/main_window.py | Dev |
| **五大标签页骨架**（含环境检查 Tab） | ui/tabs/*.py | Dev |
| 全局 QSS 样式表 | ui/styles.py | Dev |
| 基础 UI 组件封装（按钮、输入框、表格、环境卡片） | ui/widgets/ | Dev |

#### Phase 3 — 环境检查模块 ⭐ (Day 16-20)
| 任务 | 产出 | 负责人 |
|------|------|--------|
| **EnvironmentManager 服务** | services/environment_manager.py | Dev |
| **环境检测 UI（自动检测面板）** | ui/tabs/env_check_tab.py | Dev |
| **手动环境参数填写对话框** | ui/dialogs/manual_env_dialog.py | Dev |
| **环境摘要卡片组件** | ui/widgets/env_summary_card.py | Dev |
| **环境方案数据库 CRUD** | services/database.py (扩展) | Dev |
| **环境→训练配置参数自动填充** | 与 train_config_panel 联动 | Dev |

#### Phase 4 — 模型管理模块 (Day 21-25)
| 任务 | 产出 | 负责人 |
|------|------|--------|
| ModelManager 服务 | services/model_manager.py | Dev |
| 模型列表组件（分类树+搜索） | ui/widgets/model_selector.py | Dev |
| YAML 预览组件（语法高亮） | ui/widgets/yaml_preview.py | Dev |
| 模型选择标签页整合 | ui/tabs/model_tab.py | Dev |

#### Phase 5 — 训练执行模块 (Day 26-32)
| 任务 | 产出 | 负责人 |
|------|------|--------|
| TrainManager 服务（单次训练） | services/train_manager.py | Dev |
| 训练配置面板 UI | ui/widgets/train_config_panel.py | Dev |
| 训练进度组件 | ui/widgets/train_progress.py | Dev |
| 实时损失曲线（matplotlib 嵌入 Qt） | ui/widgets/loss_chart.py | Dev |
| 日志终端组件 | ui/widgets/log_console.py | Dev |
| 训练配置标签页整合 | ui/tabs/train_tab.py | Dev |

#### Phase 6 — 统计分析模块 (Day 33-37)
| 任务 | 产出 | 负责人 |
|------|------|--------|
| SQLite 数据库服务 | services/database.py | Dev |
| StatsManager 服务 | services/stats_manager.py | Dev |
| 训练记录表格组件 | ui/widgets/stats_table.py | Dev |
| 多模型指标对比 | - | Dev |
| CSV 导出功能 | - | Dev |
| 统计分析标签页整合 | ui/tabs/stats_tab.py | Dev |

#### Phase 7 — 模型工具箱 (Day 38-44)
| 任务 | 产出 | 负责人 |
|------|------|--------|
| ToolboxManager 服务 | services/toolbox_manager.py | Dev |
| 图片/视频/摄像头推理 UI | ui/tabs/toolbox_tab.py | Dev |
| Grad-CAM 热力图生成 UI | - | Dev |
| 多模型曲线对比 UI | - | Dev |
| FPS 测速 UI | - | Dev |
| 模型导出对话框 | ui/dialogs/export_dialog.py | Dev |
| 工具箱标签页整合 | - | Dev |

#### Phase 8 — 批量训练 + 系统联调 (Day 45-51)
| 任务 | 产出 | 负责人 |
|------|------|--------|
| TrainManager 批量训练支持 | services/train_manager.py | Dev |
| 批量训练对话框 | ui/dialogs/batch_train_dialog.py | Dev |
| 训练队列管理 | - | Dev |
| 模块间集成测试 | tests/ | QA |
| 异常处理与错误提示完善 | - | Dev |

#### Phase 9 — 模型库构建 (Day 52-61)
| 任务 | 产出 | 负责人 |
|------|------|--------|
| 搜集/整理 157 种改进 YAML | models_yaml/ | Dev |
| 按类别组织目录结构 | - | Dev |
| 编写模型索引文件 | models_yaml/_index.json | Dev |
| YAML 格式规范化校验 | - | Dev |
| 模型描述与论文引用标注 | - | Dev |

#### Phase 10 — 测试 + 打包 (Day 62-68)
| 任务 | 产出 | 负责人 |
|------|------|--------|
| 单元测试（核心模块覆盖率 > 80%） | tests/ | QA |
| 集成测试（完整训练流程） | - | QA |
| Windows 打包（PyInstaller） | dist/ | DevOps |
| Linux 打包 | dist/ | DevOps |
| 多 GPU 环境测试 | - | QA |
| 性能测试（训练开销 < 5%） | - | QA |

#### Phase 11 — 文档 + 发布 (Day 69-71)
| 任务 | 产出 | 负责人 |
|------|------|--------|
| 用户使用手册 | docs/user_guide.md | Dev |
| 开发指南 | docs/dev_guide.md | Dev |
| 视频教程录制 | - | Dev |
| Release Notes | docs/changelog.md | Dev |

---

## 10. 测试策略

### 10.1 测试金字塔

```
           ┌──────┐
           │ E2E  │  完整训练流程测试（2-3 个场景）
           │ 10%  │
          ┌┴──────┴┐
          │ 集成测试 │  模块间交互测试（批量训练、工具箱调用）
          │   25%   │
         ┌┴────────┴┐
         │  单元测试  │  核心逻辑全覆盖
         │    65%    │
         └──────────┘
```

### 10.2 测试用例设计

#### 单元测试

| 模块 | 测试重点 | 用例数（预估） |
|------|---------|---------------|
| **EnvDetector** | GPU/CPU/软件检测准确性、多GPU、无GPU降级 | 10 |
| **ParamRecommender** | 不同VRAM档位推荐正确性、边界值 | 8 |
| **EnvironmentManager** | 自动检测、手动创建、保存/加载方案 | 8 |
| ModelManager | 扫描、分类、搜索、YAML 校验 | 15 |
| TrainManager | 配置解析、单次/批量训练 | 12 |
| StatsManager | CRUD、对比、导出 | 10 |
| ToolboxManager | 推理、热力图、FPS、导出 | 12 |
| YAMLHelper | 解析、校验、合并 | 8 |
| Database | 建表、增删改查 | 6 |
| GPUDetector | 可用性、显存信息 | 4 |

#### 集成测试

| 场景 | 描述 |
|------|------|
| 环境检测→训练 | 自动检测环境 → 获得推荐参数 → 应用到训练配置 → 启动训练 |
| 手动环境填写 | 用户填写远程GPU参数 → 校验 → 生成推荐 → 保存方案 |
| 端到端训练 | 选择模型 → 配置参数 → 训练 → 保存记录 → 查看统计 |
| 批量训练 | 选 3 个模型 → 批量训练 → 验证全部完成 → 对比曲线 |
| 热力图 | 训练完成后 → 选择模型 → 生成热力图 → 验证输出 |
| 模型导出 | 训练完成 → 导出 ONNX → 验证文件存在且可用 |

#### 验收测试

| 编号 | 验收标准 |
|------|---------|
| AT0 | **环境检测 10 秒内完成，评级准确率 100%**（与 nvidia-smi/psutil 对照验证） |
| AT1 | 新手用户 30 分钟内完成首次训练（含环境检测→配置→训练全流程） |
| AT2 | 批量训练 5 个模型，自动依次执行，中途失败不影响后续 |
| AT3 | 训练记录完整保存，可查询、对比、导出 CSV |
| AT4 | 热力图生成结果可复现 |
| AT5 | ONNX/TensorRT 导出模型可在对应平台加载 |
| AT6 | 训练过程额外 CPU/GPU 开销 < 5% |

---

## 11. 部署与运维

### 11.1 打包方案

```bash
# Windows 打包（PyInstaller）
pyinstaller --name="YOLO_Trainer" \
    --windowed \
    --icon=resources/icons/app.ico \
    --add-data="models_yaml;models_yaml" \
    --add-data="resources;resources" \
    --hidden-import=ultralytics \
    --hidden-import=torch \
    --hidden-import=cv2 \
    main.py

# 一键启动脚本 (start.py)
import subprocess
import sys

def check_environment():
    """检查 Python 版本和依赖"""
    if sys.version_info < (3, 8):
        print("❌ 需要 Python 3.8+")
        sys.exit(1)
    print("✅ Python 版本检查通过")

def install_deps():
    """安装依赖"""
    subprocess.check_call([sys.executable, "-m", "pip", "install", 
                          "ultralytics", "pyyaml", "PySide6", 
                          "matplotlib", "pandas", "opencv-python",
                          "pytorch-grad-cam", "-q"])

if __name__ == "__main__":
    check_environment()
    install_deps()
    from main import main
    main()
```

### 11.2 用户数据目录

所有用户相关数据存储在 `~/.yolo_trainer/`：

```
~/.yolo_trainer/
├── database.db              # SQLite 训练记录
├── configs/                  # 用户配置预设
├── exported_models/          # 导出模型存放
├── heatmaps/                 # 热力图输出
├── logs/                     # 训练日志
└── cache/                    # 临时缓存
```

### 11.3 更新策略

- **模型 YAML 库更新**：通过在线 JSON 索引文件增量同步，无需重新安装
- **软件版本更新**：PyInstaller 打包增量更新包（只更新变更文件）

---

## 12. 风险与应对

| 风险 | 概率 | 影响 | 应对措施 |
|------|------|------|---------|
| **环境检测因驱动/CUDA问题失败** | 中 | 高 | 检测失败时引导用户使用手动模板；torch.cuda 不可用则降级为 nvidia-smi 检测 |
| **参数推荐与实际GPU行为不匹配** | 中 | 中 | 推荐值偏保守；训练失败( OOM )后自动记录并调低下次推荐 |
| ultralytics API 重大变更 | 中 | 高 | 锁定版本范围，核心 API 加适配层 |
| 157 种 YAML 来源不明确/版权问题 | 高 | 高 | 基于论文开源实现自行编写，标注引用 |
| PySide6 与 GPU 线程冲突 | 中 | 中 | 训练线程与 UI 线程分离，QThread 封装 |
| 不同 GPU 型号兼容性 | 中 | 中 | 多环境测试（RTX 3060/4060/4090） |
| PyInstaller 打包体积过大 | 高 | 中 | 排除不必要依赖，提供精简版/完整版 |
| 批量训练内存泄漏 | 低 | 高 | 每个模型训练后显式释放 GPU 内存 |
| 热力图对不同 YOLO 结构的适配 | 中 | 中 | 自动检测目标层，提供手动配置入口 |

---

## 13. 复现路线图

### 13.1 复现策略

由于原推文**未提供源代码**，复现采用**功能等价重建**策略：
- 基于推文描述的功能特征正向推导设计
- 使用业已验证的开源组件（ultralytics + PySide6 + pytorch-grad-cam）
- YAML 模型库基于公开发表的论文改进结构自行构建

### 13.2 最小可行产品（MVP）范围

作为第一版，聚焦以下核心功能：

```
MVP = 环境检查 + 模型选择 + 单次训练 + 实时日志 + 统计记录
```

| 功能 | MVP | V1.0 | V2.0 |
|------|-----|------|------|
| **⭐ 环境检测（自动+手动）** | ✅ | ✅ | ✅ |
| **⭐ 智能训练参数推荐** | ✅ | ✅ | ✅ |
| 模型列表 + YAML 预览 | ✅ | ✅ | ✅ |
| 单次训练 | ✅ | ✅ | ✅ |
| 实时训练日志 | ✅ | ✅ | ✅ |
| 训练记录存储 | ✅ | ✅ | ✅ |
| 批量训练 | - | ✅ | ✅ |
| 统计分析 + CSV 导出 | - | ✅ | ✅ |
| 图片/视频推理 | - | ✅ | ✅ |
| Grad-CAM 热力图 | - | ✅ | ✅ |
| 损失曲线对比 | - | ✅ | ✅ |
| FPS 测速 | - | - | ✅ |
| ONNX/TensorRT 导出 | - | - | ✅ |
| 157 种完整 YAML 库 | - | - | ✅ |

### 13.3 推荐开发顺序

```
MVP (Phase 0-5, 约 6 周): ⭐ 含环境检测
  └── 先跑通"检测环境→选模型→获推荐参数→训练→看结果"这个最小闭环

V1.0 (Phase 6-9, 约 5 周):
  └── 加入批量训练、工具箱、统计对比、完整模型库

V2.0 (Phase 10-11, 约 2 周):
  └── 部署导出、测试完善、打包发布
```

---

## 附录

### A. 推文功能对照表

| 推文功能点 | 本方案对应模块 | 实现方式 |
|-----------|---------------|---------|
| **⭐ 环境检测（本方案新增）** | 环境检查模块 + EnvDetector | torch.cuda + psutil + nvidia-smi + 手动模板 |
| **⭐ 智能参数推荐（本方案新增）** | ParamRecommender | VRAM→Batch/Scale 映射表 |
| 157 种改进模型 YAML | 模型管理模块 + models_yaml/ | 目录分类 + 索引 JSON |
| 右侧实时预览 YAML 源码 | YAML 预览组件 | PySide6 QTextEdit + 语法高亮 |
| 一键选模型训练 | 训练管理模块 | TrainManager.start_training() |
| 批量训练 | 训练管理模块 | TrainManager.start_batch_training() |
| 实时训练进度 | 训练进度组件 | QThread + 信号回调 |
| 图片/视频/摄像头推理 | 工具箱管理模块 | ToolboxManager.infer_*() |
| Grad-CAM 热力图 | 热力图引擎 | pytorch-grad-cam |
| 损失/精度曲线对比 | 曲线对比功能 | matplotlib 嵌入 |
| FPS 测速 | 性能测试引擎 | ToolboxManager.benchmark_fps() |
| ONNX/TensorRT/RKNN 导出 | 模型导出器 | ultralytics.export() |
| 训练记录与 CSV 导出 | 统计分析模块 | SQLite + pandas.to_csv() |

### B. 关键参考资源

- **ultralytics**: https://github.com/ultralytics/ultralytics
- **pytorch-grad-cam**: https://github.com/jacobgil/pytorch-grad-cam
- **YOLOv8 架构参考**: https://docs.ultralytics.com/
- **PySide6 文档**: https://doc.qt.io/qtforpython-6/

### C. 方案维护

| 版本 | 日期 | 修订内容 | 修订人 |
|------|------|---------|--------|
| V1.0 | 2026-06-05 | 初始版本，完整开发方案 | WorkBuddy AI |
| **V1.1** | **2026-06-05** | **新增环境检查模块（F0），含自动检测+手动模板+参数推荐引擎；架构/UI/数据库/开发计划全面更新** | WorkBuddy AI |

---

> **方案状态：✅ 编写完成，可进入开发阶段**
>
> 下一步：启动 Phase 0（项目初始化），创建项目骨架和虚拟环境。
