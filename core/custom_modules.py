# YOLO 可视化训练工具 — 自定义模块注册
"""
为 ultralytics 提供自定义改进模块，包括各类注意力机制和组合模块。
这些模块会在训练开始前自动注册到 ultralytics.nn.tasks 的 globals 中，
使 parse_model() 能够识别并构建含有这些模块的 YAML 配置。

支持的模块：
  - ECA      : Efficient Channel Attention (CVPR 2020)
  - SELayer  : Squeeze-and-Excitation (CVPR 2018)
  - CA       : Coordinate Attention (CVPR 2021)
  - SimAM    : Simple Attention Module (ICML 2021)
  - GAM      : Global Attention Mechanism
  - NAM      : Normalization-based Attention Module
  - SGE      : Spatial Group-wise Enhance
  - ShuffleAttention : Shuffle Attention
  - TripletAttention : Triplet Attention
  - CoT      : Contextual Transformer
  - C2f_ECA, C2f_SE, C2f_CA, C2f_SimAM, C2f_GAM 等 : C2f + 注意力的组合模块
"""

import math
import torch
import torch.nn as nn

# 复用 ultralytics 的基础模块
from ultralytics.nn.modules import Conv


# ────────────────────────────────
# 1. 独立注意力模块
# ────────────────────────────────

class ECA(nn.Module):
    """Efficient Channel Attention (CVPR 2020).
    通过 1D 卷积实现通道注意力，无需降维。
    """

    def __init__(self, c1, gamma=2, b=1):
        super().__init__()
        t = int(abs((math.log(c1, 2) + b) / gamma))
        k = t if t % 2 else t + 1  # kernel size must be odd
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)
        y = self.sigmoid(y)
        return x * y.expand_as(x)


class SELayer(nn.Module):
    """Squeeze-and-Excitation (CVPR 2018).
    经典通道注意力：全局平均池化 → FC → ReLU → FC → Sigmoid
    """

    def __init__(self, c1, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(c1, c1 // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(c1 // reduction, c1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class CA(nn.Module):
    """Coordinate Attention (CVPR 2021).
    将位置信息嵌入通道注意力，分别对 H 和 W 方向做全局平均池化。
    """

    def __init__(self, c1, reduction=32):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mip = max(8, c1 // reduction)
        self.conv1 = nn.Conv2d(c1, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.Hardswish()
        self.conv_h = nn.Conv2d(mip, c1, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, c1, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()
        x_h = self.pool_h(x)  # (n,c,h,1)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)  # (n,c,1,w) -> (n,c,w,1)
        y = torch.cat([x_h, x_w], dim=2)  # (n,c,h+w,1)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        return identity * a_w * a_h


class SimAM(nn.Module):
    """Simple Attention Module (ICML 2021).
    基于神经科学能量函数的无参数注意力机制。
    """

    def __init__(self, c1, e_lambda=1e-4):
        super().__init__()
        self.activation = nn.Sigmoid()
        self.e_lambda = e_lambda

    def forward(self, x):
        b, c, h, w = x.size()
        n = w * h - 1
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        return x * self.activation(y)


class GAM(nn.Module):
    """Global Attention Mechanism.
    通道注意力 + 空间注意力串联。
    """

    def __init__(self, c1, reduction=4):
        super().__init__()
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1, c1 // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1 // reduction, c1, 1, bias=False),
            nn.Sigmoid(),
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(c1, c1 // reduction, 1, bias=False),
            nn.BatchNorm2d(c1 // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1 // reduction, c1 // reduction, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1 // reduction),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1 // reduction, 1, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        identity = x
        ca = self.channel_attn(x)
        sa = self.spatial_attn(x)
        return identity * ca * sa


class NAM(nn.Module):
    """Normalization-based Attention Module.
    基于 BatchNorm 权重的通道注意力。
    """

    def __init__(self, c1):
        super().__init__()
        self.channel_attn = nn.Sequential(
            nn.BatchNorm2d(c1, affine=True),
            nn.Sigmoid(),
        )
        self.spatial_attn = nn.Sequential(
            nn.BatchNorm2d(c1, affine=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, h, w = x.size()
        # Channel attention
        ca = self.channel_attn(x)
        # Spatial attention
        sa = self.spatial_attn(x)
        return x * ca * sa


class SGE(nn.Module):
    """Spatial Group-wise Enhance.
    对特征图按通道分组，每组内计算空间注意力。
    """

    def __init__(self, c1, groups=32):
        super().__init__()
        self.groups = groups
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.weight = nn.Parameter(torch.zeros(1, groups, 1, 1))
        self.bias = nn.Parameter(torch.ones(1, groups, 1, 1))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        g = self.groups
        # 调整通道数为 g 的整数倍
        if c % g != 0:
            pad = g - c % g
            x = nn.functional.pad(x, (0, 0, 0, 0, 0, pad))
            c = c + pad
        x = x.view(b, g, c // g, h, w)
        xn = x * self.avg_pool(x).sum(dim=2, keepdim=True)
        t = xn.sum(dim=2, keepdim=True)
        t = t / (h * w)
        t = t * self.weight + self.bias
        t = t.view(b, g, 1, 1, 1)
        x = x * self.sigmoid(t)
        x = x.view(b, c, h, w)
        if c != x.size(1):
            x = x[:, :c - (g - c % g) if c % g != 0 else c, :, :]
        return x


class ShuffleAttention(nn.Module):
    """Shuffle Attention.
    通道分组 + 通道/空间注意力混洗。
    """

    def __init__(self, c1, reduction=16, groups=32):
        super().__init__()
        self.groups = groups
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.cweight = nn.Parameter(torch.zeros(1, c1 // (2 * groups), 1, 1))
        self.cbias = nn.Parameter(torch.ones(1, c1 // (2 * groups), 1, 1))
        self.sweight = nn.Parameter(torch.zeros(1, c1 // (2 * groups), 1, 1))
        self.sbias = nn.Parameter(torch.ones(1, c1 // (2 * groups), 1, 1))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        g = self.groups
        # 通道对齐到 2*g 的倍数
        if c % (2 * g) != 0:
            pad = 2 * g - c % (2 * g)
            x = nn.functional.pad(x, (0, 0, 0, 0, 0, pad))
            orig_c = c
            c = c + pad
        else:
            orig_c = c

        x = x.view(b * g, c // g, h, w)
        x_0, x_1 = x.chunk(2, dim=1)

        # Channel attention branch
        xn = self.avg_pool(x_0)
        xn = self.cweight * xn + self.cbias
        xn = x_0 * self.sigmoid(xn)

        # Spatial attention branch
        xs = x_1
        xs = self.sweight * xs + self.sbias
        xs = x_1 * self.sigmoid(xs)

        out = torch.cat([xn, xs], dim=1)
        out = out.contiguous().view(b, c, h, w)
        # Channel shuffle
        out = out.view(b, g, c // g, h, w).transpose(1, 2).contiguous().view(b, c, h, w)

        if orig_c != c:
            out = out[:, :orig_c, :, :]
        return out


class TripletAttention(nn.Module):
    """Triplet Attention.
    分别沿 H、W、H-W 三个维度计算注意力并聚合。
    """

    def __init__(self, c1, no_spatial=False):
        super().__init__()
        self.cw = AttentionGate(c1)
        self.hc = AttentionGate(c1)
        self.no_spatial = no_spatial
        if not no_spatial:
            self.hw = AttentionGate(c1)

    def forward(self, x):
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()
        x_out1 = self.cw(x_perm1)
        x_out11 = x_out1.permute(0, 2, 1, 3).contiguous()

        x_perm2 = x.permute(0, 3, 2, 1).contiguous()
        x_out2 = self.hc(x_perm2)
        x_out21 = x_out2.permute(0, 3, 2, 1).contiguous()

        if not self.no_spatial:
            x_out3 = self.hw(x)
            return (1 / 3) * (x_out11 + x_out21 + x_out3)
        else:
            return (1 / 2) * (x_out11 + x_out21)


class AttentionGate(nn.Module):
    """Triplet Attention 内部使用的注意力门控单元。"""

    def __init__(self, c1):
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, kernel_size=(1, 1))
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x1 = x
        x2 = self.conv(x)
        x2 = self.sigmoid(x2)
        return x1 * x2


class CoT(nn.Module):
    """Contextual Transformer (CoT).
    将静态卷积和动态注意力结合。
    """

    def __init__(self, c1, c2=None, kernel_size=3):
        super().__init__()
        if c2 is None:
            c2 = c1
        self.kernel_size = kernel_size
        self.key_embed = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        share_planes = 8
        factor = 2
        self.embed = nn.Sequential(
            nn.Conv2d(2 * c1, share_planes * factor, 1, bias=False),
            nn.BatchNorm2d(share_planes * factor),
            nn.ReLU(inplace=True),
            nn.Conv2d(share_planes * factor, kernel_size ** 2 * c1, 1, bias=False),
        )
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(c1, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
        )

    def forward(self, x):
        bs, c, h, w = x.size()
        k = self.key_embed(x)  # key embedding
        qk = torch.cat([x, k], dim=1)
        attn = self.embed(qk)
        attn = attn.view(bs, c, self.kernel_size ** 2, h, w)
        attn = torch.softmax(attn, dim=2)

        # unfold
        x_pad = nn.functional.pad(x, [self.kernel_size // 2] * 4)
        x_unfold = nn.functional.unfold(x_pad, self.kernel_size)
        x_unfold = x_unfold.view(bs, c, self.kernel_size ** 2, h, w)

        out = (attn * x_unfold).sum(dim=2)
        out = self.conv1x1(out)
        return out


class RepVGGBlock(nn.Module):
    """RepVGG Block.
    训练时使用多分支结构，推理时融合为单路结构。
    此处为简化版，仅实现训练时的多分支结构。
    """

    def __init__(self, c1, c2, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, padding_mode='zeros', deploy=False, use_se=False):
        super().__init__()
        self.deploy = deploy
        self.groups = groups
        self.in_channels = c1
        self.out_channels = c2

        assert kernel_size == 3
        assert padding == 1

        padding_11 = padding - kernel_size // 2

        self.nonlinearity = nn.ReLU()

        if deploy:
            self.rbr_reparam = nn.Conv2d(c1, c2, kernel_size, stride, padding, dilation, groups, bias=True, padding_mode=padding_mode)
        else:
            self.rbr_identity = nn.BatchNorm2d(c1) if c2 == c1 and stride == 1 else None
            self.rbr_dense = nn.Sequential(
                nn.Conv2d(c1, c2, kernel_size, stride, padding, dilation, groups, bias=False, padding_mode=padding_mode),
                nn.BatchNorm2d(c2),
            )
            self.rbr_1x1 = nn.Sequential(
                nn.Conv2d(c1, c2, 1, stride, padding_11, groups=groups, bias=False),
                nn.BatchNorm2d(c2),
            )

    def forward(self, x):
        if self.deploy:
            return self.nonlinearity(self.rbr_reparam(x))
        if self.rbr_identity is None:
            identity_out = 0
        else:
            identity_out = self.rbr_identity(x)
        return self.nonlinearity(self.rbr_dense(x) + self.rbr_1x1(x) + identity_out)


# ────────────────────────────────
# 2. 带注意力的 Bottleneck
# ────────────────────────────────

class Bottleneck_ECA(nn.Module):
    """带 ECA 注意力的 Bottleneck"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
        self.eca = ECA(c2)

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.eca(y)
        return x + y if self.add else y


class Bottleneck_SE(nn.Module):
    """带 SE 注意力的 Bottleneck"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
        self.se = SELayer(c2)

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.se(y)
        return x + y if self.add else y


class Bottleneck_CA(nn.Module):
    """带 CA 注意力的 Bottleneck"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
        self.ca = CA(c2)

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.ca(y)
        return x + y if self.add else y


class Bottleneck_SimAM(nn.Module):
    """带 SimAM 注意力的 Bottleneck"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
        self.simam = SimAM(c2)

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.simam(y)
        return x + y if self.add else y


class Bottleneck_GAM(nn.Module):
    """带 GAM 注意力的 Bottleneck"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
        self.gam = GAM(c2)

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.gam(y)
        return x + y if self.add else y


class Bottleneck_NAM(nn.Module):
    """带 NAM 注意力的 Bottleneck"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
        self.nam = NAM(c2)

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.nam(y)
        return x + y if self.add else y


class Bottleneck_SGE(nn.Module):
    """带 SGE 注意力的 Bottleneck"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
        self.sge = SGE(c2)

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.sge(y)
        return x + y if self.add else y


class Bottleneck_ShuffleAttention(nn.Module):
    """带 ShuffleAttention 的 Bottleneck"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
        self.sa = ShuffleAttention(c2)

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.sa(y)
        return x + y if self.add else y


class Bottleneck_TripletAttention(nn.Module):
    """带 TripletAttention 的 Bottleneck"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
        self.ta = TripletAttention(c2)

    def forward(self, x):
        y = self.cv2(self.cv1(x))
        y = self.ta(y)
        return x + y if self.add else y


class Bottleneck_CoT(nn.Module):
    """带 CoT 的 Bottleneck"""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        # CoT 替换第一个 Conv
        self.cot = CoT(c1, c_)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        y = self.cv2(self.cot(x))
        return x + y if self.add else y


# ────────────────────────────────
# 3. C2f + 注意力的组合模块
# ────────────────────────────────

class C2f_ECA(nn.Module):
    """C2f + ECA 注意力"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck_ECA(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C2f_SE(nn.Module):
    """C2f + SE 注意力"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck_SE(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C2f_CA(nn.Module):
    """C2f + CA 注意力"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck_CA(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C2f_SimAM(nn.Module):
    """C2f + SimAM 注意力"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck_SimAM(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C2f_GAM(nn.Module):
    """C2f + GAM 注意力"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck_GAM(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C2f_NAM(nn.Module):
    """C2f + NAM 注意力"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck_NAM(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C2f_SGE(nn.Module):
    """C2f + SGE 注意力"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck_SGE(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C2f_ShuffleAttention(nn.Module):
    """C2f + ShuffleAttention"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck_ShuffleAttention(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C2f_TripletAttention(nn.Module):
    """C2f + TripletAttention"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck_TripletAttention(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C2f_CoT(nn.Module):
    """C2f + CoT"""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck_CoT(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


# ────────────────────────────────
# 4. Ghost + 注意力的组合模块
# ────────────────────────────────

class C3Ghost_ECA(nn.Module):
    """C3Ghost + ECA"""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        from ultralytics.nn.modules import C3Ghost
        self.c3g = C3Ghost(c1, c2, n, shortcut, g, e)
        self.eca = ECA(c2)

    def forward(self, x):
        return self.eca(self.c3g(x))


class C3Ghost_SE(nn.Module):
    """C3Ghost + SE"""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        from ultralytics.nn.modules import C3Ghost
        self.c3g = C3Ghost(c1, c2, n, shortcut, g, e)
        self.se = SELayer(c2)

    def forward(self, x):
        return self.se(self.c3g(x))


# ────────────────────────────────
# 5. 注册表
# ────────────────────────────────

ALL_CUSTOM_MODULES = {
    # 独立注意力
    "ECA": ECA,
    "SELayer": SELayer,
    "CA": CA,
    "SimAM": SimAM,
    "GAM": GAM,
    "NAM": NAM,
    "SGE": SGE,
    "ShuffleAttention": ShuffleAttention,
    "TripletAttention": TripletAttention,
    "CoT": CoT,
    "RepVGGBlock": RepVGGBlock,
    # C2f 组合
    "C2f_ECA": C2f_ECA,
    "C2f_SE": C2f_SE,
    "C2f_CA": C2f_CA,
    "C2f_SimAM": C2f_SimAM,
    "C2f_GAM": C2f_GAM,
    "C2f_NAM": C2f_NAM,
    "C2f_SGE": C2f_SGE,
    "C2f_ShuffleAttention": C2f_ShuffleAttention,
    "C2f_TripletAttention": C2f_TripletAttention,
    "C2f_CoT": C2f_CoT,
    # Ghost 组合
    "C3Ghost_ECA": C3Ghost_ECA,
    "C3Ghost_SE": C3Ghost_SE,
    # YAML 中使用的别名
    "CoordAtt": CA,
    "GAM_Attention": GAM,
}


def _patch_parse_model():
    """通过修改 ultralytics parse_model 源码，将自定义 C2f_xxx 模块
    添加到 base_modules 和 repeat_modules 集合中，使通道解析和
    重复参数注入逻辑能够正确应用于这些模块。
    """
    import inspect
    import ultralytics.nn.tasks as tasks

    src = inspect.getsource(tasks.parse_model)
    lines = src.split("\n")
    new_lines = []
    in_base = False
    in_repeat = False
    base_done = False
    repeat_done = False

    for line in lines:
        new_lines.append(line)
        if "base_modules = frozenset(" in line:
            in_base = True
        if in_base and "A2C2f," in line and not base_done:
            for name, cls in ALL_CUSTOM_MODULES.items():
                if name.startswith("C2f_") or name.startswith("Bottleneck_"):
                    new_lines.append(" " * 12 + name + ",")
            base_done = True
        if in_base and "}" in line and base_done:
            in_base = False

        if "repeat_modules = frozenset(" in line:
            in_repeat = True
        if in_repeat and "A2C2f," in line and not repeat_done:
            for name, cls in ALL_CUSTOM_MODULES.items():
                if name.startswith("C2f_"):
                    new_lines.append(" " * 12 + name + ",")
            repeat_done = True
        if in_repeat and "}" in line and repeat_done:
            in_repeat = False

    new_src = "\n".join(new_lines)
    exec(new_src, tasks.__dict__)


def register_custom_modules():
    """将自定义模块注册到 ultralytics.nn.tasks 的 globals 中，
    并 patch parse_model 以支持 C2f_xxx 等组合模块的通道解析。
    同时注册 ultralytics.nn.modules 中缺失的模块（如 CBAM 等）。
    """
    import ultralytics.nn.tasks as tasks
    import ultralytics.nn.modules as modules

    # 1. 注册自定义模块
    for name, module_class in ALL_CUSTOM_MODULES.items():
        if name not in tasks.__dict__:
            tasks.__dict__[name] = module_class

    # 2. 注册 ultralytics 内置但不在 tasks.__dict__ 中的模块
    # （如 CBAM, ChannelAttention, SpatialAttention, TransformerBlock 等）
    for name in dir(modules):
        obj = getattr(modules, name)
        if isinstance(obj, type) and name not in tasks.__dict__:
            tasks.__dict__[name] = obj

    # 3. Patch parse_model 以扩展 base_modules / repeat_modules
    _patch_parse_model()

    return list(ALL_CUSTOM_MODULES.keys())
