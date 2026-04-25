import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    """深度可分离卷积（含扩张率）"""

    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size,
            padding=dilation, dilation=dilation, groups=in_channels
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class PreactResBlock(nn.Module):
    """预激活残差块（论文中的图3结构）"""

    def __init__(self, in_channels, out_channels, dilation=1):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU()
        self.conv1 = DepthwiseSeparableConv(in_channels, out_channels, dilation=dilation)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = DepthwiseSeparableConv(out_channels, out_channels, dilation=dilation)
        self.shortcut = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        residual = self.shortcut(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv1(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.conv2(x)
        return x + residual


class DeepRx(nn.Module):
    """严格按论文表I设计的网络"""

    def __init__(self, num_blocks=11, init_channels=64, num_modulation_bits=8):
        super().__init__()
        layers = []
        # 按论文中的扩张率配置：1, 2, 4, 1, 2, 4, ...
        dilations = [1, 2, 4] * (num_blocks // 3 + 1)
        dilations = dilations[:num_blocks]

        # 输入层：6通道（2*Nr +1，Nr=2）
        self.initial_conv = nn.Conv2d(5, init_channels, kernel_size=3, padding=1)

        # 残差块序列
        current_channels = init_channels
        for i, dilation in enumerate(dilations):
            layers.append(PreactResBlock(current_channels, 256 if i == 5 else current_channels, dilation))
            if i == 5:  # 中间层扩展通道数（论文表I）
                current_channels = 256

        # 后处理层
        self.blocks = nn.Sequential(*layers)
        self.final_conv = nn.Conv2d(current_channels, num_modulation_bits, kernel_size=1)

    def forward(self, x):
        x = self.initial_conv(x)  # (B, 64, 14, 12)
        x = self.blocks(x)  # (B, 256, 14, 12)
        x = self.final_conv(x)  # (B, 8, 14, 12)
        return x  # 输出每个符号的8位LLR（支持256-QAM）


def bit_masking(output, modulation_order):
    """按调制阶数掩码不需要的比特（论文图4b）"""
    mask = torch.ones_like(output)
    if modulation_order == 4:  # QPSK: 使用前2位
        mask[:, 2:, :, :] = 0
    elif modulation_order == 16:  # 16-QAM: 前4位
        mask[:, 4:, :, :] = 0
    return output * mask


# 示例初始化
model = DeepRx()
print(f"参数量：{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")  # 应输出约1.2M