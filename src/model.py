"""Згорткова мережа, яка будується з архітектури, знайденої пошуком."""
import torch
import torch.nn.functional as F

from .resources import se_hidden
from .search_space import Architecture


def conv_bn_act(in_channels, out_channels, kernel, stride=1, groups=1, act="relu"):
    """Згортка -> партійна нормалізація -> активація (як у ЛР-3)."""
    layers = [
        torch.nn.Conv2d(in_channels, out_channels, kernel, stride, padding=kernel // 2, groups=groups, bias=False),
        torch.nn.BatchNorm2d(out_channels),
    ]
    if act == "relu":
        layers.append(torch.nn.ReLU(inplace=True))
    elif act == "relu6":
        layers.append(torch.nn.ReLU6(inplace=True))
    return torch.nn.Sequential(*layers)


class SEBlock(torch.nn.Module):
    """Squeeze-and-Excitation: зважує канали за їх важливістю."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = se_hidden(channels)
        self.fc1 = torch.nn.Conv2d(channels, hidden, 1)
        self.fc2 = torch.nn.Conv2d(hidden, channels, 1)

    def forward(self, x):
        s = x.mean((2, 3), keepdim=True)          # squeeze: середнє по кожному каналу
        s = F.relu(self.fc1(s))
        return x * torch.sigmoid(self.fc2(s))     # excitation: множимо канали на ваги


class ResidualBlock(torch.nn.Module):
    """Блок зі skip-з'єднанням, якщо розміри входу і виходу збігаються."""

    def __init__(self, layers: list, use_residual: bool):
        super().__init__()
        self.body = torch.nn.Sequential(*layers)
        self.residual = use_residual

    def forward(self, x):
        out = self.body(x)
        return x + out if self.residual else out


class ConvBlock(ResidualBlock):
    """Звичайна згортка k x k."""

    def __init__(self, in_channels, out_channels, kernel, stride, expansion=1, se=False):
        layers = [conv_bn_act(in_channels, out_channels, kernel, stride)]
        if se:
            layers.append(SEBlock(out_channels))
        super().__init__(layers, stride == 1 and in_channels == out_channels)


class DSConvBlock(ResidualBlock):
    """Depthwise-separable згортка (MobileNetV1): depthwise k x k + pointwise 1 x 1."""

    def __init__(self, in_channels, out_channels, kernel, stride, expansion=1, se=False):
        layers = [
            conv_bn_act(in_channels, in_channels, kernel, stride, groups=in_channels),
            conv_bn_act(in_channels, out_channels, 1),
        ]
        if se:
            layers.append(SEBlock(out_channels))
        super().__init__(layers, stride == 1 and in_channels == out_channels)


class MBConvBlock(ResidualBlock):
    """Інвертований залишковий блок (MobileNetV2): розширення 1x1 -> depthwise k x k -> проекція 1x1."""

    def __init__(self, in_channels, out_channels, kernel, stride, expansion=6, se=False):
        hidden = in_channels * expansion
        layers = []
        if expansion != 1:
            layers.append(conv_bn_act(in_channels, hidden, 1, act="relu6"))
        layers.append(conv_bn_act(hidden, hidden, kernel, stride, groups=hidden, act="relu6"))
        if se:
            layers.append(SEBlock(hidden))
        layers.append(conv_bn_act(hidden, out_channels, 1, act=None))
        super().__init__(layers, stride == 1 and in_channels == out_channels)


BLOCKS = {"conv": ConvBlock, "dsconv": DSConvBlock, "mbconv": MBConvBlock}


class SearchedCNN(torch.nn.Module):
    """stem -> стадії з блоків -> global average pooling -> dropout -> linear."""

    def __init__(self, arch: Architecture):
        super().__init__()
        self.arch = arch
        layers = [conv_bn_act(arch.in_channels, arch.stem_channels, 3, stride=2)]   # 64x64 -> 32x32
        channels = arch.stem_channels
        for i, stage in enumerate(arch.stages):
            for b in range(stage.n_blocks):
                stride = 2 if (i > 0 and b == 0) else 1     # кожна стадія, крім першої, зменшує розмір вдвічі
                block = BLOCKS[stage.block]
                layers.append(block(channels, stage.channels, stage.kernel, stride, stage.expansion, stage.se))
                channels = stage.channels
        self.features = torch.nn.Sequential(*layers)
        self.dropout = torch.nn.Dropout(arch.dropout)
        self.head = torch.nn.Linear(channels, arch.num_classes)

        for m in self.modules():
            if isinstance(m, torch.nn.Conv2d):
                torch.nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = x.mean((2, 3))                 # global average pooling
        return self.head(self.dropout(x))  # логіти


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())
