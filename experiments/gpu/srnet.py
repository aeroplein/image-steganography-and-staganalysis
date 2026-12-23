"""SRNet (Boroumand, Chen, Fridrich 2019): a CNN built for steganalysis.

The first seven layers never pool, because pooling averages away the very weak
noise that embedding adds.
"""
import torch
from torch import nn


def _conv(i, o, stride=1, kernel=3):
    return nn.Sequential(
        nn.Conv2d(i, o, kernel, stride, kernel // 2, bias=False), nn.BatchNorm2d(o))


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(_conv(channels, channels), nn.ReLU(),
                                  _conv(channels, channels))

    def forward(self, x):
        return x + self.body(x)


class Down(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.body = nn.Sequential(_conv(i, o), nn.ReLU(), _conv(o, o),
                                  nn.AvgPool2d(3, 2, 1))
        self.skip = _conv(i, o, stride=2, kernel=1)

    def forward(self, x):
        return self.body(x) + self.skip(x)


class SRNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.noise = nn.Sequential(
            _conv(1, 64), nn.ReLU(), _conv(64, 16), nn.ReLU(),
            *[Residual(16) for _ in range(5)])
        self.reduce = nn.Sequential(
            Down(16, 16), Down(16, 64), Down(64, 128), Down(128, 256))
        self.last = nn.Sequential(_conv(256, 512), nn.ReLU(), _conv(512, 512))
        self.head = nn.Linear(512, 2)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        x = self.last(self.reduce(self.noise(x)))
        return self.head(torch.mean(x, dim=(2, 3)))
