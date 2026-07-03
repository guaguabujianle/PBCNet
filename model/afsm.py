import torch
import torch.nn as nn
import torch.nn.functional as F


class LowFreqAtt(nn.Module):
    def __init__(self, channels, reduction=16):
        super(LowFreqAtt, self).__init__()
        hidden = max(channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        weights = self.fc(self.avg_pool(x))
        return x * weights


class HighFreqAtt(nn.Module):
    def __init__(self, channels):
        super(HighFreqAtt, self).__init__()
        self.conv_standard = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, bias=False
        )
        self.conv_dilated = nn.Conv2d(
            channels, channels, kernel_size=3, padding=2, dilation=2, bias=False
        )

    def forward(self, x):
        return self.conv_standard(x) + self.conv_dilated(x)


class AFSM(nn.Module):
    def __init__(self, channels, reduction=16, low_kernel_size=3):
        super(AFSM, self).__init__()
        if low_kernel_size % 2 == 0:
            raise ValueError("low_kernel_size must be odd to preserve spatial alignment.")

        self.low_kernel_size = low_kernel_size
        self.att_low = LowFreqAtt(channels, reduction=reduction)
        self.att_high = HighFreqAtt(channels)
        self.conv_out = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)

    def low_pass(self, x):
        padding = self.low_kernel_size // 2
        return F.avg_pool2d(
            x,
            kernel_size=self.low_kernel_size,
            stride=1,
            padding=padding,
            count_include_pad=False,
        )

    def forward(self, x):
        low_ref = self.low_pass(x)
        high_ref = x - low_ref

        low_freq = self.att_low(low_ref)
        high_freq = self.att_high(high_ref)

        fused = low_freq + high_freq
        return self.conv_out(fused)
