import torch
import torch.nn as nn

from model.afsm import AFSM


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class DilatedConv(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(
                dim,
                dim,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                groups=dim,
                bias=False,
            ),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class GlobalContextGate(nn.Module):
    def __init__(self, dim, reduction=16):
        super().__init__()
        hidden = max(dim // reduction, 1)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, dim, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.net(x)


class BoundaryContextBlock(nn.Module):
    def __init__(self, dim, dilation_rates=(1, 2, 4, 6), bottleneck_ratio=0.5):
        super().__init__()
        hidden_dim = max(int(dim * bottleneck_ratio), 16)
        self.reduce = ConvBNReLU(dim, hidden_dim, kernel_size=1, padding=0)
        self.local_detail = nn.Sequential(
            ConvBNReLU(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            ConvBNReLU(hidden_dim, hidden_dim, kernel_size=3, padding=1),
        )
        self.context_branches = nn.ModuleList([
            DilatedConv(hidden_dim, dilation=rate)
            for rate in dilation_rates
        ])
        self.context_fuse = ConvBNReLU(
            hidden_dim * len(dilation_rates), hidden_dim, kernel_size=1, padding=0
        )
        self.global_gate = GlobalContextGate(hidden_dim)
        self.fuse = nn.Sequential(
            ConvBNReLU(hidden_dim * 2, hidden_dim, kernel_size=1, padding=0),
            ConvBNReLU(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.Conv2d(hidden_dim, dim, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(dim),
        )

    def forward(self, x):
        reduced = self.reduce(x)
        local_feature = self.local_detail(reduced)
        context_feature = torch.cat(
            [branch(reduced) for branch in self.context_branches],
            dim=1,
        )
        context_feature = self.context_fuse(context_feature)
        context_feature = self.global_gate(context_feature)
        boundary_feature = self.fuse(torch.cat([local_feature, context_feature], dim=1))
        return x + boundary_feature


class BoundaryContextStack(nn.Module):
    def __init__(self, dim, depth=1, dilation_rates=(1, 2, 4, 6), bottleneck_ratio=0.5):
        super().__init__()
        self.layers = nn.ModuleList([
            BoundaryContextBlock(
                dim,
                dilation_rates=dilation_rates,
                bottleneck_ratio=bottleneck_ratio,
            )
            for _ in range(depth)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class BoundaryHead(nn.Module):
    def __init__(self, dim, out_channels=3, head_ratio=0.25):
        super().__init__()
        hidden_dim = max(int(dim * head_ratio), 16)
        self.texture = nn.Sequential(
            ConvBNReLU(dim, hidden_dim, kernel_size=3, padding=1),
            ConvBNReLU(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.Conv2d(hidden_dim, dim, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )
        self.pred = nn.Sequential(
            ConvBNReLU(dim, hidden_dim, kernel_size=3, padding=1),
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        boundary_feature = self.texture(x)
        boundary_map = self.pred(boundary_feature)
        return boundary_feature, boundary_map


class TokenBoundaryFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fusion = nn.Sequential(
            nn.Conv2d(dim * 2, dim, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, token_feature, boundary_feature):
        delta = self.fusion(torch.cat([token_feature, boundary_feature], dim=1))
        return token_feature + delta


class Token_Mixer(nn.Module):
    def __init__(
        self,
        in_channel,
        enable_boundary=False,
        num_classes=3,
        boundary_block_depth=1,
        boundary_dilation_rates=(1, 2, 4, 6),
        boundary_bottleneck_ratio=0.5,
        boundary_head_ratio=0.25,
    ):
        super().__init__()
        self.in_channel = in_channel
        self.enable_boundary = enable_boundary
        self.afsm = AFSM(in_channel)
        self.boundary_feature = None
        self.boundary_map = None

        if enable_boundary:
            self.boundary_context = BoundaryContextStack(
                in_channel,
                depth=boundary_block_depth,
                dilation_rates=boundary_dilation_rates,
                bottleneck_ratio=boundary_bottleneck_ratio,
            )
            self.boundary_head = BoundaryHead(
                in_channel,
                out_channels=num_classes,
                head_ratio=boundary_head_ratio,
            )
            self.boundary_fuse = TokenBoundaryFusion(in_channel)
        else:
            self.boundary_context = None
            self.boundary_head = None
            self.boundary_fuse = None

    def forward(self, x):
        token_feature = self.afsm(x)
        self.boundary_feature = None
        self.boundary_map = None
        if not self.enable_boundary:
            return token_feature

        boundary_context = self.boundary_context(x)
        self.boundary_feature, self.boundary_map = self.boundary_head(boundary_context)
        return self.boundary_fuse(token_feature, self.boundary_feature)

    def get_boundary_outputs(self):
        if self.boundary_feature is None or self.boundary_map is None:
            return None
        return self.boundary_feature, self.boundary_map
