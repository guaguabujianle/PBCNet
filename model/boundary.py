import torch
import torch.nn as nn


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, dilation=1):
        super(ConvBNReLU, self).__init__()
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
        super(DilatedConv, self).__init__()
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
        super(GlobalContextGate, self).__init__()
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


class ShapeContextBlock(nn.Module):
    def __init__(self, dim, dilation_rates=(1, 2, 4, 6), bottleneck_ratio=0.5):
        super(ShapeContextBlock, self).__init__()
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


class Block(nn.Module):
    def __init__(self, dim, depth=1, dilation_rates=(1, 2, 4, 6), bottleneck_ratio=0.5):
        super(Block, self).__init__()
        self.layers = nn.ModuleList([
            ShapeContextBlock(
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


class Boundary(nn.Module):
    def __init__(
            self,
            dims=(96, 192, 384, 768),
            num_classes=3,
            block_depth=1,
            dilation_rates=(1, 2, 4, 6),
            bottleneck_ratio=0.5,
            head_ratio=0.25,
    ):
        super(Boundary, self).__init__()
        self.blocks = nn.ModuleList([
            Block(
                dim,
                depth=block_depth,
                dilation_rates=dilation_rates,
                bottleneck_ratio=bottleneck_ratio,
            )
            for dim in dims
        ])
        self.heads = nn.ModuleList([
            BoundaryHead(dim, out_channels=num_classes, head_ratio=head_ratio)
            for dim in dims
        ])

    def forward_stage(self, x, stage_idx):
        boundary_context = self.blocks[stage_idx](x)
        boundary_feature, boundary_map = self.heads[stage_idx](boundary_context)
        return boundary_feature, boundary_map

    def forward(self, outs):
        boundary_features = []
        boundary_maps = []
        for i, x in enumerate(outs):
            boundary_feature, boundary_map = self.forward_stage(x, i)
            boundary_features.append(boundary_feature)
            boundary_maps.append(boundary_map)
        return boundary_features, boundary_maps


def cal_flops(x, model):
    from thop import profile
    flops, params = profile(model, (x,))
    print('model parameters: ', params / 1e6, 'M')
    print(f"total flops : {flops / 1e9}", 'G')


if __name__ == "__main__":
    x = torch.randn(1, 96, 64, 64)
    model = Boundary(dims=(96, 192, 384, 768))
    boundary_feature, boundary_map = model.forward_stage(x, 0)
    cal_flops(x, model.blocks[0])
    print(boundary_feature.shape, boundary_map.shape)
