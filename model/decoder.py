import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv2dReLU(nn.Sequential):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            padding=0,
            stride=1,
            use_batchnorm=True,
    ):
        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=not (use_batchnorm),
        )
        relu = nn.ReLU(inplace=True)

        bn = nn.BatchNorm2d(out_channels)

        super(Conv2dReLU, self).__init__(conv, bn, relu)


class DecoderBlock(nn.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            skip_channels=0,
            use_batchnorm=True,
    ):
        super().__init__()
        self.conv1 = Conv2dReLU(
            in_channels + skip_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        self.conv2 = Conv2dReLU(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        self.up = nn.UpsamplingBilinear2d(scale_factor=2)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class SegmentationHead(nn.Module):
    def __init__(self, in_features, out_classes, scale_factor=4, dropout=0.05):
        super(SegmentationHead, self).__init__()
        self.dropout = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()
        self.conv1x1 = nn.Conv2d(in_features, out_classes, kernel_size=1)
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=False)

    def forward(self, x):
        x = self.dropout(x)
        x = self.conv1x1(x)
        x = self.upsample(x)
        return x
class Decoder(nn.Module):
    def __init__(
            self,
            encoder_dims=(64, 128, 320, 512),
            decoder_dims=(512, 256, 128, 64),
            num_classes=3,
            seg_dropout=0.05,
    ):
        super(Decoder, self).__init__()
        self.encoder_dims = list(encoder_dims)
        self.dims = list(reversed(self.encoder_dims))
        self.decoder_dims = tuple(decoder_dims)
        if len(self.decoder_dims) != 4:
            raise ValueError(f"decoder_dims must contain 4 values, got {self.decoder_dims}")

        self.conv_more = Conv2dReLU(
            self.dims[0],
            self.dims[0],
            kernel_size=3,
            padding=1,
            use_batchnorm=True,
        )
        self.blocks = nn.ModuleList()
        for i in range(4):
            if i == 0:
                layer = DecoderBlock(
                    in_channels=self.dims[i],
                    out_channels=self.decoder_dims[i],
                    skip_channels=self.dims[i + 1],
                )
            elif i < 3:
                layer = DecoderBlock(
                    in_channels=self.decoder_dims[i - 1],
                    out_channels=self.decoder_dims[i],
                    skip_channels=self.dims[i + 1],
                )
            else:
                layer = DecoderBlock(
                    in_channels=self.decoder_dims[i - 1],
                    out_channels=self.decoder_dims[i],
                    skip_channels=0,
                )
            self.blocks.append(layer)
        self.seghead = SegmentationHead(
            self.decoder_dims[-1],
            num_classes,
            scale_factor=1,
            dropout=seg_dropout,
        )

    def forward(self, outs):
        outs[-1] = self.conv_more(outs[-1])
        out = self.blocks[0](outs[-1], outs[-2])
        out = self.blocks[1](out, outs[-3])
        out = self.blocks[2](out, outs[-4])
        out = self.blocks[3](out)
        out = self.seghead(out)
        return out

