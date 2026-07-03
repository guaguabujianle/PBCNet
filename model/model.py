import torch
import torch.nn as nn

from .decoder import Decoder
from .poolformer import poolformer_s12, poolformer_s24


class PBCNet(nn.Module):
    def __init__(
            self,
            num_classes=3,
            backbone_name="poolformer_s12",
            pretrained=True,
            in_stride=2,
            in_pad=3,
            drop_path_rate=0.1,
            boundary_block_depth=1,
            boundary_dilation_rates=(1, 2, 4, 6),
            boundary_bottleneck_ratio=0.5,
            boundary_head_ratio=0.25,
            decoder_dims=(512, 256, 128, 64),
            seg_dropout=0.05,
    ):
        super(PBCNet, self).__init__()

        self.num_classes = num_classes
        self.backbone_name = backbone_name
        self.pretrained = pretrained
        self.in_stride = in_stride
        self.in_pad = in_pad
        self.drop_path_rate = drop_path_rate
        self.boundary_block_depth = boundary_block_depth
        self.boundary_dilation_rates = tuple(boundary_dilation_rates)
        self.boundary_bottleneck_ratio = boundary_bottleneck_ratio
        self.boundary_head_ratio = boundary_head_ratio
        self.decoder_dims = tuple(decoder_dims)
        self.seg_dropout = seg_dropout

        backbone_builders = {
            "poolformer_s12": poolformer_s12,
            "poolformer_s24": poolformer_s24,
        }
        if backbone_name not in backbone_builders:
            raise ValueError(
                f"Unsupported backbone_name={backbone_name!r}. "
                f"Available: {tuple(backbone_builders)}"
            )

        self.backbone = backbone_builders[backbone_name](
            pretrained=pretrained,
            in_stride=in_stride,
            in_pad=in_pad,
            drop_path_rate=drop_path_rate,
            num_classes=num_classes,
            enable_boundary=True,
            boundary_block_depth=boundary_block_depth,
            boundary_dilation_rates=self.boundary_dilation_rates,
            boundary_bottleneck_ratio=boundary_bottleneck_ratio,
            boundary_head_ratio=boundary_head_ratio,
        )
        self.encoder_dims = list(self.backbone.embed_dims)
        self.decoder = Decoder(
            self.encoder_dims,
            decoder_dims=self.decoder_dims,
            num_classes=num_classes,
            seg_dropout=seg_dropout,
        )
        self.shape_preds = None
        self.boundary_maps = None

    def forward(self, x):
        x = self.backbone.forward_embeddings(x)
        outs = []
        for idx, block in enumerate(self.backbone.network):
            x = block(x)
            if idx in self.backbone.out_indices:
                norm_layer = getattr(self.backbone, f"norm{idx}")
                x = norm_layer(x)
                outs.append(x)

        aux_outputs = self.backbone.get_boundary_outputs()
        self.boundary_maps = aux_outputs
        self.shape_preds = None
        return self.decoder(outs)


def cal_flops(x, model):
    from thop import profile

    flops, params = profile(model, (x,))
    print("model parameters: ", params / 1e6, "M")
    print(f"total flops : {flops / 1e9}", "G")


if __name__ == "__main__":
    x = torch.randn((2, 3, 256, 256))
    model = PBCNet(pretrained=False)
    out = model(x)
    print(out.shape)
