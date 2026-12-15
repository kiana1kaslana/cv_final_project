"""U-Net family; no torchvision weights, model hub calls or pretrained loading."""
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Sequential):
    def __init__(self, cin, cout, dilation=1):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False),
            nn.GroupNorm(min(8, cout), cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, cout), cout), nn.ReLU(inplace=True),
        )


class MultiScaleContext(nn.Module):
    """Parallel dilated features with a residual projection (ASPP-inspired)."""
    def __init__(self, channels):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv2d(channels, channels // 4, 3, padding=d,
                                   dilation=d, bias=False),
                          nn.GroupNorm(8, channels // 4), nn.ReLU(inplace=True))
            for d in (1, 2, 4, 8)
        ])
        self.fuse = nn.Conv2d(channels, channels, 1, bias=False)

    def forward(self, x):
        return x + self.fuse(torch.cat([branch(x) for branch in self.branches], dim=1))


class ScratchUNet(nn.Module):
    def __init__(self, width=32, context=False, boundary=False):
        super().__init__()
        if width < 8 or width % 8:
            raise ValueError("width must be a positive multiple of 8")
        widths = [width * 2 ** i for i in range(5)]
        self.encoders = nn.ModuleList([Block(3, widths[0])] +
                                     [Block(a, b) for a, b in zip(widths, widths[1:])])
        self.context = MultiScaleContext(widths[-1]) if context else nn.Identity()
        self.decoders = nn.ModuleList([Block(widths[i] + widths[i-1], widths[i-1])
                                      for i in range(4, 0, -1)])
        self.classifier = nn.Conv2d(width, 4, 1)
        self.boundary_head = nn.Conv2d(width, 1, 1) if boundary else None
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        skips = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(F.max_pool2d(x, 2) if i else x)
            skips.append(x)
        x = self.context(x)
        for decoder, skip in zip(self.decoders, reversed(skips[:-1])):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))
        return {"logits": self.classifier(x),
                "boundary": self.boundary_head(x) if self.boundary_head else None}


def build_model(config):
    if config.get("pretrained", False):
        raise ValueError("Course requirement: pretrained weights are forbidden")
    return ScratchUNet(width=int(config.get("width", 32)),
                       context=bool(config.get("context", False)),
                       boundary=bool(config.get("boundary", False)))
