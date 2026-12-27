"""Paper 3 (Gavas et al., VISAPP 2024) U-Net: degraded print -> enhanced print, plus its encoder.

``depth`` counts resolution levels: depth 5 = 4 down-sampling steps and a bottleneck, so a
256x256 input gives a (base * 16) x 16 x 16 bottleneck.
"""
import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, c_in: int, c_out: int):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        )


class UNetEncoder(nn.Module):
    def __init__(self, depth: int = 5, base: int = 32, in_ch: int = 1):
        super().__init__()
        self.channels = [base * 2 ** i for i in range(depth)]
        self.blocks = nn.ModuleList()
        c = in_ch
        for ch in self.channels:
            self.blocks.append(ConvBlock(c, ch))
            c = ch
        self.pool = nn.MaxPool2d(2)

    @property
    def out_dim(self) -> int:
        return self.channels[-1]

    def forward(self, x, return_skips: bool = False):
        skips = []
        for i, block in enumerate(self.blocks):
            if i:
                x = self.pool(x)
            x = block(x)
            skips.append(x)
        return (x, skips[:-1]) if return_skips else x


class UNet(nn.Module):
    def __init__(self, depth: int = 5, base: int = 32, in_ch: int = 1, out_ch: int = 1):
        super().__init__()
        self.encoder = UNetEncoder(depth, base, in_ch)
        chs = self.encoder.channels
        self.ups, self.dec = nn.ModuleList(), nn.ModuleList()
        for c_hi, c_lo in zip(chs[::-1][:-1], chs[::-1][1:]):
            self.ups.append(nn.ConvTranspose2d(c_hi, c_lo, 2, stride=2))
            self.dec.append(ConvBlock(2 * c_lo, c_lo))
        self.out = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, x):
        x, skips = self.encoder(x, return_skips=True)
        for up, dec, skip in zip(self.ups, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return torch.sigmoid(self.out(x))


class FrozenEncoder(nn.Module):
    """Pretrained U-Net encoder -> global-average-pooled bottleneck vector (frozen, eval mode)."""

    def __init__(self, encoder: UNetEncoder):
        super().__init__()
        self.encoder = encoder
        self.dim = encoder.out_dim
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        return self.encoder(x).mean(dim=(2, 3))

    @classmethod
    def from_checkpoint(cls, path, depth: int, base: int) -> "FrozenEncoder":
        unet = UNet(depth, base)
        unet.load_state_dict(torch.load(path, map_location="cpu"))
        return cls(unet.encoder)
