"""Small U-Net for pixel-wise LST regression."""
import torch
import torch.nn as nn


def _block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int = 1, base_channels: int = 32, depth: int = 3):
        super().__init__()
        chs = [base_channels * 2**i for i in range(depth + 1)]
        self.enc = nn.ModuleList()
        prev = in_channels
        for c in chs[:-1]:
            self.enc.append(_block(prev, c))
            prev = c
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = _block(chs[-2], chs[-1])
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for c_in, c_out in zip(reversed(chs[1:]), reversed(chs[:-1])):
            self.up.append(nn.ConvTranspose2d(c_in, c_out, 2, stride=2))
            self.dec.append(_block(c_out * 2, c_out))
        self.head = nn.Conv2d(chs[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.enc:
            x = block(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            x = dec(torch.cat([x, skip], dim=1))
        return self.head(x)