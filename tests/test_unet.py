import torch

from lst_downscale.models import UNet


def test_unet_output_shape():
    model = UNet(in_channels=9, out_channels=1, base_channels=8, depth=3)
    out = model(torch.randn(2, 9, 64, 64))
    assert out.shape == (2, 1, 64, 64)