import torch
from torch import nn
from einops import rearrange

class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)  # Depthwise Conv
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)  # Pointwise/Linear
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = rearrange(x, 'b c h w -> b h w c')  # For LayerNorm
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        x = rearrange(x, 'b h w c -> b c h w')  # Back to NCHW
        return x + residual

class ConvNeXtBackbone(nn.Module):
    def __init__(self, in_channels=3, out_channels=256, depth=4, dim=96):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dim, kernel_size=4, stride=4),  # Downsample
            nn.BatchNorm2d(dim)
        )
        self.blocks = nn.Sequential(*[ConvNeXtBlock(dim) for _ in range(depth)])
        self.out_proj = nn.Conv2d(dim, out_channels, kernel_size=1)  # Final projection

    def forward(self, x):
        x = self.stem(x)
        x = self.blocks(x)
        x = self.out_proj(x)
        return x

class TransformerEncoder(nn.Module):
    def __init__(self, dim, depth=2, heads=4):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, HW, C]
        x = self.encoder(x)
        x = x.transpose(1, 2).reshape(b, c, h, w)
        return x
