import torch
import torch.nn as nn
import torch.nn.functional as F

class FNO2d(nn.Module):
    def __init__(self, modes1=12, modes2=12, width=32, in_channels=3, out_channels=3):
        super().__init__()
        self.width = width
        # 1. Lifting layer: (x, y, Re) -> hidden width
        self.fc0 = nn.Linear(in_channels, width)

        # 2. Four Fourier layers + local 1x1 bypass convolutions
        self.convs = nn.ModuleList([SpectralConv2d(width, width, modes1, modes2) for _ in range(4)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, kernel_size=1) for _ in range(4)])

        # 3. Projection layer: hidden width -> (u, v, p)
        self.fc1 = nn.Linear(width, 64)
        self.fc2 = nn.Linear(64, out_channels)

    def forward(self, x):
        # x shape: (B, in_channels, H, W)
        x = x.permute(0, 2, 3, 1)       # -> (B, H, W, C) for Linear
        x = self.fc0(x)
        x = x.permute(0, 3, 1, 2)       # -> (B, width, H, W) for SpectralConv2d

        for conv, w in zip(self.convs, self.ws):
            x = F.gelu(conv(x) + w(x))

        x = x.permute(0, 2, 3, 1)       # -> (B, H, W, width)
        x = F.gelu(self.fc1(x))
        x = self.fc2(x)
        return x.permute(0, 3, 1, 2)    # -> (B, out_channels, H, W)

class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1  # Number of Fourier modes to keep along x
        self.modes2 = modes2  # Number of Fourier modes to keep along y

        scale = 1.0 / (in_channels * out_channels)
        self.weights1 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
        )

    def compl_mul2d(self, x, weights):
        # (batch, in_c, x, y), (in_c, out_c, x, y) -> (batch, out_c, x, y)
        return torch.einsum("bixy,ioxy->boxy", x, weights)

    def forward(self, x):
        B, C, H, W = x.shape
        # 1. Transform spatial field to 2D frequency space
        x_ft = torch.fft.rfft2(x)

        # 2. Multiply only the lowest Fourier modes (acts as a learned global filter)
        out_ft = torch.zeros(B, self.out_channels, H, W // 2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, :self.modes1, :self.modes2], self.weights1
        )
        out_ft[:, :, -self.modes1:, :self.modes2] = self.compl_mul2d(
            x_ft[:, :, -self.modes1:, :self.modes2], self.weights2
        )

        # 3. Transform back to physical space
        return torch.fft.irfft2(out_ft, s=(H, W))

if __name__ == "__main__":
    # Sanity check: batch of 4 grids, 3 channels (x, y, Re), 32x32 resolution
    dummy_grid = torch.randn(4, 3, 32, 32)
    layer = SpectralConv2d(in_channels=3, out_channels=32, modes1=12, modes2=12)
    out = layer(dummy_grid)
    print("Input shape :", dummy_grid.shape)
    print("Output shape:", out.shape)