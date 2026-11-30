import torch
import torch.nn as nn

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
    # Sanity check: batch of 4 grids, 3 channels (x, y, Re), 64x64 resolution
    dummy_grid = torch.randn(4, 3, 64, 64)
    layer = SpectralConv2d(in_channels=3, out_channels=32, modes1=12, modes2=12)
    out = layer(dummy_grid)
    print("Input shape :", dummy_grid.shape)
    print("Output shape:", out.shape)