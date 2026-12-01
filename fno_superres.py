import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from fno import FNO2d

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_grid(re_values, res):
    x = np.linspace(-0.5, 1.0, res)
    y = np.linspace(-0.5, 1.5, res)
    X, Y = np.meshgrid(x, y, indexing="ij")
    inputs, targets = [], []
    for Re in re_values:
        lam = 0.5 * Re - np.sqrt(0.25 * Re**2 + 4.0 * np.pi**2)
        u = 1.0 - np.exp(lam * X) * np.cos(2.0 * np.pi * Y)
        v = (lam / (2.0 * np.pi)) * np.exp(lam * X) * np.sin(2.0 * np.pi * Y)
        p = 0.5 * (1.0 - np.exp(2.0 * lam * X))
        inputs.append(np.stack([X, Y, np.full_like(X, Re / 100.0)], axis=0))
        targets.append(np.stack([u, v, p], axis=0))
    return (
        torch.tensor(np.array(inputs), dtype=torch.float32, device=device),
        torch.tensor(np.array(targets), dtype=torch.float32, device=device),
    )

# Load weights trained ONLY on 32x32 grids
model = FNO2d(modes1=12, modes2=12, width=32).to(device)
model.load_state_dict(torch.load("fno_kovasznay.pt", map_location=device, weights_only=True))
model.eval()

re_eval = np.linspace(15.0, 95.0, 10)
criterion = nn.MSELoss()
resolutions = [32, 64, 128]
preds_for_plot = {}

for res in resolutions:
    X_g, y_g = make_grid(re_eval, res)
    t0 = time.perf_counter()
    with torch.no_grad():
        pred = model(X_g)
    dt_ms = (time.perf_counter() - t0) * 1000
    mse = criterion(pred, y_g).item()
    print(f"Resolution {res:3d}x{res:<3d} | Zero-Shot MSE: {mse:.6f} | Inference (10 fields): {dt_ms:.2f} ms")
    preds_for_plot[res] = (y_g[5, 0].cpu().numpy(), pred[5, 0].cpu().numpy())  # Re ~ 59.4

# Plot zero-shot predictions across 32x32, 64x64, and 128x128
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, res in zip(axes, resolutions):
    _, u_pred = preds_for_plot[res]
    im = ax.imshow(u_pred.T, origin="lower", extent=[-0.5, 1.0, -0.5, 1.5], aspect="auto", cmap="viridis")
    ax.set_title(f"Zero-Shot FNO2d ({res}x{res})")
    ax.set_xlabel("x")
    plt.colorbar(im, ax=ax)
axes[0].set_ylabel("y")
plt.tight_layout()
plt.savefig("fno_superres.png", dpi=150)
print("Saved fno_superres.png")