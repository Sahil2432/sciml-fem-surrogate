import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from model import CFDSurrogateMLP

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)

# 1. Load unstructured FEM nodal dataset
df = pd.read_csv("Data/fem_plate_hole.csv").dropna()
X_raw = df[["x", "y"]].values.astype(np.float32)
y_raw = df[["u_x", "u_y", "von_mises_MPa"]].values.astype(np.float32)

# Z-score normalization
X_mean, X_std = X_raw.mean(axis=0), X_raw.std(axis=0)
y_mean, y_std = y_raw.mean(axis=0), y_raw.std(axis=0)

X_norm = torch.tensor((X_raw - X_mean) / X_std, device=device)
y_norm = torch.tensor((y_raw - y_mean) / y_std, device=device)

# 80/20 train/validation split
idx = torch.randperm(len(X_norm))
n_train = int(0.8 * len(X_norm))
tr_idx, val_idx = idx[:n_train], idx[n_train:]

# 2. Train surrogate (Adam + L-BFGS)
model = CFDSurrogateMLP().to(device)
criterion = nn.MSELoss()

opt_adam = torch.optim.Adam(model.parameters(), lr=3e-3)
for epoch in range(1, 601):
    model.train()
    opt_adam.zero_grad()
    loss = criterion(model(X_norm[tr_idx]), y_norm[tr_idx])
    loss.backward()
    opt_adam.step()

opt_lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=300, line_search_fn="strong_wolfe")
def closure():
    opt_lbfgs.zero_grad()
    loss = criterion(model(X_norm[tr_idx]), y_norm[tr_idx])
    loss.backward()
    return loss
opt_lbfgs.step(closure)

# 3. Evaluate on full unstructured mesh & benchmark latency
model.eval()
t0 = time.perf_counter()
with torch.no_grad():
    pred_norm = model(X_norm)
dt_ms = (time.perf_counter() - t0) * 1000.0

pred_phys = pred_norm.cpu().numpy() * y_std + y_mean
val_mse = np.mean((pred_phys[val_idx.cpu()] - y_raw[val_idx.cpu()]) ** 2)
vm_true, vm_pred = y_raw[:, 2], pred_phys[:, 2]
vm_err = np.abs(vm_pred - vm_true)

print(f"Validation MSE (physical): {val_mse:.4f}")
print(f"Peak von Mises | FEM: {vm_true.max():.2f} MPa | Surrogate: {vm_pred.max():.2f} MPa")
print(f"Full-mesh inference ({len(X_raw)} nodes): {dt_ms:.2f} ms")

torch.save(
    {"state_dict": model.state_dict(), "X_mean": X_mean, "X_std": X_std, "y_mean": y_mean, "y_std": y_std},
    "fem_surrogate.pt",
)

# 4. Plot Ground Truth vs Surrogate vs Absolute Error (masking the circular hole)
triang = mtri.Triangulation(X_raw[:, 0], X_raw[:, 1])
tri_cx = X_raw[triang.triangles, 0].mean(axis=1)
tri_cy = X_raw[triang.triangles, 1].mean(axis=1)
triang.set_mask((tri_cx**2 + tri_cy**2) < 0.5**2)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, data, title, cmap in zip(
    axes,
    [vm_true, vm_pred, vm_err],
    ["FEM Ground Truth (MPa)", "PyTorch Surrogate (MPa)", "Absolute Error (MPa)"],
    ["jet", "jet", "inferno"],
):
    tcf = ax.tricontourf(triang, data, levels=30, cmap=cmap)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("x (m)")
    plt.colorbar(tcf, ax=ax)
axes[0].set_ylabel("y (m)")
plt.tight_layout()
plt.savefig("fem_surrogate_comparison.png", dpi=150)
print("Saved fem_surrogate.pt and fem_surrogate_comparison.png")