import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from dataset import CFDDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class CFDSurrogateMLP(nn.Module):
    def __init__(self, in_dim=2, hidden_dim=64, out_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        return self.net(x)

def compute_continuity_residual(model, X, x_std, y_std, u_std, v_std):
    X = X.clone().detach().requires_grad_(True)
    preds = model(X)
    u_norm, v_norm = preds[:, 0:1], preds[:, 1:2]

    grad_u = torch.autograd.grad(u_norm, X, grad_outputs=torch.ones_like(u_norm), retain_graph=True)[0]
    grad_v = torch.autograd.grad(v_norm, X, grad_outputs=torch.ones_like(v_norm), create_graph=False)[0]

    du_dx = (u_std / x_std) * grad_u[:, 0:1]
    dv_dy = (v_std / y_std) * grad_v[:, 1:2]
    return torch.mean((du_dx + dv_dy) ** 2).item()

# 1. Load dataset & models
ds = CFDDataset("Data/aerofoil_cfd.csv", ["x", "y"], ["u", "v", "p"])
X_all, y_all = ds.X.to(device), ds.y.to(device)
x_std, y_std = float(ds.X_std[0]), float(ds.X_std[1])
u_std, v_std = float(ds.y_std[0]), float(ds.y_std[1])

mlp = CFDSurrogateMLP().to(device)
mlp.load_state_dict(torch.load("cfd_mlp_baseline.pt", map_location=device, weights_only=True))
mlp.eval()

pinn = CFDSurrogateMLP().to(device)
pinn.load_state_dict(torch.load("cfd_pinn.pt", map_location=device, weights_only=True))
pinn.eval()

# 2. Benchmark accuracy, physics residual, and inference speed
criterion = nn.MSELoss()
for name, model in [("Baseline MLP", mlp), ("PINN (Continuity)", pinn)]:
    t0 = time.perf_counter()
    with torch.no_grad():
        preds = model(X_all)
    dt_ms = (time.perf_counter() - t0) * 1000

    mse = criterion(preds, y_all).item()
    res = compute_continuity_residual(model, X_all, x_std, y_std, u_std, v_std)
    print(f"{name:18s} | MSE: {mse:.6f} | Continuity Residual: {res:.6f} | Inference (5k pts): {dt_ms:.2f} ms")

# 3. Plot Ground Truth vs MLP vs PINN for u-velocity
with torch.no_grad():
    u_true = (y_all[:, 0].cpu().numpy() * u_std) + ds.y_mean[0]
    u_mlp  = (mlp(X_all)[:, 0].cpu().numpy() * u_std) + ds.y_mean[0]
    u_pinn = (pinn(X_all)[:, 0].cpu().numpy() * u_std) + ds.y_mean[0]
    x_phys = (X_all[:, 0].cpu().numpy() * x_std) + ds.X_mean[0]
    y_phys = (X_all[:, 1].cpu().numpy() * y_std) + ds.X_mean[1]

fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True, sharey=True)
for ax, data, title in zip(axes, [u_true, u_mlp, u_pinn], ["Ground Truth (u)", "Baseline MLP (u)", "PINN (u)"]):
    sc = ax.scatter(x_phys, y_phys, c=data, s=4, cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("x")
    plt.colorbar(sc, ax=ax)
axes[0].set_ylabel("y")
plt.tight_layout()
plt.savefig("comparison.png", dpi=150)
print("Saved comparison.png")