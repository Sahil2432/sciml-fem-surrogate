import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from dataset import CFDDataset
from model import CFDSurrogateMLP
from train_pinn import navier_stokes_loss

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)

# 1. Load full Kovasznay dataset (5,000 points)
ds = CFDDataset("Data/aerofoil_cfd.csv", ["x", "y"], ["u", "v", "p"])
X_all, y_all = ds.X.to(device), ds.y.to(device)

# 2. Sample ONLY 50 labeled points (sparse regime) + 2,000 unlabeled collocation points
perm = torch.randperm(len(X_all))
X_sparse, y_sparse = X_all[perm[:50]], y_all[perm[:50]]
X_colloc = X_all[perm[50:2050]]  # No labels used here—only coordinates for PDE

def train_model(use_physics=False, epochs=800):
    model = CFDSurrogateMLP().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    criterion = nn.MSELoss()
    
    for _ in range(epochs):
        opt.zero_grad()
        loss = criterion(model(X_sparse), y_sparse)
        if use_physics:
            loss = loss + 0.05 * navier_stokes_loss(model, X_colloc, ds)
        loss.backward()
        opt.step()
    # Stage 2: L-BFGS fine-tuning (standard for PINNs)
    if use_physics:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=200,
            history_size=50,
            line_search_fn="strong_wolfe"
        )

        def closure():
            lbfgs.zero_grad()
            loss = criterion(model(X_sparse), y_sparse) + 0.05 * navier_stokes_loss(model, X_colloc, ds)
            loss.backward()
            return loss

        lbfgs.step(closure)
    model.eval()
    with torch.no_grad():
        test_mse = criterion(model(X_all), y_all).item()
    return model, test_mse

# 3. Run the head-to-head sparse benchmark
mlp, mlp_mse = train_model(use_physics=False)
pinn, pinn_mse = train_model(use_physics=True)

print(f"Sparse (50 pts) Baseline MLP Full-Domain MSE : {mlp_mse:.6f}")
print(f"Sparse (50 pts) PINN + Colloc Full-Domain MSE: {pinn_mse:.6f}")
print(f"Error Reduction: {(1 - pinn_mse / mlp_mse) * 100:.1f}%")

# 4. Plot absolute error maps (|u_pred - u_true|)
with torch.no_grad():
    u_s, u_m = float(ds.y_std[0]), float(ds.y_mean[0])
    u_true = y_all[:, 0].cpu().numpy() * u_s + u_m
    err_mlp = abs((mlp(X_all)[:, 0].cpu().numpy() * u_s + u_m) - u_true)
    err_pinn = abs((pinn(X_all)[:, 0].cpu().numpy() * u_s + u_m) - u_true)
    x_p = X_all[:, 0].cpu().numpy() * float(ds.X_std[0]) + float(ds.X_mean[0])
    y_p = X_all[:, 1].cpu().numpy() * float(ds.X_std[1]) + float(ds.X_mean[1])

vmax = max(err_mlp.max(), err_pinn.max())
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True, sharey=True)
for ax, err, title in zip(axes, [err_mlp, err_pinn], [f"MLP Error (MSE={mlp_mse:.4f})", f"PINN Error (MSE={pinn_mse:.4f})"]):
    sc = ax.scatter(x_p, y_p, c=err, s=4, cmap="inferno", vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("x")
    plt.colorbar(sc, ax=ax, label="|u_pred - u_true|")
axes[0].set_ylabel("y")
plt.tight_layout()
plt.savefig("sparse_ablation.png", dpi=150)
print("Saved sparse_ablation.png")