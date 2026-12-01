import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from fno import FNO2d
from train_fno import generate_kovasznay_grids

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)

# Grid spacing for [-0.5, 1.0] x [-0.5, 1.5] at 32x32 resolution
RES = 32
DX = 1.5 / (RES - 1)
DY = 2.0 / (RES - 1)

def pde_residual_grid(pred, re_norm):
    """
    Compute 2D steady incompressible Navier-Stokes residual on a regular grid.
    pred: (B, 3, H, W) -> (u, v, p)
    re_norm: (B, 1, H, W) -> Re / 100.0
    """
    u, v, p = pred[:, 0], pred[:, 1], pred[:, 2]
    nu = 1.0 / (re_norm[:, 0] * 100.0)  # nu = 1 / Re

    # 1st-order spatial derivatives via central differences
    u_x, u_y = torch.gradient(u, spacing=(DX, DY), dim=(1, 2))
    v_x, v_y = torch.gradient(v, spacing=(DX, DY), dim=(1, 2))
    p_x, p_y = torch.gradient(p, spacing=(DX, DY), dim=(1, 2))

    # 2nd-order viscous diffusion derivatives
    u_xx, _ = torch.gradient(u_x, spacing=(DX, DY), dim=(1, 2))
    _, u_yy = torch.gradient(u_y, spacing=(DX, DY), dim=(1, 2))
    v_xx, _ = torch.gradient(v_x, spacing=(DX, DY), dim=(1, 2))
    _, v_yy = torch.gradient(v_y, spacing=(DX, DY), dim=(1, 2))

    # Slice interior [2:-2, 2:-2] to avoid 1st/2nd-order boundary stencil artifacts
    sl = (slice(None), slice(2, -2), slice(2, -2))
    r_cont = u_x[sl] + v_y[sl]
    r_mom_x = u[sl] * u_x[sl] + v[sl] * u_y[sl] + p_x[sl] - nu[sl] * (u_xx[sl] + u_yy[sl])
    r_mom_y = u[sl] * v_x[sl] + v[sl] * v_y[sl] + p_y[sl] - nu[sl] * (v_xx[sl] + v_yy[sl])

    return torch.mean(r_cont**2) + torch.mean(r_mom_x**2) + torch.mean(r_mom_y**2)

# 1. Low-data regime: ONLY 10 labeled Re fields + 40 unlabeled physics-only Re fields
re_labeled = np.linspace(10.0, 100.0, 10)
re_unlabeled = np.random.uniform(10.0, 100.0, 40)
re_test = np.linspace(15.0, 95.0, 20)

X_lab, y_lab = generate_kovasznay_grids(re_labeled, res=RES)
X_unlab, _ = generate_kovasznay_grids(re_unlabeled, res=RES)
X_test, y_test = generate_kovasznay_grids(re_test, res=RES)

X_lab, y_lab = X_lab.to(device), y_lab.to(device)
X_unlab = X_unlab.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

def train_operator(use_physics=False, epochs=120):
    torch.manual_seed(42)
    model = FNO2d(modes1=12, modes2=12, width=32).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=40, gamma=0.5)
    criterion = nn.MSELoss()

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        pred_lab = model(X_lab)
        loss = criterion(pred_lab, y_lab)

        if use_physics:
            pred_unlab = model(X_unlab)
            loss_pde = pde_residual_grid(pred_unlab, X_unlab[:, 2:3])
            loss = loss + 0.01 * loss_pde

        loss.backward()
        opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pred_test = model(X_test)
        test_mse = criterion(pred_test, y_test).item()
        test_pde = pde_residual_grid(pred_test, X_test[:, 2:3]).item()
    return model, test_mse, test_pde

# 2. Head-to-head: Data-Only FNO (10 fields) vs PINO (10 fields + 40 PDE-only fields)
fno_model, fno_mse, fno_pde = train_operator(use_physics=False)
pino_model, pino_mse, pino_pde = train_operator(use_physics=True)

print(f"Data-Only FNO (10 fields) | Unseen Re MSE: {fno_mse:.6f} | PDE Residual: {fno_pde:.6f}")
print(f"PINO (10 + 40 PDE fields) | Unseen Re MSE: {pino_mse:.6f} | PDE Residual: {pino_pde:.6f}")

torch.save(pino_model.state_dict(), "pino_kovasznay.pt")

# 3. Plot PDE residual / error comparison for Re = 55
idx = 10
with torch.no_grad():
    u_true = y_test[idx, 0].cpu().numpy()
    err_fno = np.abs(fno_model(X_test[idx:idx+1])[0, 0].cpu().numpy() - u_true)
    err_pino = np.abs(pino_model(X_test[idx:idx+1])[0, 0].cpu().numpy() - u_true)

vmax = max(err_fno.max(), err_pino.max())
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, err, title in zip(
    axes,
    [err_fno, err_pino],
    [f"Data-Only FNO Error (MSE={fno_mse:.4f})", f"PINO Error (MSE={pino_mse:.4f})"],
):
    im = ax.imshow(err.T, origin="lower", extent=[-0.5, 1.0, -0.5, 1.5], aspect="auto", cmap="inferno", vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("x")
    plt.colorbar(im, ax=ax, label="|u_pred - u_true|")
axes[0].set_ylabel("y")
plt.tight_layout()
plt.savefig("pino_comparison.png", dpi=150)
print("Saved pino_kovasznay.pt and pino_comparison.png")