import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from dataset import CFDDataset
from model import CFDSurrogateMLP

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load dataset & grab scaling stds for chain-rule derivatives
full_dataset = CFDDataset("Data/aerofoil_cfd.csv", ["x", "y"], ["u", "v", "p"])
x_std, y_std = float(full_dataset.X_std[0]), float(full_dataset.X_std[1])
u_std, v_std = float(full_dataset.y_std[0]), float(full_dataset.y_std[1])

train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

# 2. Physics-informed navier-stokes momentum: du/dx + dv/dy = 0
def navier_stokes_loss(model, X_b, ds, nu=1.0/40.0):
    X_b = X_b.clone().detach().requires_grad_(True)
    preds = model(X_b)
    u_n, v_n, p_n = preds[:, 0:1], preds[:, 1:2], preds[:, 2:3]

    # Physical values (needed for nonlinear convection u*du/dx)
    x_s, y_s = float(ds.X_std[0]), float(ds.X_std[1])
    u_s, v_s, p_s = float(ds.y_std[0]), float(ds.y_std[1]), float(ds.y_std[2])
    u = u_n * u_s + float(ds.y_mean[0])
    v = v_n * v_s + float(ds.y_mean[1])

    # 1st-order gradients
    grad_u = torch.autograd.grad(u_n, X_b, torch.ones_like(u_n), create_graph=True)[0]
    grad_v = torch.autograd.grad(v_n, X_b, torch.ones_like(v_n), create_graph=True)[0]
    grad_p = torch.autograd.grad(p_n, X_b, torch.ones_like(p_n), create_graph=True)[0]

    u_x, u_y = (u_s / x_s) * grad_u[:, 0:1], (u_s / y_s) * grad_u[:, 1:2]
    v_x, v_y = (v_s / x_s) * grad_v[:, 0:1], (v_s / y_s) * grad_v[:, 1:2]
    p_x, p_y = (p_s / x_s) * grad_p[:, 0:1], (p_s / y_s) * grad_p[:, 1:2]

    # 2nd-order gradients (viscous diffusion terms)
    u_xx = (1.0 / x_s) * torch.autograd.grad(u_x, X_b, torch.ones_like(u_x), create_graph=True)[0][:, 0:1]
    u_yy = (1.0 / y_s) * torch.autograd.grad(u_y, X_b, torch.ones_like(u_y), create_graph=True)[0][:, 1:2]
    v_xx = (1.0 / x_s) * torch.autograd.grad(v_x, X_b, torch.ones_like(v_x), create_graph=True)[0][:, 0:1]
    v_yy = (1.0 / y_s) * torch.autograd.grad(v_y, X_b, torch.ones_like(v_y), create_graph=True)[0][:, 1:2]

    # PDE residuals: Continuity + X-Momentum + Y-Momentum
    r_cont = u_x + v_y
    r_mom_x = u * u_x + v * u_y + p_x - nu * (u_xx + u_yy)
    r_mom_y = u * v_x + v * v_y + p_y - nu * (v_xx + v_yy)

    return torch.mean(r_cont**2) + torch.mean(r_mom_x**2) + torch.mean(r_mom_y**2)
# 3. Train PINN (Data Loss + lambda * Physics Loss)
model = CFDSurrogateMLP().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
lambda_phys = 0.05  # Weight for PDE residual

for epoch in range(1, 51):
    model.train()
    total_data, total_phys = 0.0, 0.0
    for X_b, y_b in train_loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()

        loss_data = criterion(model(X_b), y_b)
        loss_phys = navier_stokes_loss(model, X_b, full_dataset)
        loss = loss_data + lambda_phys * loss_phys

        loss.backward()
        optimizer.step()
        total_data += loss_data.item() * X_b.size(0)
        total_phys += loss_phys.item() * X_b.size(0)

    if epoch % 10 == 0 or epoch == 1:
        print(
            f"Epoch {epoch:02d}/50 | Data MSE: {total_data/train_size:.6f} "
            f"| Continuity Residual: {total_phys/train_size:.6f}"
        )

torch.save(model.state_dict(), "cfd_pinn.pt")
print("Saved cfd_pinn.pt")