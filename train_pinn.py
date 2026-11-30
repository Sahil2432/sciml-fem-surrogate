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

# 2. Physics-informed continuity residual: du/dx + dv/dy = 0
def continuity_loss(model, X_b):
    # Enable gradient tracking on spatial coordinates (x, y)
    X_b = X_b.clone().detach().requires_grad_(True)
    preds = model(X_b)
    u_norm, v_norm = preds[:, 0:1], preds[:, 1:2]

    # Compute gradients w.r.t. normalized (x, y)
    grad_u = torch.autograd.grad(
        u_norm, X_b, grad_outputs=torch.ones_like(u_norm), create_graph=True
    )[0]
    grad_v = torch.autograd.grad(
        v_norm, X_b, grad_outputs=torch.ones_like(v_norm), create_graph=True
    )[0]

    # Apply chain rule to recover physical du/dx and dv/dy
    du_dx = (u_std / x_std) * grad_u[:, 0:1]
    dv_dy = (v_std / y_std) * grad_v[:, 1:2]

    residual = du_dx + dv_dy
    return torch.mean(residual ** 2)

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
        loss_phys = continuity_loss(model, X_b)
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