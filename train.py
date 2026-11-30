import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
from dataset import CFDDataset

# 1. Device configuration (uses your GTX 1650 if CUDA PyTorch is installed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training on:", device)

# 2. Model definition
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

# 3. Load dataset & split 80% train / 20% validation
full_dataset = CFDDataset("Data/aerofoil_cfd.csv", ["x", "y"], ["u", "v", "p"])
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

# 4. Initialize model, loss, optimizer
model = CFDSurrogateMLP().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 5. Full training + validation loop
epochs = 50
train_losses, val_losses = [], []

for epoch in range(1, epochs + 1):
    # --- Train ---
    model.train()
    running_train_loss = 0.0
    for X_b, y_b in train_loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_b), y_b)
        loss.backward()
        optimizer.step()
        running_train_loss += loss.item() * X_b.size(0)
    train_loss = running_train_loss / train_size

    # --- Validate ---
    model.eval()
    running_val_loss = 0.0
    with torch.no_grad():
        for X_b, y_b in val_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            loss = criterion(model(X_b), y_b)
            running_val_loss += loss.item() * X_b.size(0)
    val_loss = running_val_loss / val_size

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:02d}/{epochs} | Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f}")

# 6. Save model weights & loss curve
torch.save(model.state_dict(), "cfd_mlp_baseline.pt")

plt.figure(figsize=(7, 4))
plt.plot(train_losses, label="Train MSE")
plt.plot(val_losses, label="Val MSE")
plt.yscale("log")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss (log scale)")
plt.title("CFD Surrogate Baseline — Training vs Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig("loss_curve.png", dpi=150)
print("Saved cfd_mlp_baseline.pt and loss_curve.png")