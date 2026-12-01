import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from fno import FNO2d
from train_fno import generate_kovasznay_grids

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load frozen PINO weights
model = FNO2d(modes1=12, modes2=12, width=32).to(device)
model.load_state_dict(torch.load("pino_kovasznay.pt", map_location=device, weights_only=True))
model.eval()
for p in model.parameters():
    p.requires_grad = False

# 2. Generate a target physical field for an unknown true Re = 73.5
RES = 32
re_true = 73.5
X_true, y_target = generate_kovasznay_grids([re_true], res=RES)
X_coords = X_true[:, :2].to(device)      # Fixed spatial grid (x, y)
y_target = y_target.to(device)           # Target (u, v, p) field

# 3. Initialize a bad guess: Re = 20.0 (normalized as 0.20)
re_guess = torch.tensor([0.20], dtype=torch.float32, device=device, requires_grad=True)
optimizer = torch.optim.Adam([re_guess], lr=0.02)
criterion = nn.MSELoss()

history_re, history_loss = [], []
t0 = time.perf_counter()

for step in range(1, 151):
    optimizer.zero_grad()
    # Broadcast scalar Re guess onto the (1, 1, 32, 32) spatial grid
    re_grid = re_guess.view(1, 1, 1, 1).expand(1, 1, RES, RES)
    model_in = torch.cat([X_coords, re_grid], dim=1)

    pred_field = model(model_in)
    loss = criterion(pred_field, y_target)
    loss.backward()
    optimizer.step()

    # Keep Re within physical training bounds [10, 100]
    with torch.no_grad():
        re_guess.clamp_(0.10, 1.00)

    history_re.append(re_guess.item() * 100.0)
    history_loss.append(loss.item())

dt_ms = (time.perf_counter() - t0) * 1000
re_found = re_guess.item() * 100.0
print(f"True Re: {re_true:.2f} | Recovered Re: {re_found:.2f} | Error: {abs(re_found - re_true):.2f} | Time: {dt_ms:.1f} ms")

# 4. Plot convergence of Re and field MSE
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.plot(history_re, label="PINO Gradient Optimization", lw=2)
ax1.axhline(re_true, color="r", linestyle="--", label=f"True Re = {re_true}")
ax1.set_title("Inverse Design: Recovering Unknown Re")
ax1.set_xlabel("Optimization Step")
ax1.set_ylabel("Reynolds Number (Re)")
ax1.legend()

ax2.semilogy(history_loss, lw=2, color="tab:orange")
ax2.set_title("Target Field Matching Loss (MSE)")
ax2.set_xlabel("Optimization Step")
ax2.set_ylabel("MSE (log scale)")
plt.tight_layout()
plt.savefig("inverse_design.png", dpi=150)
print("Saved inverse_design.png")