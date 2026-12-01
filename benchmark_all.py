import time
import numpy as np
import torch
import torch.nn as nn
from dataset import CFDDataset
from model import CFDSurrogateMLP
from fno import FNO2d
from train_fno import generate_kovasznay_grids
from train_pino import pde_residual_grid

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def time_inference(fn, warmup=5, runs=50):
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return ((time.perf_counter() - t0) / runs) * 1000.0  # ms

# 1. Pointwise models (MLP & PINN) on Re=40 Kovasznay dataset (5,000 pts)
ds = CFDDataset("Data/aerofoil_cfd.csv", ["x", "y"], ["u", "v", "p"])
X_pts, y_pts = ds.X.to(device), ds.y.to(device)
criterion = nn.MSELoss()

results = []

for name, ckpt in [("Baseline MLP", "cfd_mlp_baseline.pt"), ("Navier-Stokes PINN", "cfd_pinn.pt")]:
    m = CFDSurrogateMLP().to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    m.eval()
    with torch.no_grad():
        mse = criterion(m(X_pts), y_pts).item()
        ms = time_inference(lambda: m(X_pts))
    results.append((name, "Pointwise (Re=40)", f"{count_params(m):,}", f"{mse:.6f}", f"{ms:.2f} ms"))

# 2. Operator models (FNO2d & PINO) on 20 unseen Re in [15, 95] (32x32 grids)
re_test = np.linspace(15.0, 95.0, 20)
X_grid, y_grid = generate_kovasznay_grids(re_test, res=32)
X_grid, y_grid = X_grid.to(device), y_grid.to(device)

for name, ckpt in [("FNO2d (100 fields)", "fno_kovasznay.pt"), ("PINO (10 + 40 PDE)", "pino_kovasznay.pt")]:
    m = FNO2d(modes1=12, modes2=12, width=32).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    m.eval()
    with torch.no_grad():
        pred = m(X_grid)
        mse = criterion(pred, y_grid).item()
        pde = pde_residual_grid(pred, X_grid[:, 2:3]).item()
        ms = time_inference(lambda: m(X_grid[:1]))  # per-field latency
    results.append((name, f"Operator (Unseen Re, PDE={pde:.4f})", f"{count_params(m):,}", f"{mse:.6f}", f"{ms:.2f} ms/field"))

# 3. Print Markdown table
print("\n| Model | Regime | Parameters | Test MSE | Inference Latency |")
print("| :--- | :--- | :---: | :---: | :---: |")
for row in results:
    print(f"| {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} |")