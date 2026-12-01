import numpy as np
import pandas as pd
import torch
from scipy.interpolate import griddata, RegularGridInterpolator
from fno import FNO2d

def unstructured_to_grid(x, y, re_value, res=32):
    """Build a regular (1, 3, res, res) FNO input tensor from unstructured mesh bounds."""
    x_lin = np.linspace(x.min(), x.max(), res)
    y_lin = np.linspace(y.min(), y.max(), res)
    Xg, Yg = np.meshgrid(x_lin, y_lin, indexing="ij")
    re_grid = np.full_like(Xg, re_value / 100.0)
    tensor = torch.tensor(np.stack([Xg, Yg, re_grid], axis=0), dtype=torch.float32).unsqueeze(0)
    return tensor, x_lin, y_lin

def grid_to_unstructured(pred_grid, x_lin, y_lin, x_nodes, y_nodes):
    """Interpolate FNO/PINO grid output (3, res, res) back onto original ANSYS mesh nodes."""
    pred_np = pred_grid.detach().cpu().numpy()
    pts = np.column_stack([x_nodes, y_nodes])
    mapped = []
    for c in range(pred_np.shape[0]):
        interp = RegularGridInterpolator((x_lin, y_lin), pred_np[c], method="linear", bounds_error=False, fill_value=None)
        mapped.append(interp(pts))
    return np.column_stack(mapped)  # (N_nodes, 3) -> (u, v, p)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load unstructured nodal CSV (works identically for any ANSYS x,y,u,v,p export)
    df = pd.read_csv("Data/aerofoil_cfd.csv").dropna()
    x_nodes, y_nodes = df["x"].values, df["y"].values
    true_fields = df[["u", "v", "p"]].values

    # 2. Convert mesh bounds to regular grid and run frozen PINO
    grid_in, x_lin, y_lin = unstructured_to_grid(x_nodes, y_nodes, re_value=40.0, res=32)
    model = FNO2d(modes1=12, modes2=12, width=32).to(device)
    model.load_state_dict(torch.load("pino_kovasznay.pt", map_location=device, weights_only=True))
    model.eval()

    with torch.no_grad():
        pred_grid = model(grid_in.to(device))[0]

    # 3. Map FNO grid predictions back onto the exact unstructured nodes
    pred_nodes = grid_to_unstructured(pred_grid, x_lin, y_lin, x_nodes, y_nodes)
    mse = np.mean((pred_nodes - true_fields) ** 2)
    print(f"Unstructured Mesh ({len(x_nodes)} nodes) -> PINO -> Mesh MSE: {mse:.6f}")