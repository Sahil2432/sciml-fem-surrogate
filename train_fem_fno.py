import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
from fno import FNO2d
from generate_fem_data import solve_plate_with_hole


def generate_fem_grid_dataset(radii, res=32, length=2.0):
    """
    Solve 2D linear elasticity for each hole radius R and project the
    unstructured FEM von Mises stress onto a regular (res x res) grid.
    Input channels: (x, y, binary_geometry_mask)
    Target channel: von_mises_MPa / 100.0 (normalized by applied 100 MPa traction)
    """
    x_lin = np.linspace(0.0, length, res)
    y_lin = np.linspace(0.0, length, res)
    Xg, Yg = np.meshgrid(x_lin, y_lin, indexing="ij")
    grid_pts = np.column_stack([Xg.ravel(), Yg.ravel()])

    inputs, targets = [], []
    for R in radii:
        mesh, _, _, vm = solve_plate_with_hole(nx=35, ny=35, length=length, radius=float(R))
        pts = np.column_stack([mesh.p[0], mesh.p[1]])

        # Interpolate unstructured nodal stress onto regular grid
        vm_grid = griddata(pts, vm, grid_pts, method="linear", fill_value=0.0).reshape(res, res)

        # Binary geometry mask: 1 inside solid plate, 0 inside circular hole
        mask = ((Xg**2 + Yg**2) >= R**2).astype(np.float32)
        vm_grid = (vm_grid * mask) / 100.0  # Scale by 100 MPa traction

        inp = np.stack([Xg / length, Yg / length, mask], axis=0)
        inputs.append(inp)
        targets.append(vm_grid[np.newaxis, :, :])

    return (
        torch.tensor(np.array(inputs), dtype=torch.float32),
        torch.tensor(np.array(targets), dtype=torch.float32),
    )


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Generate 36 training geometries and 8 unseen test geometries
    print("Generating parametric FEM dataset across R in [0.25, 0.75] m...")
    r_train = np.linspace(0.25, 0.75, 36)
    r_test = np.linspace(0.28, 0.72, 8)

    X_train, y_train = generate_fem_grid_dataset(r_train, res=32)
    X_test, y_test = generate_fem_grid_dataset(r_test, res=32)
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=8, shuffle=True)

    # 2. Train FNO2d (3 input channels: x, y, mask -> 1 output channel: von Mises stress)
    model = FNO2d(modes1=12, modes2=12, width=32, in_channels=3, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.5)

    epochs = 120
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            mask = xb[:, 2:3]
            optimizer.zero_grad()
            pred = model(xb) * mask
            loss = torch.mean((pred - yb) ** 2)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        scheduler.step()

        if epoch % 30 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                mask_t = X_test.to(device)[:, 2:3]
                pred_t = model(X_test.to(device)) * mask_t
                test_mse = torch.mean((pred_t - y_test.to(device)) ** 2).item()
            print(f"Epoch {epoch:03d}/{epochs} | Train MSE: {train_loss/len(X_train):.6f} | Unseen R Test MSE: {test_mse:.6f}")

    # 3. Benchmark inference speed & save weights
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        preds = (model(X_test.to(device)) * X_test.to(device)[:, 2:3]).cpu()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Zero-shot FEM inference (8 unseen geometries): {dt_ms:.2f} ms ({dt_ms/8:.2f} ms/geometry)")

    torch.save(model.state_dict(), "fem_fno.pt")

    # 4. Plot Ground Truth vs FNO Prediction vs Absolute Error for an unseen radius
    idx = 4
    R_vis = r_test[idx]
    mask_vis = X_test[idx, 2].numpy() == 0
    vm_true = np.ma.masked_where(mask_vis, y_test[idx, 0].numpy() * 100.0)
    vm_pred = np.ma.masked_where(mask_vis, preds[idx, 0].numpy() * 100.0)
    vm_err = np.ma.masked_where(mask_vis, np.abs(vm_pred - vm_true))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, data, title, cmap in zip(
        axes,
        [vm_true, vm_pred, vm_err],
        [f"FEM Ground Truth (R={R_vis:.2f}m)", f"FNO2d Prediction (R={R_vis:.2f}m)", "Absolute Error (MPa)"],
        ["jet", "jet", "inferno"],
    ):
        im = ax.imshow(data.T, origin="lower", extent=[0, 2.0, 0, 2.0], cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("x (m)")
        plt.colorbar(im, ax=ax)
    axes[0].set_ylabel("y (m)")
    plt.tight_layout()
    plt.savefig("fem_fno_generalization.png", dpi=150)
    print("Saved fem_fno.pt and fem_fno_generalization.png")