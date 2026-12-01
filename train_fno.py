import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from fno import FNO2d


def generate_kovasznay_grids(re_values, res=32):
    x = np.linspace(-0.5, 1.0, res)
    y = np.linspace(-0.5, 1.5, res)
    X, Y = np.meshgrid(x, y, indexing="ij")  # (res, res)

    inputs, targets = [], []
    for Re in re_values:
        lam = 0.5 * Re - np.sqrt(0.25 * Re**2 + 4.0 * np.pi**2)
        u = 1.0 - np.exp(lam * X) * np.cos(2.0 * np.pi * Y)
        v = (lam / (2.0 * np.pi)) * np.exp(lam * X) * np.sin(2.0 * np.pi * Y)
        p = 0.5 * (1.0 - np.exp(2.0 * lam * X))

        re_channel = np.full_like(X, Re / 100.0)  # Normalize Re to [0.1, 1.0]
        inputs.append(np.stack([X, Y, re_channel], axis=0))
        targets.append(np.stack([u, v, p], axis=0))

    return (
        torch.tensor(np.array(inputs), dtype=torch.float32),
        torch.tensor(np.array(targets), dtype=torch.float32),
    )


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. Generate 100 train fields and 20 unseen test fields across Re in [10, 100]
    re_train = np.random.uniform(10.0, 100.0, 100)
    re_test = np.linspace(15.0, 95.0, 20)

    X_train, y_train = generate_kovasznay_grids(re_train, res=32)
    X_test, y_test = generate_kovasznay_grids(re_test, res=32)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=16, shuffle=True)

    # 2. Train FNO2d
    model = FNO2d(modes1=12, modes2=12, width=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=25, gamma=0.5)
    criterion = nn.MSELoss()

    epochs = 80
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        scheduler.step()

        if epoch % 20 == 0 or epoch == 1:
            model.eval()
            with torch.no_grad():
                test_loss = criterion(model(X_test.to(device)), y_test.to(device)).item()
            print(f"Epoch {epoch:02d}/{epochs} | Train MSE: {train_loss/len(X_train):.6f} | Unseen Re Test MSE: {test_loss:.6f}")

    # 3. Benchmark zero-shot inference speed & save plot for an unseen Re
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        preds = model(X_test.to(device)).cpu()
    dt_ms = (time.perf_counter() - t0) * 1000
    print(f"Zero-shot inference for 20 unseen 32x32 fields: {dt_ms:.2f} ms ({dt_ms/20:.2f} ms/field)")

    torch.save(model.state_dict(), "fno_kovasznay.pt")

    # Plot Ground Truth vs FNO Prediction vs Absolute Error for Re = 55 (middle test sample)
    idx = 10
    u_true = y_test[idx, 0].numpy()
    u_pred = preds[idx, 0].numpy()
    err = np.abs(u_pred - u_true)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, data, title, cmap in zip(
        axes,
        [u_true, u_pred, err],
        [f"True u (Re={re_test[idx]:.1f})", f"FNO2d Pred u (Re={re_test[idx]:.1f})", "Absolute Error |u_pred - u_true|"],
        ["viridis", "viridis", "inferno"],
    ):
        im = ax.imshow(data.T, origin="lower", extent=[-0.5, 1.0, -0.5, 1.5], aspect="auto", cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("x")
        plt.colorbar(im, ax=ax)
    axes[0].set_ylabel("y")
    plt.tight_layout()
    plt.savefig("fno_re_generalization.png", dpi=150)
    print("Saved fno_kovasznay.pt and fno_re_generalization.png")