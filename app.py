import time
import numpy as np
import pandas as pd
import torch
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from fno import FNO2d
from model import CFDSurrogateMLP
from train_fno import generate_kovasznay_grids

st.set_page_config(page_title="SciML FEM & CFD Surrogates", layout="wide")
st.title("Real-Time SciML Engineering Surrogates")


@st.cache_resource
def load_pino():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FNO2d(modes1=12, modes2=12, width=32).to(device)
    model.load_state_dict(torch.load("pino_kovasznay.pt", map_location=device, weights_only=True))
    model.eval()
    return model, device


@st.cache_resource
def load_fem_surrogate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load("fem_surrogate.pt", map_location=device, weights_only=False)
    model = CFDSurrogateMLP().to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    df = pd.read_csv("Data/fem_plate_hole.csv").dropna()
    return model, ckpt, df, device


tab_cfd, tab_fem = st.tabs(["Fluid Mechanics (2D Navier-Stokes PINO)", "Solid Mechanics (2D FEM Stress Surrogate)"])

# ================= TAB 1: FLUID MECHANICS (PINO) =================
with tab_cfd:
    pino_model, device = load_pino()

    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns(3)
    re_val = c_ctrl1.slider("Reynolds Number (Re)", min_value=10.0, max_value=100.0, value=55.0, step=0.5)
    res = c_ctrl2.select_slider("Grid Resolution (Zero-Shot Super-Res)", options=[32, 64, 128], value=64)
    field_idx = c_ctrl3.selectbox(
        "CFD Output Field",
        options=[(0, "Velocity u"), (1, "Velocity v"), (2, "Pressure p")],
        format_func=lambda x: x[1],
    )[0]

    X_in, y_true = generate_kovasznay_grids([re_val], res=res)
    t0 = time.perf_counter()
    with torch.no_grad():
        y_pred = pino_model(X_in.to(device)).cpu()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    true_map = y_true[0, field_idx].numpy()
    pred_map = y_pred[0, field_idx].numpy()
    err_map = np.abs(pred_map - true_map)
    mse = float(np.mean((pred_map - true_map) ** 2))

    m1, m2, m3 = st.columns(3)
    m1.metric("PINO Inference Latency", f"{dt_ms:.2f} ms")
    m2.metric("Field MSE", f"{mse:.6f}")
    m3.metric("Grid Resolution", f"{res} x {res}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, data, title, cmap in zip(
        axes,
        [true_map, pred_map, err_map],
        ["Analytical Ground Truth", "PINO Prediction", "Absolute Error"],
        ["viridis", "viridis", "inferno"],
    ):
        im = ax.imshow(data.T, origin="lower", extent=[-0.5, 1.0, -0.5, 1.5], aspect="auto", cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("x")
        plt.colorbar(im, ax=ax)
    axes[0].set_ylabel("y")
    plt.tight_layout()
    st.pyplot(fig)

# ================= TAB 2: SOLID MECHANICS (FEM) =================
with tab_fem:
    fem_model, ckpt, df_fem, device = load_fem_surrogate()

    fem_field_idx, fem_field_name = st.selectbox(
        "FEM Output Field (Quarter-Plate with Circular Hole, 100 MPa Tension)",
        options=[(2, "von Mises Stress (MPa)"), (0, "Displacement u_x (m)"), (1, "Displacement u_y (m)")],
        format_func=lambda x: x[1],
    )

    X_raw = df_fem[["x", "y"]].values.astype(np.float32)
    y_raw = df_fem[["u_x", "u_y", "von_mises_MPa"]].values.astype(np.float32)
    X_norm = torch.tensor((X_raw - ckpt["X_mean"]) / ckpt["X_std"], device=device)

    t0 = time.perf_counter()
    with torch.no_grad():
        pred_norm = fem_model(X_norm).cpu().numpy()
    dt_fem_ms = (time.perf_counter() - t0) * 1000.0

    pred_phys = pred_norm * ckpt["y_std"] + ckpt["y_mean"]
    f_true = y_raw[:, fem_field_idx]
    f_pred = pred_phys[:, fem_field_idx]
    f_err = np.abs(f_pred - f_true)
    f_mse = float(np.mean((f_pred - f_true) ** 2))

    k1, k2, k3 = st.columns(3)
    k1.metric("Full-Mesh Inference Latency", f"{dt_fem_ms:.2f} ms")
    k2.metric("Unstructured Mesh Nodes", f"{len(X_raw):,}")
    k3.metric("Peak Value (FEM vs Surrogate)", f"{f_true.max():.2f} vs {f_pred.max():.2f}")

    triang = mtri.Triangulation(X_raw[:, 0], X_raw[:, 1])
    tri_cx = X_raw[triang.triangles, 0].mean(axis=1)
    tri_cy = X_raw[triang.triangles, 1].mean(axis=1)
    triang.set_mask((tri_cx**2 + tri_cy**2) < 0.5**2)

    fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4))
    for ax, data, title, cmap in zip(
        axes2,
        [f_true, f_pred, f_err],
        [f"FEM Ground Truth: {fem_field_name}", f"Surrogate: {fem_field_name}", "Absolute Error"],
        ["jet", "jet", "inferno"],
    ):
        tcf = ax.tricontourf(triang, data, levels=30, cmap=cmap)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("x (m)")
        plt.colorbar(tcf, ax=ax)
    axes2[0].set_ylabel("y (m)")
    plt.tight_layout()
    st.pyplot(fig2)