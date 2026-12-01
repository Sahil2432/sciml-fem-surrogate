import time
import numpy as np
import torch
import streamlit as st
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from fno import FNO2d
from train_fno import generate_kovasznay_grids
from generate_fem_data import solve_plate_with_hole

st.set_page_config(page_title="SciML FEM & CFD Neural Operators", layout="wide")
st.title("Real-Time SciML Neural Operators (CFD & Solid Mechanics)")


@st.cache_resource
def load_pino():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FNO2d(modes1=12, modes2=12, width=32).to(device)
    model.load_state_dict(torch.load("pino_kovasznay.pt", map_location=device, weights_only=True))
    model.eval()
    return model, device


@st.cache_resource
def load_fem_fno():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FNO2d(modes1=12, modes2=12, width=32, in_channels=3, out_channels=1).to(device)
    model.load_state_dict(torch.load("fem_fno.pt", map_location=device, weights_only=True))
    model.eval()
    return model, device


tab_cfd, tab_fem = st.tabs([
    "Fluid Mechanics (2D Navier-Stokes PINO)",
    "Solid Mechanics (Parametric 2D FEM FNO)",
])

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

# ================= TAB 2: SOLID MECHANICS (PARAMETRIC FEM FNO) =================
with tab_fem:
    fem_fno, device = load_fem_fno()

    f_ctrl1, f_ctrl2, f_ctrl3 = st.columns(3)
    radius = f_ctrl1.slider("Hole Radius R (m)", min_value=0.25, max_value=0.75, value=0.50, step=0.01)
    fem_res = f_ctrl2.select_slider("FEM Grid Resolution", options=[32, 64], value=32)
    verify_fem = f_ctrl3.checkbox("Compare with live scikit-fem solver", value=True)

    length = 2.0
    x_lin = np.linspace(0.0, length, fem_res)
    y_lin = np.linspace(0.0, length, fem_res)
    Xg, Yg = np.meshgrid(x_lin, y_lin, indexing="ij")
    mask_np = ((Xg**2 + Yg**2) >= radius**2).astype(np.float32)