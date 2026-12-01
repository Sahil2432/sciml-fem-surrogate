import time
import numpy as np
import torch
import streamlit as st
import matplotlib.pyplot as plt
from fno import FNO2d
from train_fno import generate_kovasznay_grids

st.set_page_config(page_title="SciML PINO Surrogate", layout="wide")
st.title("Real-Time 2D Navier-Stokes Neural Operator (PINO)")

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FNO2d(modes1=12, modes2=12, width=32).to(device)
    model.load_state_dict(torch.load("pino_kovasznay.pt", map_location=device, weights_only=True))
    model.eval()
    return model, device

model, device = load_model()

# Sidebar controls
st.sidebar.header("Simulation Parameters")
re_val = st.sidebar.slider("Reynolds Number (Re)", min_value=10.0, max_value=100.0, value=55.0, step=0.5)
res = st.sidebar.select_slider("Grid Resolution (Zero-Shot Super-Res)", options=[32, 64, 128], value=64)
field_idx = st.sidebar.selectbox("Output Field", options=[(0, "Velocity u"), (1, "Velocity v"), (2, "Pressure p")], format_func=lambda x: x[1])[0]

# Run analytical ground truth & PINO inference
X_in, y_true = generate_kovasznay_grids([re_val], res=res)
t0 = time.perf_counter()
with torch.no_grad():
    y_pred = model(X_in.to(device)).cpu()
dt_ms = (time.perf_counter() - t0) * 1000.0

true_map = y_true[0, field_idx].numpy()
pred_map = y_pred[0, field_idx].numpy()
err_map = np.abs(pred_map - true_map)
mse = float(np.mean((pred_map - true_map) ** 2))

# Top metrics
c1, c2, c3 = st.columns(3)
c1.metric("Inference Latency", f"{dt_ms:.2f} ms")
c2.metric("Field MSE", f"{mse:.6f}")
c3.metric("Grid Resolution", f"{res} x {res}")

# Side-by-side plots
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