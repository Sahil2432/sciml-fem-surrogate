# SciML FEM/CFD Surrogate: PINN, FNO2d & PINO for 2D Navier-Stokes

[![Open Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sciml-fem-surrogate-rxthltutmmpufrdyhufvj6.streamlit.app/)

## Master Benchmark

| Model | Regime | Parameters | Test MSE | Inference Latency |
| :--- | :--- | :---: | :---: | :---: |
| Baseline MLP | Pointwise (Re=40) | ... | ... | ... |
| Navier-Stokes PINN | Pointwise (Re=40) | ... | ... | ... |
| FNO2d (100 fields) | Operator (Unseen Re, PDE=...) | ... | ... | ... |
| PINO (10 + 40 PDE) | Operator (Unseen Re, PDE=...) | ... | ... | ... |

# SciML 2D CFD Surrogate (Baseline MLP vs. PINN)

A PyTorch surrogate modeling pipeline for 2D steady-state velocity and pressure fields $(u, v, p)$ from spatial coordinates $(x, y)$, comparing a standard data-driven MLP against a Physics-Informed Neural Network (PINN) enforcing the 2D incompressible continuity equation:

$$\frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} = 0$$

Derivatives are computed via `torch.autograd.grad` with chain-rule rescaling to account for Z-score feature normalization.

## Benchmark Results (5,000 Points)

| Model | Validation/Full MSE | Continuity Residual | Inference Time (5k pts) |
| :--- | :---: | :---: | :---: |
| **Baseline MLP** | `<paste MSE>` | `<paste residual>` | `<paste ms>` |
| **PINN (Continuity)** | `<paste MSE>` | `<paste residual>` | `<paste ms>` |

## Training & Field Comparison

![Loss Curve](loss_curve.png)
![Field Comparison](comparison.png)

## Reproduce

```bash
pip install -r requirements.txt
python generate_data.py
python train.py
python train_pinn.py
python evaluate.py