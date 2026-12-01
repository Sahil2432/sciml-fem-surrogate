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

## Solid Mechanics Benchmark: 2D Plate with Circular Hole (FEM)

To demonstrate generalization from CFD to unstructured Solid Mechanics meshes, `generate_fem_data.py` solves 2D plane-strain linear elasticity on a quarter-plate with a circular cutout under 100 MPa uniaxial tension using `scikit-fem`.

- **Surrogate (`train_fem_surrogate.py`):** Predicts nodal displacements `(u_x, u_y)` and von Mises stress directly on unstructured mesh coordinates `(x, y)` in milliseconds.
- **Interactive Demo:** Available under the **Solid Mechanics** tab in the live Streamlit dashboard.

![FEM Surrogate Comparison](fem_surrogate_comparison.png)

### Parametric Geometry Generalization (`train_fem_fno.py`)
- **Task:** Predict full 2D von Mises stress fields across varying circular hole radii $R \in [0.25, 0.75]\text{ m}$ using a binary geometry mask channel.
- **Zero-Shot Speedup:** Evaluates unseen geometries in milliseconds compared to live `scikit-fem` assembly and solve, with an interactive **Hole Radius ($R$) slider** in the live Streamlit dashboard.

![Parametric FEM FNO Generalization](fem_fno_generalization.png)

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