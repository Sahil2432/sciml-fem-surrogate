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