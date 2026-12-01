import torch
from dataset import CFDDataset
from model import CFDSurrogateMLP
from train_pinn import navier_stokes_loss
from fno import FNO2d
from train_pino import pde_residual_grid
from generate_fem_data import solve_plate_with_hole


def test_fem_plate_with_hole():
    mesh, u_x, u_y, von_mises = solve_plate_with_hole(nx=12, ny=12)
    assert len(von_mises) == mesh.p.shape[1]
    assert np.isfinite(von_mises).all()
    assert von_mises.max() > 150.0  # Confirms stress concentration above 100 MPa applied traction

def test_dataset_normalization():
    ds = CFDDataset("Data/aerofoil_cfd.csv", ["x", "y"], ["u", "v", "p"])
    assert ds.X.shape[1] == 2 and ds.y.shape[1] == 3
    assert not torch.isnan(ds.X).any() and not torch.isnan(ds.y).any()
    assert abs(ds.X.mean().item()) < 1e-4, "Inputs not zero-centered"

def test_model_and_pde_autograd():
    ds = CFDDataset("Data/aerofoil_cfd.csv", ["x", "y"], ["u", "v", "p"])
    model = CFDSurrogateMLP()
    X_sample = ds.X[:16]
    out = model(X_sample)
    assert out.shape == (16, 3)

    # Verify 2nd-order Navier-Stokes autograd runs and produces finite scalar
    res = navier_stokes_loss(model, X_sample, ds)
    assert res.ndim == 0 and torch.isfinite(res) and res.item() >= 0.0

if __name__ == "__main__":
    test_dataset_normalization()
    test_model_and_pde_autograd()
    print("All pipeline & autograd tests passed.")

def test_fno_resolution_invariance():
    model = FNO2d(modes1=12, modes2=12, width=16)
    for res in (32, 64):
        x = torch.randn(2, 3, res, res)
        out = model(x)
        assert out.shape == (2, 3, res, res)
        assert torch.isfinite(out).all()

def test_pino_pde_residual():
    pred = torch.randn(2, 3, 32, 32, requires_grad=True)
    re_norm = torch.full((2, 1, 32, 32), 0.4)
    res = pde_residual_grid(pred, re_norm)
    assert res.ndim == 0 and torch.isfinite(res) and res.item() >= 0.0
    res.backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()