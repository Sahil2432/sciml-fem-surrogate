import numpy as np
import pandas as pd

# Exact 2D steady incompressible Navier-Stokes solution (Kovasznay Flow)
Re = 40.0
nu = 1.0 / Re
lam = 0.5 * Re - np.sqrt(0.25 * Re**2 + 4.0 * np.pi**2)

N = 5000
x = np.random.uniform(-0.5, 1.0, N)
y = np.random.uniform(-0.5, 1.5, N)

u = 1.0 - np.exp(lam * x) * np.cos(2.0 * np.pi * y)
v = (lam / (2.0 * np.pi)) * np.exp(lam * x) * np.sin(2.0 * np.pi * y)
p = 0.5 * (1.0 - np.exp(2.0 * lam * x))

df = pd.DataFrame({"x": x, "y": y, "u": u, "v": v, "p": p})
df.to_csv("Data/aerofoil_cfd.csv", index=False)
print("Saved Kovasznay Flow (Re=40) dataset with shape:", df.shape)