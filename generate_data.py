import numpy as np
import pandas as pd

N = 5000
x = np.random.uniform(-1, 2, N)
y = np.random.uniform(-1, 1, N)
u = np.cos(x) * np.exp(-0.5 * y**2)
v = -np.sin(x) * y * np.exp(-0.5 * y**2)
p = 101325.0 - 0.5 * 1.225 * (u**2 + v**2)

df = pd.DataFrame({"x": x, "y": y, "u": u, "v": v, "p": p})
df.to_csv("Data/aerofoil_cfd.csv", index=False)
print("Created Data/aerofoil_cfd.csv with shape:", df.shape)