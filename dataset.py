import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

class CFDDataset(Dataset):
    def __init__(self, csv_path, input_cols, target_cols):
        df = pd.read_csv(csv_path).dropna()
        
        # Extract raw numpy arrays as float32
        X = df[input_cols].values.astype("float32")
        y = df[target_cols].values.astype("float32")
        
        # Normalize (critical for CFD: pressure ~1e5 vs velocity ~1.0)
        self.X_mean, self.X_std = X.mean(axis=0), X.std(axis=0) + 1e-8
        self.y_mean, self.y_std = y.mean(axis=0), y.std(axis=0) + 1e-8
        
        self.X = torch.tensor((X - self.X_mean) / self.X_std, dtype=torch.float32)
        self.y = torch.tensor((y - self.y_mean) / self.y_std, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

if __name__ == "__main__":
    # Replace with your exact column names from Step 2
    INPUT_COLS = ["x", "y"]          
    TARGET_COLS = ["u", "v", "p"]    
    
    dataset = CFDDataset("Data/aerofoil_cfd.csv", INPUT_COLS, TARGET_COLS)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Sanity check one batch
    X_batch, y_batch = next(iter(loader))
    print("X batch shape:", X_batch.shape, "| dtype:", X_batch.dtype)
    print("y batch shape:", y_batch.shape, "| dtype:", y_batch.dtype)
    print("Any NaNs in X:", torch.isnan(X_batch).any().item())
    print("Any NaNs in y:", torch.isnan(y_batch).any().item())