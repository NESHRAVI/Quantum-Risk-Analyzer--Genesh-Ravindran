import argparse
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from qiskit.circuit.library import ZZFeatureMap, TwoLocal
from qiskit_machine_learning.neural_networks import EstimatorQNN
from qiskit_machine_learning.connectors import TorchConnector

# minimal qnn risk-trend forecaster (optional)
# expects a csv produced by analyzer.py and constructs a tiny feature set.

class QRiskQNN(nn.Module):
    def __init__(self, n_qubits=4, reps=2):
        super().__init__()
        # increased repetitions for more expressiveness
        feature_map = ZZFeatureMap(n_qubits, reps=reps)
        ansatz = TwoLocal(n_qubits, rotation_blocks='ry', entanglement_blocks='cz', reps=reps)
        qnn = EstimatorQNN(
            circuit=feature_map.compose(ansatz),
            input_params=feature_map.parameters,
            weight_params=ansatz.parameters
        )
        self.q = TorchConnector(qnn)  # outputs (b,1)
        # added hidden layer for more capacity
        self.fc1 = nn.Linear(1, 4)
        self.fc2 = nn.Linear(4, 1)
        self.relu = nn.ReLU()
        self.sig = nn.Sigmoid()

    def forward(self, x):
        # x: (b,4) expected in roughly [-pi, pi] scale
        qout = self.q(x)              # (b,1)
        h = self.relu(self.fc1(qout)) # hidden layer
        out = self.sig(self.fc2(h))   # output layer
        return out  # (b,1 in 0..1)

def build_features(csv_path: str, top_k: int = 200) -> torch.utils.data.TensorDataset:
    df = pd.read_csv(csv_path)
    df = df.sort_values("Risk_Score", ascending=False).dropna()
    if top_k is not None and top_k > 0:
        df = df.head(top_k)

    # engineered features → 4 inputs:
    # [volatility_%, log1p(avg_volume), liquidity_risk, risk_score z-score]
    vol = df["Volatility_%"].to_numpy(dtype=np.float32)
    logv = np.log1p(df["Avg_Volume"].clip(lower=0)).astype(np.float32)
    liq = df["Liquidity_Risk"].to_numpy(dtype=np.float32)
    score = df["Risk_Score"].to_numpy(dtype=np.float32)

    def norm(x):
        mu, sd = x.mean(), x.std() + 1e-6
        return (x - mu) / sd

    X = np.stack([norm(vol), norm(logv), norm(liq), norm(score)], axis=1)
    X = X * np.pi  # scale for quantum angles

    # target: above-median risk => 1 else 0
    median_score = np.median(score)
    y = (score > median_score).astype(np.float32).reshape(-1,1)

    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)
    ds = torch.utils.data.TensorDataset(X_t, y_t)
    return ds

def train_demo(csv_path: str, epochs: int = 30, lr: float = 0.005, batch_size: int = 16, top_k: int = 400, out_path: str = "data/qnn_demo.pt"):
    ds = build_features(csv_path, top_k=top_k)
    if len(ds) < 50:
        raise RuntimeError("Not enough rows to train a demo QNN. Run analyzer.py first with a larger universe or limit.")

    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
    model = QRiskQNN()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCELoss()

    model.train()
    for ep in range(epochs):
        running = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            running += loss.item() * len(xb)
        avg = running / max(1, (len(dl.dataset) // batch_size * batch_size))
        print(f"epoch {ep+1}/{epochs} - loss {avg:.4f}")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(model.state_dict(), out_path)
    print(f"✅ Saved demo QNN weights to {out_path}")

def predict_one(csv_path: str, weights: str = "data/qnn_demo.pt", top_k: int = 5):
    ds = build_features(csv_path, top_k=top_k)
    X, _ = ds.tensors
    model = QRiskQNN()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        p = model(X).squeeze().numpy()
    print("Predicted risk trend (0..1):", p)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Optional QNN risk-trend demo trainer/predictor.")
    ap.add_argument("--train-demo", action="store_true", help="Train a tiny QNN model on the CSV.")
    ap.add_argument("--predict", action="store_true", help="Predict a few rows using trained weights.")
    ap.add_argument("--csv", type=str, default="data/stock_risk_analysis.csv", help="Path to analyzer CSV.")
    ap.add_argument("--weights", type=str, default="data/qnn_demo.pt", help="Weights path for saving/loading.")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--top-k", type=int, default=200)
    args = ap.parse_args()

    if args.train_demo:
        train_demo(args.csv, epochs=args.epochs, top_k=args.top_k, out_path=args.weights)
    elif args.predict:
        predict_one(args.csv, weights=args.weights, top_k=5)
    else:
        print("Nothing to do. Use --train-demo or --predict.")
