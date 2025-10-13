import argparse
import os
import sys
from datetime import datetime
from typing import List, Optional
import numpy as np
import pandas as pd
import yfinance as yf
from time import sleep
import random

# optional qnn imports
try:
    import torch
    import torch.nn as nn
    from qiskit.circuit.library import ZZFeatureMap, TwoLocal
    from qiskit_machine_learning.neural_networks import EstimatorQNN
    from qiskit_machine_learning.connectors import TorchConnector
    QNN_AVAILABLE = True
except ImportError:
    QNN_AVAILABLE = False
    print("[INFO] QNN dependencies not available. Quantum predictions will be skipped.")

# load s&p 500 tickers safely
def load_sp500_symbols() -> List[str]:
    """Fetch S&P 500 tickers from Wikipedia with a GitHub fallback."""
    WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    BACKUP_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/master/data/constituents.csv"
    try:
        df = pd.read_html(WIKI_URL)[0]
        syms = df["Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
        print(f"[INFO] Loaded {len(syms)} tickers from Wikipedia.")
        return syms
    except Exception as e:
        print(f"[WARN] Wikipedia failed ({e}); using backup...")
        try:
            df = pd.read_csv(BACKUP_URL)
            syms = df["Symbol"].astype(str).str.replace(".", "-", regex=False).tolist()
            print(f"[INFO] Loaded {len(syms)} tickers from GitHub backup.")
            return syms
        except Exception as e2:
            print(f"[ERROR] Backup failed too: {e2}")
            return []


# risk metric helpers
def calc_volatility(returns: pd.Series) -> float:
    """Annualized volatility (%)"""
    return float(returns.std(ddof=1) * np.sqrt(252) * 100.0)

def calc_liquidity(avg_volume: float) -> float:
    """Inverse log volume proxy for liquidity risk"""
    return float(1.0 / np.log(avg_volume + 1.0))


# qnn integration (optional)
if QNN_AVAILABLE:
    class QRiskQNN(nn.Module):
        """Quantum Neural Network for risk trend prediction"""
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
            self.q = TorchConnector(qnn)
            # added hidden layer for more capacity
            self.fc1 = nn.Linear(1, 4)
            self.fc2 = nn.Linear(4, 1)
            self.relu = nn.ReLU()
            self.sig = nn.Sigmoid()

        def forward(self, x):
            qout = self.q(x)
            h = self.relu(self.fc1(qout))
            out = self.sig(self.fc2(h))
            return out

    def prepare_qnn_features(df: pd.DataFrame) -> np.ndarray:
        """Prepare features for QNN prediction"""
        # use the same feature engineering as in quantum_model.py
        vol = df["Volatility_%"].to_numpy(dtype=np.float32)
        logv = np.log1p(df["Avg_Volume"].clip(lower=0)).astype(np.float32)
        liq = df["Liquidity_Risk"].to_numpy(dtype=np.float32)
        score = df["Risk_Score"].to_numpy(dtype=np.float32)

        def norm(x):
            mu, sd = x.mean(), x.std() + 1e-6
            return (x - mu) / sd

        X = np.stack([norm(vol), norm(logv), norm(liq), norm(score)], axis=1)
        X = X * np.pi  # scale for quantum angles
        return X

    def predict_qnn_risk(df: pd.DataFrame, model_path: str = "data/qnn_demo.pt") -> Optional[np.ndarray]:
        """Generate QNN risk predictions for the dataframe"""
        if not os.path.exists(model_path):
            print(f"[WARN] QNN model not found at {model_path}. Run quantum_model.py --train-demo first.")
            return None
        
        try:
            # prepare features
            X = prepare_qnn_features(df)
            X_tensor = torch.tensor(X, dtype=torch.float32)
            
            # load model
            model = QRiskQNN()
            model.load_state_dict(torch.load(model_path, map_location="cpu"))
            model.eval()
            
            # generate predictions
            with torch.no_grad():
                predictions = model(X_tensor).squeeze().numpy()
            
            print(f"[QNN] Generated predictions for {len(predictions)} stocks")
            return predictions
            
        except Exception as e:
            print(f"[ERROR] QNN prediction failed: {e}")
            return None


# main analyzer
def main():
    ap = argparse.ArgumentParser(description="Financial Risk Analyzer — Stable Mode")
    ap.add_argument("--period", type=str, default="6mo", help="Lookback period (e.g., 6mo, 1y)")
    ap.add_argument("--limit", type=int, default=500, help="Max tickers to process")
    ap.add_argument("--out", type=str, default="data/stock_risk_analysis.csv", help="Output CSV path")
    ap.add_argument("--qnn", action="store_true", help="Include QNN risk predictions")
    ap.add_argument("--qnn-model", type=str, default="data/qnn_demo.pt", help="Path to QNN model weights")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    tickers = load_sp500_symbols()[: args.limit]
    if not tickers:
        print("[ERROR] Could not load ticker list.")
        sys.exit(1)

    print(f"[INFO] Starting Yahoo Finance downloads for {len(tickers)} tickers...")
    BATCH_SIZE = 5  # smaller batches = fewer rate-limit issues
    records = []

    for start in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[start : start + BATCH_SIZE]
        print(f"\n[INFO] Batch {start//BATCH_SIZE + 1}: {batch[0]} → {batch[-1]}")

        success = False
        for attempt in range(4):
            try:
                data = yf.download(
                    tickers=batch,
                    period=args.period,
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=True,
                    threads=True,
                    progress=False,
                )

                # fix: handle malformed or empty multi-index dataframes
                if data is None or data.empty or not isinstance(data.columns, pd.MultiIndex):
                    print(f"[WARN] Empty or invalid data for batch {batch[0]}-{batch[-1]}")
                    raise ValueError("Invalid or empty batch data")

                # process each symbol in the batch
                for sym in batch:
                    if sym not in data.columns.levels[0]:
                        print(f"[WARN] Missing data for {sym}, skipping.")
                        continue

                    df = data[sym].dropna(subset=["Close", "Volume"])
                    if df.empty:
                        continue

                    r = df["Close"].pct_change().dropna()
                    if r.empty:
                        continue

                    vol = calc_volatility(r)
                    avg_vol = float(df["Volume"].mean())
                    liq = calc_liquidity(avg_vol)
                    risk = vol * liq

                    records.append({
                        "Ticker": sym,
                        "Obs": len(df),
                        "Volatility_%": round(vol, 3),
                        "Avg_Volume": int(avg_vol),
                        "Liquidity_Risk": round(liq, 6),
                        "Risk_Score": round(risk, 6)
                    })
                success = True
                break
            except Exception as e:
                wait = (2 ** attempt) + random.uniform(1, 3)
                print(f"[WARN] Batch {batch[0]}-{batch[-1]} failed (attempt {attempt+1}/4): {e}. Retrying in {wait:.1f}s...")
                sleep(wait)

        if not success:
            print(f"[ERROR] Batch {batch[0]}-{batch[-1]} failed all retries. Trying tickers individually...")
            for sym in batch:
                try:
                    df = yf.download(sym, period=args.period, interval="1d", auto_adjust=True, progress=False)
                    if df is None or df.empty:
                        continue
                    df = df.dropna(subset=["Close", "Volume"])
                    if df.empty:
                        continue

                    r = df["Close"].pct_change().dropna()
                    if r.empty:
                        continue

                    vol = calc_volatility(r)
                    avg_vol = float(df["Volume"].mean())
                    liq = calc_liquidity(avg_vol)
                    risk = vol * liq

                    records.append({
                        "Ticker": sym,
                        "Obs": len(df),
                        "Volatility_%": round(vol, 3),
                        "Avg_Volume": int(avg_vol),
                        "Liquidity_Risk": round(liq, 6),
                        "Risk_Score": round(risk, 6)
                    })
                    print(f"[OK] {sym} recovered individually.")
                except Exception as e:
                    print(f"[FAIL] {sym} totally failed: {e}")

        # auto-save progress
        if records:
            df_partial = pd.DataFrame(records)
            df_partial.insert(0, "AsOf", datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"))
            df_partial.to_csv(args.out, index=False)
            print(f"[AUTO-SAVE] {len(df_partial)} rows written to {args.out}")

        # cooldown between batches
        sleep(random.uniform(6, 10))

    # final save
    if not records:
        print("[ERROR] No valid data retrieved.")
        sys.exit(1)

    df = pd.DataFrame(records).sort_values("Risk_Score", ascending=False).reset_index(drop=True)
    df.insert(0, "AsOf", datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"))
    
    # add qnn predictions if requested and available
    if args.qnn and QNN_AVAILABLE:
        print("\n[QNN] Generating quantum risk predictions...")
        qnn_predictions = predict_qnn_risk(df, args.qnn_model)
        if qnn_predictions is not None:
            df["QNN_Risk_Trend"] = qnn_predictions
            print(f"[QNN] Added quantum predictions to {len(qnn_predictions)} stocks")
        else:
            print("[QNN] Skipping quantum predictions due to model issues")
    elif args.qnn and not QNN_AVAILABLE:
        print("[WARN] QNN requested but dependencies not available. Install qiskit, qiskit-machine-learning, and torch.")
    
    df.to_csv(args.out, index=False)
    print(f"\n[✅ DONE] Saved {len(df)} rows → {args.out}")
    print(df.head(10).to_string(index=False))


# entry point
if __name__ == "__main__":
    main()
