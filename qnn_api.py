#!/usr/bin/env python3
"""
QNN Prediction API
Simple REST API for real-time quantum neural network risk predictions.
"""

import os
import json
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from datetime import datetime
import logging

# Optional QNN imports
try:
    import torch
    import torch.nn as nn
    from qiskit.circuit.library import ZZFeatureMap, TwoLocal
    from qiskit_machine_learning.neural_networks import EstimatorQNN
    from qiskit_machine_learning.connectors import TorchConnector
    QNN_AVAILABLE = True
except ImportError:
    QNN_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Global model cache
qnn_model = None
model_loaded = False

class QRiskQNN(nn.Module):
    """Quantum Neural Network for risk trend prediction"""
    def __init__(self, n_qubits=4, reps=2):
        super().__init__()
        # Increased repetitions for more expressiveness
        feature_map = ZZFeatureMap(n_qubits, reps=reps)
        ansatz = TwoLocal(n_qubits, rotation_blocks='ry', entanglement_blocks='cz', reps=reps)
        qnn = EstimatorQNN(
            circuit=feature_map.compose(ansatz),
            input_params=feature_map.parameters,
            weight_params=ansatz.parameters
        )
        self.q = TorchConnector(qnn)
        # Added hidden layer for more capacity
        self.fc1 = nn.Linear(1, 4)
        self.fc2 = nn.Linear(4, 1)
        self.relu = nn.ReLU()
        self.sig = nn.Sigmoid()

    def forward(self, x):
        qout = self.q(x)
        h = self.relu(self.fc1(qout))
        out = self.sig(self.fc2(h))
        return out

def load_model(model_path="data/qnn_demo.pt"):
    """Load the QNN model"""
    global qnn_model, model_loaded
    
    if not QNN_AVAILABLE:
        logger.error("QNN dependencies not available")
        return False
    
    if not os.path.exists(model_path):
        logger.error(f"Model file not found: {model_path}")
        return False
    
    try:
        qnn_model = QRiskQNN()
        qnn_model.load_state_dict(torch.load(model_path, map_location="cpu"))
        qnn_model.eval()
        model_loaded = True
        logger.info(f"QNN model loaded successfully from {model_path}")
        return True
    except Exception as e:
        logger.error(f"Failed to load QNN model: {e}")
        return False

def prepare_features(volatility, avg_volume, liquidity_risk, risk_score):
    """Prepare features for QNN prediction"""
    # Normalize features (simplified - in production, use saved normalization parameters)
    features = np.array([volatility, np.log1p(avg_volume), liquidity_risk, risk_score], dtype=np.float32)
    
    # Simple normalization (in production, use proper scaling)
    features = (features - features.mean()) / (features.std() + 1e-6)
    features = features * np.pi  # scale for quantum angles
    
    return torch.tensor(features.reshape(1, -1), dtype=torch.float32)

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "qnn_available": QNN_AVAILABLE,
        "model_loaded": model_loaded
    })

@app.route('/predict', methods=['POST'])
def predict_risk():
    """Predict risk trend for a single stock"""
    if not QNN_AVAILABLE:
        return jsonify({"error": "QNN dependencies not available"}), 500
    
    if not model_loaded:
        return jsonify({"error": "QNN model not loaded"}), 500
    
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['volatility', 'avg_volume', 'liquidity_risk', 'risk_score']
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing required field: {field}"}), 400
        
        # Extract features
        volatility = float(data['volatility'])
        avg_volume = float(data['avg_volume'])
        liquidity_risk = float(data['liquidity_risk'])
        risk_score = float(data['risk_score'])
        
        # Prepare features
        features = prepare_features(volatility, avg_volume, liquidity_risk, risk_score)
        
        # Make prediction
        with torch.no_grad():
            prediction = qnn_model(features).item()
        
        return jsonify({
            "qnn_risk_trend": prediction,
            "timestamp": datetime.now().isoformat(),
            "input_features": {
                "volatility": volatility,
                "avg_volume": avg_volume,
                "liquidity_risk": liquidity_risk,
                "risk_score": risk_score
            }
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """Predict risk trends for multiple stocks"""
    if not QNN_AVAILABLE:
        return jsonify({"error": "QNN dependencies not available"}), 500
    
    if not model_loaded:
        return jsonify({"error": "QNN model not loaded"}), 500
    
    try:
        data = request.get_json()
        
        if 'stocks' not in data:
            return jsonify({"error": "Missing 'stocks' field"}), 400
        
        stocks = data['stocks']
        if not isinstance(stocks, list):
            return jsonify({"error": "'stocks' must be a list"}), 400
        
        results = []
        
        for i, stock in enumerate(stocks):
            try:
                # Validate required fields
                required_fields = ['ticker', 'volatility', 'avg_volume', 'liquidity_risk', 'risk_score']
                for field in required_fields:
                    if field not in stock:
                        return jsonify({"error": f"Stock {i}: Missing required field: {field}"}), 400
                
                # Extract features
                volatility = float(stock['volatility'])
                avg_volume = float(stock['avg_volume'])
                liquidity_risk = float(stock['liquidity_risk'])
                risk_score = float(stock['risk_score'])
                
                # Prepare features
                features = prepare_features(volatility, avg_volume, liquidity_risk, risk_score)
                
                # Make prediction
                with torch.no_grad():
                    prediction = qnn_model(features).item()
                
                results.append({
                    "ticker": stock['ticker'],
                    "qnn_risk_trend": prediction,
                    "input_features": {
                        "volatility": volatility,
                        "avg_volume": avg_volume,
                        "liquidity_risk": liquidity_risk,
                        "risk_score": risk_score
                    }
                })
                
            except Exception as e:
                logger.error(f"Error processing stock {i}: {e}")
                results.append({
                    "ticker": stock.get('ticker', f'stock_{i}'),
                    "error": str(e)
                })
        
        return jsonify({
            "predictions": results,
            "timestamp": datetime.now().isoformat(),
            "total_stocks": len(stocks)
        })
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/predict_csv', methods=['POST'])
def predict_csv():
    """Predict risk trends from CSV data"""
    if not QNN_AVAILABLE:
        return jsonify({"error": "QNN dependencies not available"}), 500
    
    if not model_loaded:
        return jsonify({"error": "QNN model not loaded"}), 500
    
    try:
        # Check if CSV file is provided
        if 'csv_path' not in request.get_json():
            return jsonify({"error": "Missing 'csv_path' field"}), 400
        
        csv_path = request.get_json()['csv_path']
        
        if not os.path.exists(csv_path):
            return jsonify({"error": f"CSV file not found: {csv_path}"}), 400
        
        # Read CSV
        df = pd.read_csv(csv_path)
        
        # Validate required columns
        required_cols = ['Volatility_%', 'Avg_Volume', 'Liquidity_Risk', 'Risk_Score']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            return jsonify({"error": f"Missing required columns: {missing_cols}"}), 400
        
        # Prepare features for all rows
        vol = df["Volatility_%"].to_numpy(dtype=np.float32)
        logv = np.log1p(df["Avg_Volume"].clip(lower=0)).astype(np.float32)
        liq = df["Liquidity_Risk"].to_numpy(dtype=np.float32)
        score = df["Risk_Score"].to_numpy(dtype=np.float32)
        
        def norm(x):
            mu, sd = x.mean(), x.std() + 1e-6
            return (x - mu) / sd
        
        X = np.stack([norm(vol), norm(logv), norm(liq), norm(score)], axis=1)
        X = X * np.pi  # scale for quantum angles
        X_tensor = torch.tensor(X, dtype=torch.float32)
        
        # Make predictions
        with torch.no_grad():
            predictions = qnn_model(X_tensor).squeeze().numpy()
        
        # Prepare results
        results = []
        for i, (_, row) in enumerate(df.iterrows()):
            results.append({
                "ticker": row.get('Ticker', f'stock_{i}'),
                "qnn_risk_trend": float(predictions[i]),
                "original_risk_score": float(row['Risk_Score'])
            })
        
        return jsonify({
            "predictions": results,
            "timestamp": datetime.now().isoformat(),
            "total_stocks": len(results)
        })
        
    except Exception as e:
        logger.error(f"CSV prediction error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get information about the loaded model"""
    if not model_loaded:
        return jsonify({"error": "No model loaded"}), 400
    
    return jsonify({
        "model_type": "QRiskQNN",
        "architecture": {
            "feature_map": "ZZFeatureMap(4, reps=1)",
            "ansatz": "TwoLocal(4, rotation_blocks='ry', entanglement_blocks='cz', reps=1)",
            "output_activation": "Sigmoid"
        },
        "input_features": [
            "Volatility_%",
            "log1p(Avg_Volume)",
            "Liquidity_Risk", 
            "Risk_Score"
        ],
        "output": "QNN_Risk_Trend (0-1)",
        "loaded_at": datetime.now().isoformat()
    })

def main():
    """Main function to run the API server"""
    import argparse
    
    parser = argparse.ArgumentParser(description="QNN Prediction API Server")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind to")
    parser.add_argument("--port", type=int, default=5000, help="Port to bind to")
    parser.add_argument("--model", type=str, default="data/qnn_demo.pt", help="Path to QNN model")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("QNN PREDICTION API SERVER")
    print("=" * 60)
    
    if not QNN_AVAILABLE:
        print("[ERROR] QNN dependencies not available")
        print("Install with: pip install qiskit qiskit-machine-learning torch")
        return
    
    # Load the model
    if not load_model(args.model):
        print(f"[ERROR] Failed to load model from {args.model}")
        print("Train a model first with: python train_qnn.py")
        return
    
    print(f"[INFO] Starting API server on {args.host}:{args.port}")
    print(f"[INFO] Model loaded from: {args.model}")
    print()
    print("Available endpoints:")
    print("  GET  /health          - Health check")
    print("  POST /predict         - Single stock prediction")
    print("  POST /predict_batch   - Multiple stock predictions")
    print("  POST /predict_csv     - Predict from CSV file")
    print("  GET  /model_info      - Model information")
    print()
    
    app.run(host=args.host, port=args.port, debug=args.debug)

if __name__ == "__main__":
    main()
