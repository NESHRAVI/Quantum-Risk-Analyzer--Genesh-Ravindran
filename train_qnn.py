#!/usr/bin/env python3
"""
QNN Training Automation Script
Automatically trains a quantum neural network on the latest risk analysis data.
"""

import argparse
import os
import sys
from datetime import datetime
import subprocess

# Import the QNN training functions from quantum_model.py
try:
    from quantum_model import train_demo, build_features
    QNN_AVAILABLE = True
except ImportError as e:
    print(f"[ERROR] QNN dependencies not available: {e}")
    print("Install with: pip install qiskit qiskit-machine-learning torch")
    QNN_AVAILABLE = False
    sys.exit(1)

def check_data_exists(csv_path: str) -> bool:
    """Check if the risk analysis data exists and is recent"""
    if not os.path.exists(csv_path):
        print(f"[ERROR] Data file not found: {csv_path}")
        print("Run 'python analyzer.py' first to generate data.")
        return False
    
    # Check if file is recent (within last 7 days)
    file_time = os.path.getmtime(csv_path)
    current_time = datetime.now().timestamp()
    days_old = (current_time - file_time) / (24 * 3600)
    
    if days_old > 7:
        print(f"[WARN] Data file is {days_old:.1f} days old. Consider updating with 'python analyzer.py'")
    
    return True

def validate_data_quality(csv_path: str, min_samples: int = 50) -> bool:
    """Validate that the data has enough samples for training"""
    try:
        import pandas as pd
        df = pd.read_csv(csv_path)
        
        if len(df) < min_samples:
            print(f"[ERROR] Insufficient data: {len(df)} samples (need at least {min_samples})")
            return False
        
        required_cols = ["Volatility_%", "Avg_Volume", "Liquidity_Risk", "Risk_Score"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"[ERROR] Missing required columns: {missing_cols}")
            return False
        
        print(f"[INFO] Data validation passed: {len(df)} samples, all required columns present")
        return True
        
    except Exception as e:
        print(f"[ERROR] Data validation failed: {e}")
        return False

def train_qnn_model(csv_path: str, epochs: int = 20, lr: float = 0.01, 
                   batch_size: int = 32, top_k: int = 200, 
                   model_path: str = "data/qnn_demo.pt") -> bool:
    """Train the QNN model with error handling"""
    try:
        print(f"[INFO] Starting QNN training...")
        print(f"  - Data: {csv_path}")
        print(f"  - Epochs: {epochs}")
        print(f"  - Learning Rate: {lr}")
        print(f"  - Batch Size: {batch_size}")
        print(f"  - Top K samples: {top_k}")
        print(f"  - Model output: {model_path}")
        
        # Create output directory
        os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
        
        # Train the model
        train_demo(
            csv_path=csv_path,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            top_k=top_k,
            out_path=model_path
        )
        
        print(f"[SUCCESS] QNN model trained and saved to {model_path}")
        return True
        
    except Exception as e:
        print(f"[ERROR] QNN training failed: {e}")
        return False

def test_model_predictions(model_path: str, csv_path: str) -> bool:
    """Test the trained model with a few predictions"""
    try:
        from quantum_model import predict_one
        print(f"[INFO] Testing model predictions...")
        predict_one(csv_path, weights=model_path, top_k=5)
        return True
    except Exception as e:
        print(f"[ERROR] Model testing failed: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Automated QNN Training for Risk Analysis")
    parser.add_argument("--csv", type=str, default="data/stock_risk_analysis.csv", 
                       help="Path to risk analysis CSV")
    parser.add_argument("--model", type=str, default="data/qnn_demo.pt", 
                       help="Output path for trained model")
    parser.add_argument("--epochs", type=int, default=20, 
                       help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.01, 
                       help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=32, 
                       help="Batch size for training")
    parser.add_argument("--top-k", type=int, default=200, 
                       help="Number of top samples to use for training")
    parser.add_argument("--skip-validation", action="store_true", 
                       help="Skip data validation checks")
    parser.add_argument("--test-only", action="store_true", 
                       help="Only test existing model, don't train")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("QUANTUM NEURAL NETWORK TRAINING AUTOMATION")
    print("=" * 60)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Check QNN availability
    if not QNN_AVAILABLE:
        print("[ERROR] QNN dependencies not available")
        sys.exit(1)
    
    # Test mode - only test existing model
    if args.test_only:
        if not os.path.exists(args.model):
            print(f"[ERROR] Model file not found: {args.model}")
            sys.exit(1)
        
        if test_model_predictions(args.model, args.csv):
            print("[SUCCESS] Model testing completed successfully")
            sys.exit(0)
        else:
            sys.exit(1)
    
    # Validate data
    if not args.skip_validation:
        if not check_data_exists(args.csv):
            sys.exit(1)
        
        if not validate_data_quality(args.csv):
            sys.exit(1)
    
    # Train the model
    if train_qnn_model(
        csv_path=args.csv,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        top_k=args.top_k,
        model_path=args.model
    ):
        # Test the trained model
        if test_model_predictions(args.model, args.csv):
            print()
            print("=" * 60)
            print("TRAINING COMPLETED SUCCESSFULLY!")
            print("=" * 60)
            print(f"Model saved to: {args.model}")
            print(f"Ready for use with: python analyzer.py --qnn")
            print(f"Or in dashboard: Enable QNN predictions")
        else:
            print("[WARN] Training completed but model testing failed")
    else:
        print("[ERROR] Training failed")
        sys.exit(1)

if __name__ == "__main__":
    main()
