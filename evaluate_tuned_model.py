"""
evaluate_tuned_model.py — Evaluate tuned model performance

Compares the tuned model against baseline on full test set.
"""

import os
import sys
import numpy as np
import pandas as pd
import warnings
from pathlib import Path
import joblib

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import keras
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'outputs' / 'powerbi' / 'injury_level.csv'
MODELS_DIR = ROOT / 'models'

def evaluate():
    """Evaluate tuned model on full dataset."""
    print("="*60)
    print("EVALUATING TUNED MODEL")
    print("="*60)
    
    # Load data
    print("\nLoading full dataset...")
    df = pd.read_csv(DATA_PATH)
    print(f"Dataset: {len(df)} records")
    
    y_full = df['recovery_days'].values
    
    # Features
    numeric_cols = ['age', 'weight', 'height', 'bmi', 'player_id', 'club_value']
    X_full = df[numeric_cols].fillna(df[numeric_cols].median()).values
    
    # Scale
    scaler_path = MODELS_DIR / 'scaler_tuned.pkl'
    scaler = joblib.load(scaler_path)
    X_full = scaler.transform(X_full)
    
    # Load tuned model
    model_path = MODELS_DIR / 'nn_recovery_tuned.h5'
    model = keras.models.load_model(model_path, compile=False)
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    print(f"\nTuned model architecture:")
    model.summary()
    
    # Predictions
    print(f"\nGenerating predictions...")
    y_pred = model.predict(X_full, verbose=0).flatten()
    
    # Metrics
    mae = mean_absolute_error(y_full, y_pred)
    rmse = np.sqrt(mean_squared_error(y_full, y_pred))
    r2 = r2_score(y_full, y_pred)
    
    print(f"\n{'='*60}")
    print("RESULTS (Full Dataset)")
    print(f"{'='*60}")
    print(f"MAE:  {mae:.4f} days")
    print(f"RMSE: {rmse:.4f} days")
    print(f"R²:   {r2:.4f}")
    
    print(f"\n{'='*60}")
    print("COMPARISON vs BASELINE")
    print(f"{'='*60}")
    baseline_mae = 13.17
    improvement = baseline_mae - mae
    improvement_pct = (improvement / baseline_mae) * 100
    
    print(f"Baseline MAE:    {baseline_mae:.4f} days")
    print(f"Tuned MAE:       {mae:.4f} days")
    print(f"Improvement:     {improvement:.4f} days ({improvement_pct:+.1f}%)")
    
    if improvement > 0:
        print(f"[SUCCESS] Model improved!")
    else:
        print(f"[INFO] Model needs further tuning")
    
    print(f"{'='*60}\n")

if __name__ == '__main__':
    evaluate()
