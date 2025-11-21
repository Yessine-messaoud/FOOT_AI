"""
compare_models.py — Compare baseline vs tuned model

Loads both models and evaluates on test set.
Generates comparison metrics and visualization.

Usage:
    python compare_models.py
"""

import os
import sys
import numpy as np
import pandas as pd
import warnings
from pathlib import Path
from datetime import datetime

warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Import utilities
from model import create_injury_dataset, clean_injury_data, engineer_features

# ============================================================================
# CONFIGURATION
# ============================================================================

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'outputs' / 'players_cleaned.csv'
MODELS_DIR = ROOT / 'models'

# ============================================================================
# FUNCTIONS
# ============================================================================

def load_and_prepare_data():
    """Load data and split into train/test."""
    if not DATA_PATH.exists():
        print(f"Error: {DATA_PATH} not found.")
        sys.exit(1)
    
    df = pd.read_csv(DATA_PATH)
    df = clean_injury_data(df)
    X, y, scaler, encoders = engineer_features(df)
    
    # Split into train (70%) and test (30%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    return X_train, X_test, y_train, y_test, scaler, encoders

def load_model(model_path, compile=False):
    """Load Keras model safely."""
    try:
        model = keras.models.load_model(model_path, compile=compile)
        return model
    except Exception as e:
        print(f"Error loading {model_path}: {e}")
        return None

def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Evaluate model on test set."""
    if model is None:
        return None
    
    y_pred = model.predict(X_test, verbose=0).flatten()
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    median_ae = median_absolute_error(y_test, y_pred)
    
    metrics = {
        'Model': model_name,
        'MAE (days)': mae,
        'RMSE (days)': rmse,
        'Median AE (days)': median_ae,
        'R² Score': r2,
        'Predictions': y_pred,
        'Actuals': y_test
    }
    
    print(f"\n{model_name} — Test Set Performance:")
    print(f"  MAE:          {mae:.4f} days")
    print(f"  RMSE:         {rmse:.4f} days")
    print(f"  Median AE:    {median_ae:.4f} days")
    print(f"  R² Score:     {r2:.4f}")
    
    return metrics

def plot_comparison(baseline_metrics, tuned_metrics):
    """Plot comparison between baseline and tuned models."""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Baseline vs Tuned Model Comparison', fontsize=16, fontweight='bold')
    
    # 1. Metric comparison
    ax = axes[0, 0]
    metrics_names = ['MAE (days)', 'RMSE (days)', 'Median AE (days)']
    baseline_vals = [baseline_metrics[m] for m in metrics_names]
    tuned_vals = [tuned_metrics[m] for m in metrics_names]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    ax.bar(x - width/2, baseline_vals, width, label='Baseline', alpha=0.8)
    ax.bar(x + width/2, tuned_vals, width, label='Tuned', alpha=0.8)
    ax.set_ylabel('Error (days)')
    ax.set_title('Error Metrics Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, rotation=15, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # 2. Residuals (baseline)
    ax = axes[0, 1]
    residuals_baseline = baseline_metrics['Actuals'] - baseline_metrics['Predictions']
    ax.scatter(baseline_metrics['Predictions'], residuals_baseline, alpha=0.5, s=20)
    ax.axhline(y=0, color='r', linestyle='--', lw=2)
    ax.set_xlabel('Predicted Recovery (days)')
    ax.set_ylabel('Residuals (days)')
    ax.set_title('Baseline — Residuals vs Predictions')
    ax.grid(alpha=0.3)
    
    # 3. Residuals (tuned)
    ax = axes[1, 0]
    residuals_tuned = tuned_metrics['Actuals'] - tuned_metrics['Predictions']
    ax.scatter(tuned_metrics['Predictions'], residuals_tuned, alpha=0.5, s=20, color='orange')
    ax.axhline(y=0, color='r', linestyle='--', lw=2)
    ax.set_xlabel('Predicted Recovery (days)')
    ax.set_ylabel('Residuals (days)')
    ax.set_title('Tuned — Residuals vs Predictions')
    ax.grid(alpha=0.3)
    
    # 4. Prediction distribution
    ax = axes[1, 1]
    ax.hist(baseline_metrics['Actuals'], bins=30, alpha=0.5, label='Actuals', edgecolor='black')
    ax.hist(baseline_metrics['Predictions'], bins=30, alpha=0.5, label='Baseline Pred', edgecolor='black')
    ax.hist(tuned_metrics['Predictions'], bins=30, alpha=0.5, label='Tuned Pred', edgecolor='black')
    ax.set_xlabel('Recovery Time (days)')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution — Actuals vs Predictions')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    # Save
    output_path = ROOT / 'outputs' / 'model_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved comparison plot to: {output_path}")
    
    plt.close()

def create_comparison_report(baseline_metrics, tuned_metrics):
    """Create text report comparing models."""
    
    report = f"""
{'='*70}
MODEL COMPARISON REPORT
{'='*70}

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

BASELINE MODEL (nn_recovery.h5)
{'-'*70}
  MAE:           {baseline_metrics['MAE (days)']:.4f} days
  RMSE:          {baseline_metrics['RMSE (days)']:.4f} days
  Median AE:     {baseline_metrics['Median AE (days)']:.4f} days
  R² Score:      {baseline_metrics['R² Score']:.4f}

TUNED MODEL (nn_recovery_tuned.h5)
{'-'*70}
  MAE:           {tuned_metrics['MAE (days)']:.4f} days
  RMSE:          {tuned_metrics['RMSE (days)']:.4f} days
  Median AE:     {tuned_metrics['Median AE (days)']:.4f} days
  R² Score:      {tuned_metrics['R² Score']:.4f}

IMPROVEMENT
{'-'*70}
  MAE Delta:     {baseline_metrics['MAE (days)'] - tuned_metrics['MAE (days)']:+.4f} days
  MAE % Change:  {(baseline_metrics['MAE (days)'] - tuned_metrics['MAE (days)']) / baseline_metrics['MAE (days)'] * 100:+.2f}%
  RMSE Delta:    {baseline_metrics['RMSE (days)'] - tuned_metrics['RMSE (days)']:+.4f} days
  R² Delta:      {tuned_metrics['R² Score'] - baseline_metrics['R² Score']:+.4f}

VERDICT
{'-'*70}
"""
    
    mae_improvement = baseline_metrics['MAE (days)'] - tuned_metrics['MAE (days)']
    if mae_improvement > 0.5:
        verdict = "✅ SIGNIFICANT improvement — use tuned model in production"
    elif mae_improvement > 0:
        verdict = "✓ Minor improvement — tuned model is recommended"
    else:
        verdict = "✗ No improvement — baseline model may be sufficient"
    
    report += f"  {verdict}\n\n"
    report += f"{'='*70}\n"
    
    return report

# ============================================================================
# MAIN
# ============================================================================

def main():
    print(f"\n{'='*70}")
    print("Model Comparison — Baseline vs Tuned")
    print(f"{'='*70}\n")
    
    # Load data
    print("Loading data...")
    X_train, X_test, y_train, y_test, scaler, encoders = load_and_prepare_data()
    print(f"Test set size: {len(X_test)} samples")
    
    # Load baseline model
    baseline_path = MODELS_DIR / 'nn_recovery.h5'
    tuned_path = MODELS_DIR / 'nn_recovery_tuned.h5'
    
    if not baseline_path.exists():
        print(f"Error: Baseline model not found at {baseline_path}")
        sys.exit(1)
    
    if not tuned_path.exists():
        print(f"Error: Tuned model not found at {tuned_path}")
        print("Run: python tune_nn.py first")
        sys.exit(1)
    
    print(f"\nLoading models...")
    baseline_model = load_model(baseline_path, compile=False)
    tuned_model = load_model(tuned_path, compile=False)
    
    if baseline_model is None or tuned_model is None:
        sys.exit(1)
    
    # Evaluate
    baseline_metrics = evaluate_model(baseline_model, X_test, y_test, "Baseline Model")
    tuned_metrics = evaluate_model(tuned_model, X_test, y_test, "Tuned Model")
    
    # Compare
    print(f"\n{'='*70}")
    print("COMPARISON")
    print(f"{'='*70}")
    mae_diff = baseline_metrics['MAE (days)'] - tuned_metrics['MAE (days)']
    mae_pct = mae_diff / baseline_metrics['MAE (days)'] * 100
    print(f"MAE Improvement: {mae_diff:.4f} days ({mae_pct:+.2f}%)")
    
    # Plot
    plot_comparison(baseline_metrics, tuned_metrics)
    
    # Report
    report = create_comparison_report(baseline_metrics, tuned_metrics)
    print(report)
    
    # Save report
    report_path = ROOT / 'outputs' / 'model_comparison_report.txt'
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"Saved report to: {report_path}")

if __name__ == '__main__':
    main()
