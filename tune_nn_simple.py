"""
tune_nn_simple.py — Fast hyperparameter tuning for Neural Network using Optuna

Optimizes 6 hyperparameters using K-Fold CV on a sampled dataset for speed.
Much faster than full tuning, suitable for quick validation.

Usage:
    python tune_nn_simple.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import warnings
from pathlib import Path
import joblib

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from keras import layers, regularizers, callbacks
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler

# ============================================================================
# CONFIG
# ============================================================================
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / 'outputs' / 'powerbi' / 'injury_level.csv'
MODELS_DIR = ROOT / 'models'
MODELS_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ============================================================================
# DATA LOADING
# ============================================================================
def load_data():
    """Load injury_level.csv and prepare features."""
    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    
    # Sample for speed (use 1000 records)
    if len(df) > 1000:
        df = df.sample(n=1000, random_state=RANDOM_SEED)
        print(f"Sampled to 1000 records for faster tuning")
    
    print(f"Dataset shape: {df.shape}")
    
    # Target
    y = df['recovery_days'].values
    print(f"Target — Mean: {y.mean():.2f}, Std: {y.std():.2f}")
    
    # Numeric features only
    numeric_cols = ['age', 'weight', 'height', 'bmi', 'player_id', 'club_value']
    X = df[numeric_cols].fillna(df[numeric_cols].median()).values
    
    # Scale
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    print(f"Features shape: {X.shape}")
    return X, y, scaler

# ============================================================================
# MODEL & TUNING
# ============================================================================
def create_model(trial, input_dim):
    """Create NN model with trial hyperparameters."""
    n_layers = trial.suggest_int('n_layers', 2, 4)
    first_units = trial.suggest_int('first_units', 64, 200, step=32)
    dropout_rate = trial.suggest_float('dropout_rate', 0.0, 0.4)
    learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
    
    model = keras.Sequential()
    model.add(layers.Input(shape=(input_dim,)))
    
    units = first_units
    for i in range(n_layers):
        model.add(layers.Dense(units, activation='relu'))
        model.add(layers.Dropout(dropout_rate))
        units = max(32, units // 2)
    
    model.add(layers.Dense(1))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss='mse', metrics=['mae'])
    return model

def objective(trial, X, y):
    """Objective function for Optuna."""
    kfold = KFold(n_splits=2, shuffle=True, random_state=RANDOM_SEED)
    mae_scores = []
    
    for train_idx, val_idx in kfold.split(X):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model = create_model(trial, X.shape[1])
        
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True
        )
        
        model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=10, batch_size=32,
            callbacks=[early_stop],
            verbose=0
        )
        
        y_pred = model.predict(X_val, verbose=0)
        mae = mean_absolute_error(y_val, y_pred)
        mae_scores.append(mae)
    
    return np.mean(mae_scores)

# ============================================================================
# MAIN
# ============================================================================
def main():
    print("="*60)
    print("QUICK HYPERPARAMETER TUNING (Optuna)")
    print("="*60)
    
    # Load data
    X, y, scaler = load_data()
    
    # Create study
    sampler = TPESampler(seed=RANDOM_SEED)
    pruner = MedianPruner()
    study = optuna.create_study(
        direction='minimize',
        sampler=sampler,
        pruner=pruner
    )
    
    # Optimize
    print("\nStarting optimization (3 trials)...")
    study.optimize(lambda trial: objective(trial, X, y), n_trials=3, show_progress_bar=True)
    
    # Best trial
    best_trial = study.best_trial
    best_params = best_trial.params
    
    print(f"\n{'='*60}")
    print("BEST TRIAL")
    print(f"{'='*60}")
    print(f"Validation MAE: {best_trial.value:.4f} days")
    print(f"Parameters:")
    for key, val in best_params.items():
        print(f"  {key}: {val}")
    
    # Save
    params_path = MODELS_DIR / 'best_hyperparams_quick.json'
    with open(params_path, 'w') as f:
        json.dump(best_params, f, indent=2)
    print(f"\nSaved to {params_path}")
    
    # Retrain on full data
    print("\nRetraining on full dataset...")
    X_full, y_full, _ = load_data()
    model = create_model(best_trial, X_full.shape[1])
    
    model.fit(
        X_full, y_full,
        epochs=30, batch_size=32,
        validation_split=0.2,
        verbose=1
    )
    
    # Save model
    model_path = MODELS_DIR / 'nn_recovery_tuned.h5'
    model.save(model_path)
    print(f"Saved tuned model to {model_path}")
    
    # Save scaler
    scaler_path = MODELS_DIR / 'scaler_tuned.pkl'
    joblib.dump(scaler, scaler_path)
    print(f"Saved scaler to {scaler_path}")
    
    print(f"\n{'='*60}")
    print("TUNING COMPLETE!")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
