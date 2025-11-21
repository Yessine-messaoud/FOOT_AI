"""
tune_nn.py — Hyperparameter tuning for Neural Network using Optuna

Optimizes: learning_rate, batch_size, layers, dropout, L2 regularization
Uses K-Fold CV to evaluate each trial.
Saves best model and hyperparameters for retraining.

Usage:
    python tune_nn.py                    # Default: 20 trials, quick study
    python tune_nn.py --n-trials 50      # More thorough search
    python tune_nn.py --sampler tpe      # Use TPE sampler (more efficient)
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import warnings
import json
from pathlib import Path
from datetime import datetime

# Suppress warnings
warnings.filterwarnings('ignore')
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow import keras
from keras import layers, regularizers, callbacks
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler, RandomSampler

# Import model utilities
from model import create_injury_dataset, clean_injury_data, engineer_features, RecoveryTimePredictor
import joblib

# ============================================================================
# CONFIGURATION
# ============================================================================

ROOT = Path(__file__).resolve().parent
# Use injury_level from powerbi exports (has recovery_days) or fallback to player dataset
DATA_PATH = ROOT / 'outputs' / 'powerbi' / 'injury_level.csv'
if not DATA_PATH.exists():
    DATA_PATH = ROOT / 'outputs' / 'injuries_with_recovery.csv'
if not DATA_PATH.exists():
    DATA_PATH = ROOT / 'outputs' / 'players_cleaned.csv'

MODELS_DIR = ROOT / 'models'
MODELS_DIR.mkdir(exist_ok=True)

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# ============================================================================
# DATA LOADING & PREPROCESSING
# ============================================================================

def load_and_prepare_data():
    """Load and prepare data for tuning from injury_level.csv directly."""
    if not DATA_PATH.exists():
        print(f"Error: No suitable data found. Tried:")
        print(f"  - {ROOT / 'outputs' / 'powerbi' / 'injury_level.csv'}")
        print(f"  - {ROOT / 'outputs' / 'injuries_with_recovery.csv'}")
        print(f"  - {ROOT / 'outputs' / 'players_cleaned.csv'}")
        print(f"\nRun: python powerbi_export.py first")
        sys.exit(1)
    
    print(f"Loading data from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    
    print(f"Dataset shape: {df.shape}")
        # Sample for faster tuning (use 1000 random records instead of all)
        if len(df) > 1000:
            df = df.sample(n=1000, random_state=RANDOM_SEED)
            print(f"Sampled to: {df.shape} for faster tuning")
    
    print(f"Columns: {df.columns.tolist()}")
    
    # Verify required columns
    if 'recovery_days' not in df.columns:
        print("ERROR: Dataset must have 'recovery_days' column")
        sys.exit(1)
    
    # Target
    y = df['recovery_days'].values
    print(f"Target (recovery_days) — Mean: {y.mean():.2f}, Std: {y.std():.2f}, Min: {y.min():.2f}, Max: {y.max():.2f}")
    
    # Features: numeric columns only
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    # Remove target from features
    if 'recovery_days' in numeric_cols:
        numeric_cols.remove('recovery_days')
    
    print(f"Numeric features: {numeric_cols}")
    
    # Handle missing values
    X = df[numeric_cols].fillna(df[numeric_cols].median())
    
    # Encode categorical columns
    categorical_cols = ['injury_type', 'role', 'foot', 'country']
    encoders = {}
    for col in categorical_cols:
        if col in df.columns:
            df[col] = df[col].fillna('Unknown')
            # Simple label encoding
            unique_vals = df[col].unique()
            encoder = {v: i for i, v in enumerate(unique_vals)}
            encoders[col] = encoder
            X[col] = df[col].map(encoder)
    
    # Combine numeric and encoded categorical
    feature_cols = numeric_cols + [col for col in categorical_cols if col in df.columns]
    X = X[feature_cols].values
    
    # Scale features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    return X, y, scaler, encoders

# ============================================================================
# OPTUNA OBJECTIVE FUNCTION
# ============================================================================

def create_model(trial, input_dim, l2_strength=0.0):
    """Create NN model with trial-suggested hyperparameters."""
    
    # Hyperparameters to tune
    n_layers = trial.suggest_int('n_layers', 2, 5)
    first_units = trial.suggest_int('first_units', 64, 256, step=32)
    dropout_rate = trial.suggest_float('dropout_rate', 0.0, 0.5)
    learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
    l2_reg = trial.suggest_float('l2_reg', 1e-6, 1e-3, log=True) if l2_strength > 0 else 0.0
    
    # Build model
    model = keras.Sequential()
    model.add(layers.Input(shape=(input_dim,)))
    
    # Hidden layers (decreasing units)
    units = first_units
    for i in range(n_layers):
        model.add(layers.Dense(
            units,
            activation='relu',
            kernel_regularizer=regularizers.l2(l2_reg) if l2_reg > 0 else None
        ))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(dropout_rate))
        units = max(32, units // 2)  # Decrease units progressively
    
    # Output layer
    model.add(layers.Dense(1))
    
    # Compile
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mae', metrics=['mae'])
    
    return model, {
        'learning_rate': learning_rate,
        'n_layers': n_layers,
        'first_units': first_units,
        'dropout_rate': dropout_rate,
        'l2_reg': l2_reg
    }

def objective(trial, X, y, n_splits=5, epochs=50, batch_size=None):
    """Objective function for Optuna."""
    
    # Suggest batch size if not fixed
    if batch_size is None:
        batch_size = trial.suggest_int('batch_size', 8, 64, step=8)
    
    # K-Fold CV
    kfold = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    cv_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
        X_train_fold, X_val_fold = X[train_idx], X[val_idx]
        y_train_fold, y_val_fold = y[train_idx], y[val_idx]
        
        # Create model
        model, params = create_model(trial, X_train_fold.shape[1])
        
        # Early stopping
        early_stop = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=0
        )
        
        # Train
        model.fit(
            X_train_fold, y_train_fold,
            validation_data=(X_val_fold, y_val_fold),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=0
        )
        
        # Evaluate
        y_pred = model.predict(X_val_fold, verbose=0).flatten()
        mae = mean_absolute_error(y_val_fold, y_pred)
        cv_scores.append(mae)
        
        # Report intermediate value for pruning
        trial.report(mae, fold)
        
        # Prune trial if not promising
        if trial.should_prune():
            raise optuna.TrialPruned()
        
        # Cleanup
        del model
        keras.backend.clear_session()
    
    mean_cv_mae = np.mean(cv_scores)
    print(f"  Trial {trial.number}: MAE={mean_cv_mae:.4f} (std={np.std(cv_scores):.4f})")
    
    return mean_cv_mae

# ============================================================================
# MAIN TUNING FUNCTION
# ============================================================================

def tune_hyperparameters(X, y, n_trials=20, sampler='tpe', n_splits=5, epochs=50):
    """Run hyperparameter tuning with Optuna."""
    
    print(f"\n{'='*70}")
    print(f"Hyperparameter Tuning — Optuna")
    print(f"{'='*70}")
    print(f"Trials: {n_trials} | Sampler: {sampler} | K-Fold: {n_splits} | Epochs: {epochs}")
    print(f"{'='*70}\n")
    
    # Create sampler
    if sampler == 'tpe':
        sampler = TPESampler(seed=RANDOM_SEED)
    else:
        sampler = RandomSampler(seed=RANDOM_SEED)
    
    # Create study
    study = optuna.create_study(
        direction='minimize',
        sampler=sampler,
        pruner=MedianPruner(n_startup_trials=5)
    )
    
    # Optimize
    study.optimize(
        lambda trial: objective(trial, X, y, n_splits=n_splits, epochs=epochs),
        n_trials=n_trials,
        show_progress_bar=True
    )
    
    # Best trial
    best_trial = study.best_trial
    print(f"\n{'='*70}")
    print(f"Best Trial: #{best_trial.number}")
    print(f"Best MAE (CV): {best_trial.value:.4f}")
    print(f"{'='*70}\n")
    print("Best Hyperparameters:")
    for key, value in best_trial.params.items():
        print(f"  {key:20s} = {value}")
    
    return study, best_trial

# ============================================================================
# RETRAIN & SAVE BEST MODEL
# ============================================================================

def retrain_best_model(X, y, best_params, epochs=100):
    """Retrain best model on full data."""
    
    print(f"\nRetraining best model on full dataset ({len(X)} samples)...")
    
    # Create model with best params
    input_dim = X.shape[1]
    model = keras.Sequential()
    model.add(layers.Input(shape=(input_dim,)))
    
    n_layers = best_params['n_layers']
    first_units = best_params['first_units']
    dropout_rate = best_params['dropout_rate']
    learning_rate = best_params['learning_rate']
    l2_reg = best_params.get('l2_reg', 0.0)
    batch_size = best_params.get('batch_size', 32)
    
    units = first_units
    for i in range(n_layers):
        model.add(layers.Dense(
            units,
            activation='relu',
            kernel_regularizer=regularizers.l2(l2_reg) if l2_reg > 0 else None
        ))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(dropout_rate))
        units = max(32, units // 2)
    
    model.add(layers.Dense(1))
    
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mae', metrics=['mae'])
    
    # Train on full data
    early_stop = callbacks.EarlyStopping(
        monitor='loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    model.fit(
        X, y,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1
    )
    
    return model

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Hyperparameter tuning for NN model')
    parser.add_argument('--n-trials', type=int, default=20, help='Number of trials (default: 20)')
    parser.add_argument('--sampler', choices=['tpe', 'random'], default='tpe', help='Sampler type (default: tpe)')
    parser.add_argument('--n-splits', type=int, default=5, help='K-Fold splits (default: 5)')
    parser.add_argument('--epochs', type=int, default=50, help='Epochs per trial (default: 50)')
    parser.add_argument('--quick', action='store_true', help='Quick run: 5 trials, 3 folds, 20 epochs')
    
    args = parser.parse_args()
    
    # Adjust for quick mode
    if args.quick:
        args.n_trials = 3
        args.n_splits = 2
        args.epochs = 10
        print("Quick mode: 3 trials, 2-fold CV, 10 epochs")
    
    # Load data
    X, y, scaler, encoders = load_and_prepare_data()
    
    # Run tuning
    study, best_trial = tune_hyperparameters(
        X, y,
        n_trials=args.n_trials,
        sampler=args.sampler,
        n_splits=args.n_splits,
        epochs=args.epochs
    )
    
    # Save best hyperparameters
    best_params = best_trial.params
    params_path = MODELS_DIR / 'best_hyperparams.json'
    with open(params_path, 'w') as f:
        json.dump(best_params, f, indent=2)
    print(f"\nSaved best hyperparameters to: {params_path}")
    
    # Retrain best model on full data
    print("\n" + "="*70)
    best_model = retrain_best_model(X, y, best_params, epochs=50)
    
    # Save model
    model_path = MODELS_DIR / 'nn_recovery_tuned.h5'
    best_model.save(model_path)
    print(f"\nSaved tuned model to: {model_path}")
    
    # Save scaler & encoders (for inference)
    scaler_path = MODELS_DIR / 'scaler_tuned.pkl'
    encoders_path = MODELS_DIR / 'encoders_tuned.pkl'
    joblib.dump(scaler, scaler_path)
    joblib.dump(encoders, encoders_path)
    print(f"Saved scaler to: {scaler_path}")
    print(f"Saved encoders to: {encoders_path}")
    
    # Summary
    print(f"\n{'='*70}")
    print("TUNING COMPLETE")
    print(f"{'='*70}")
    print(f"Best CV MAE: {best_trial.value:.4f} days")
    print(f"Baseline MAE: 13.17 days")
    print(f"Improvement: {13.17 - best_trial.value:.2f} days ({(13.17 - best_trial.value) / 13.17 * 100:.1f}%)")
    print(f"{'='*70}\n")
    
    # Print optimization history
    print("Trials history (last 10):")
    trials_df = study.trials_dataframe().tail(10)
    print(trials_df[['number', 'value', 'state']].to_string())

if __name__ == '__main__':
    main()
