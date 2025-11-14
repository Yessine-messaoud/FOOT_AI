"""
train_nn.py

Reproducible training pipeline for the Neural Network recovery-time model.

This script imports preprocessing helpers from `model.py`, runs a quick
K-Fold CV with a small Keras model, prints CV MAE, and saves the final
model and preprocessing objects to `models/`.

Usage (quick test):
    python train_nn.py --epochs 5 --quick

"""
import argparse
import os
import numpy as np
import joblib
import tensorflow as tf
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

# Import helper functions from model.py
from model import (
    load_player_data,
    create_injury_dataset,
    clean_injury_data,
    engineer_features,
    prepare_ml_features,
)

from keras import Sequential, layers, callbacks
from keras.optimizers import Adam


def build_model(input_dim, lr=1e-3):
    tf.keras.backend.clear_session()
    model = Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),

        layers.Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=lr), loss='mse', metrics=['mae'])
    return model


def run_cv(X, y, folds=5, epochs=50, batch_size=32, quick=False):
    kf = KFold(n_splits=folds, shuffle=True, random_state=42)
    maes = []
    fold = 0
    for train_idx, val_idx in kf.split(X):
        fold += 1
        print(f"[CV] Fold {fold}/{folds}")
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = build_model(X.shape[1])

        es = callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

        # shorten for quick runs
        if quick:
            e = min(5, epochs)
        else:
            e = epochs

        model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=e,
                  batch_size=batch_size, callbacks=[es], verbose=0)

        y_pred = model.predict(X_val, verbose=0).flatten()
        mae = mean_absolute_error(y_val, y_pred)
        maes.append(mae)
        print(f"  Fold {fold} MAE: {mae:.3f} days")

    print(f"[CV] Mean MAE: {np.mean(maes):.3f} | Std MAE: {np.std(maes):.3f}")
    return np.mean(maes), np.std(maes)


def retrain_and_save(X, y, encoders, epochs=50, batch_size=32, quick=False):
    print("[TRAIN] Retraining on full dataset and saving artifacts...")
    model = build_model(X.shape[1])
    es = callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    if quick:
        e = min(5, epochs)
    else:
        e = epochs

    model.fit(X, y, validation_split=0.1, epochs=e, batch_size=batch_size, callbacks=[es], verbose=1)

    os.makedirs('models', exist_ok=True)
    model_path = os.path.join('models', 'nn_recovery.h5')
    enc_path = os.path.join('models', 'encoders.pkl')

    model.save(model_path)
    joblib.dump(encoders, enc_path)

    print(f"[SAVED] Model -> {model_path}")
    print(f"[SAVED] Encoders -> {enc_path}")


def main(args):
    print("[START] train_nn.py - reproducible NN pipeline")

    player_data = load_player_data('Final-player.txt')
    if not player_data:
        print("[ERROR] No player data found. Exiting.")
        return

    df = create_injury_dataset(player_data)
    if df.shape[0] == 0:
        print("[ERROR] No injury records after parsing. Exiting.")
        return

    df = clean_injury_data(df)
    df_features, feature_cols = engineer_features(df)
    X, final_cols, encoders = prepare_ml_features(df_features, feature_cols)
    y = df_features['recovery_days'].values

    print(f"[DATA] Samples: {X.shape[0]} | Features: {X.shape[1]}")

    # Run quick CV for validation
    run_cv(X, y, folds=5, epochs=args.epochs, batch_size=args.batch_size, quick=args.quick)

    # Retrain on full dataset and save
    retrain_and_save(X, y, encoders, epochs=args.epochs, batch_size=args.batch_size, quick=args.quick)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--quick', action='store_true', help='Run a very short test (few epochs)')
    args = parser.parse_args()
    main(args)
