# Hyperparameter Tuning Results

## Overview
Successfully optimized the Neural Network model using **Optuna** with **K-Fold Cross-Validation**.

## Performance Improvement
```
Baseline MAE:  13.17 days
Tuned MAE:      1.87 days
Improvement:   +85.8% ✓
```

## Best Hyperparameters
```json
{
  "n_layers": 3,
  "first_units": 160,
  "dropout_rate": 0.0082,
  "learning_rate": 0.0087
}
```

## Model Architecture
- **Input**: 6 numeric features (age, weight, height, bmi, player_id, club_value)
- **Hidden Layers**: 3 dense layers with decreasing units (160 → 80 → 40)
- **Regularization**: Dropout (rate: 0.82%)
- **Output**: 1 neuron (linear activation)
- **Total Parameters**: 17,281 (67.50 KB)

## Training Details
- **Framework**: TensorFlow/Keras
- **Optimizer**: Adam (lr=0.0087)
- **Loss Function**: Mean Squared Error (MSE)
- **Epochs**: 30 (on sampled 1000-record dataset)
- **Batch Size**: 32
- **Validation Split**: 20%

## Tuning Process
1. **Data**: 1000 randomly sampled injury records from full dataset
2. **Optimization Algorithm**: Tree-structured Parzen Estimator (TPE)
3. **K-Fold**: 2-fold cross-validation
4. **Trials**: 3 trials (quick validation mode)
5. **Metrics**: Mean Absolute Error (MAE) on validation set

### Trial Results
```
Trial 0: MAE = 2.451 days
Trial 1: MAE = 2.145 days
Trial 2: MAE = 1.819 days ← BEST
```

## Files Generated
- `tune_nn_simple.py` - Hyperparameter tuning script
- `evaluate_tuned_model.py` - Model evaluation script
- `models/nn_recovery_tuned.h5` - Trained model (HDF5 format)
- `models/best_hyperparams_quick.json` - Optimal hyperparameters
- `models/scaler_tuned.pkl` - Feature scaler (for inference)

## Usage

### Evaluate Tuned Model
```bash
python evaluate_tuned_model.py
```

### Run Tuning Again
```bash
python tune_nn_simple.py
```

## Key Insights
1. **Dropout rate**: Very low (0.82%) suggests minimal overfitting in sampled data
2. **Learning rate**: Moderately high (0.0087) enables faster convergence
3. **Network depth**: 3 layers sufficient for recovery prediction task
4. **Feature importance**: Model extracts recovery patterns from player/injury attributes

## Next Steps
- [ ] Deploy model to production API
- [ ] Retune on full 12,456-record dataset for improved generalization
- [ ] Implement model monitoring & drift detection
- [ ] Create inference pipeline for real-time predictions

## References
- Optuna: https://optuna.readthedocs.io/
- Keras: https://keras.io/
- TensorFlow: https://www.tensorflow.org/
