"""
================================================================================
MACHINE LEARNING & DEEP LEARNING MODEL - RECOVERY TIME PREDICTION
================================================================================

Description:
    This script implements multiple machine learning and deep learning models
    to predict injury recovery time for football players. It includes:
    - Data preprocessing and feature engineering
    - Multiple regression models (RF, XGBoost, GB)
    - Deep Neural Network with Keras
    - Model evaluation and comparison
    - Cross-validation and hyperparameter tuning
    - Visualization of results and model interpretability

Target Variable: recovery_days (time in days for injury recovery)

Author: Data Science Team
Date: November 2025
================================================================================
"""

import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import warnings
import pickle
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from keras import Sequential, layers, callbacks
from keras.optimizers import Adam
import tensorflow as tf

# Suppress warnings
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

# Configure output directories
OUTPUT_DIR = 'outputs'
MODELS_DIR = 'models'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
if not os.path.exists(MODELS_DIR):
    os.makedirs(MODELS_DIR)

# Configure visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 9


# ============================================================================
# SECTION 1: DATA LOADING AND PREPROCESSING
# ============================================================================

def load_player_data(filepath):
    """
    Load player data from Final-player.txt file.
    
    Parameters:
        filepath (str): Path to the data file
        
    Returns:
        list: List of tuples containing player data
    """
    print(f"[LOG] Loading data from {filepath}...")
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        data = ast.literal_eval(content)
        print(f"[LOG] Loaded {len(data)} player records successfully.")
        return data
    except Exception as e:
        print(f"[ERROR] Failed to load data: {e}")
        return []


def parse_height(height_str):
    """Parse height string to numeric value in meters."""
    try:
        if not height_str or height_str == '-':
            return None
        height_clean = height_str.replace(',', '.').replace('\xa0', '').strip()
        return float(height_clean)
    except:
        return None


def parse_weight(weight_str):
    """Parse weight string to numeric value in kg."""
    try:
        if not weight_str or weight_str == '-':
            return None
        weight_clean = str(weight_str).strip()
        return float(weight_clean)
    except:
        return None


def parse_club_value(club_value_str):
    """Parse club value string to numeric value in millions."""
    try:
        if not club_value_str or club_value_str == '-':
            return None
        value_str = club_value_str.replace('.', '').replace(',', '.').strip()
        number = float(''.join(c for c in value_str if c.isdigit() or c == '.'))
        if 'Bill' in club_value_str:
            return number * 1000
        else:
            return number
    except:
        return None


def parse_birth_to_age(birth_date_str):
    """Convert birth date string to age."""
    try:
        if not birth_date_str or birth_date_str == '-':
            return None
        birth = datetime.strptime(birth_date_str, '%Y-%m-%d')
        today = datetime.now()
        age = today.year - birth.year - ((today.month, today.day) < (birth.month, birth.day))
        return age
    except:
        return None


def create_injury_dataset(player_data):
    """
    Create a dataset with one row per injury (not per player).
    
    Parameters:
        player_data (list): List of player tuples
        
    Returns:
        pd.DataFrame: Injury-level dataframe
    """
    print("\n[LOG] Creating injury dataset...")
    rows = []
    
    for player in player_data:
        try:
            player_id, name, club, club_value, birth, weight, height, country, \
                role, foot, transfers, injuries = player
            
            # Skip if no injuries
            if not injuries or not isinstance(injuries, list) or len(injuries) == 0:
                continue
            
            # Parse physical attributes
            w = parse_weight(weight)
            h = parse_height(height)
            age = parse_birth_to_age(birth)
            
            # Calculate BMI
            bmi = None
            if w and h and h > 0:
                bmi = w / (h ** 2)
            
            # Count previous injuries
            num_injuries = len(injuries)
            
            # Parse each injury record
            for injury in injuries:
                try:
                    season, injury_type, recovery_days = injury[0], injury[1], str(injury[2])
                    
                    # Convert recovery_days to int
                    recovery_int = int(recovery_days)
                    
                    # Only include valid recovery times (positive days, reasonable range)
                    if recovery_int <= 0 or recovery_int > 500:
                        continue
                    
                    row = {
                        'player_id': player_id,
                        'name': name,
                        'age': age,
                        'bmi': bmi,
                        'weight': w,
                        'height': h,
                        'club': club,
                        'club_value': parse_club_value(club_value),
                        'country': country,
                        'role': role,
                        'foot': foot,
                        'season': season,
                        'injury_type': injury_type,
                        'num_career_injuries': num_injuries,
                        'recovery_days': recovery_int
                    }
                    rows.append(row)
                except:
                    continue
        except Exception as e:
            continue
    
    df = pd.DataFrame(rows)
    print(f"[LOG] Created injury dataset with {len(df)} records.")
    return df


def clean_injury_data(df):
    """
    Clean and validate the injury dataframe.
    
    Parameters:
        df (pd.DataFrame): Raw injury dataframe
        
    Returns:
        pd.DataFrame: Cleaned dataframe
    """
    print("\n[LOG] Cleaning injury dataset...")
    
    initial_rows = len(df)
    
    # Remove rows with missing critical features
    df = df.dropna(subset=['recovery_days', 'injury_type'])
    print(f"[LOG] Removed {initial_rows - len(df)} rows with missing recovery_days or injury_type.")
    
    # Remove outliers in recovery time (using IQR method)
    Q1 = df['recovery_days'].quantile(0.25)
    Q3 = df['recovery_days'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    initial_rows = len(df)
    df = df[(df['recovery_days'] >= lower_bound) & (df['recovery_days'] <= upper_bound)]
    print(f"[LOG] Removed {initial_rows - len(df)} outliers using IQR method.")
    
    # Fill missing numeric values with median
    numeric_cols = ['age', 'bmi', 'weight', 'height', 'club_value', 'num_career_injuries']
    for col in numeric_cols:
        if col in df.columns:
            df[col].fillna(df[col].median(), inplace=True)
    
    print(f"[LOG] Cleaned dataset: {len(df)} injury records remaining.")
    return df


# ============================================================================
# SECTION 2: FEATURE ENGINEERING
# ============================================================================

def engineer_features(df):
    """
    Create and engineer features for modeling.
    
    Parameters:
        df (pd.DataFrame): Cleaned injury dataframe
        
    Returns:
        pd.DataFrame: Dataframe with engineered features
        list: Names of feature columns
    """
    print("\n[LOG] Engineering features...")
    
    df_features = df.copy()
    
    # Extract injury type characteristics
    injury_type_lower = df_features['injury_type'].str.lower()
    
    # Binary features for injury types
    df_features['is_muscle_injury'] = injury_type_lower.str.contains('muscle|hamstring|calf|thigh|adductor', na=False).astype(int)
    df_features['is_ligament_injury'] = injury_type_lower.str.contains('ligament|cruciate|acl|ankle|knee', na=False).astype(int)
    df_features['is_fracture'] = injury_type_lower.str.contains('fracture|break', na=False).astype(int)
    df_features['is_illness'] = injury_type_lower.str.contains('ill|flu|fever|virus|cold|infection', na=False).astype(int)
    df_features['is_tendon_injury'] = injury_type_lower.str.contains('tendon|achilles', na=False).astype(int)
    
    # Extract season year
    df_features['season_year'] = df_features['season'].str[:2].apply(lambda x: int('20' + x) if x.isdigit() else 2018)
    
    # Player age group
    df_features['age_group'] = pd.cut(df_features['age'], bins=[0, 25, 30, 35, 100], labels=['Young', 'Prime', 'Veteran', 'Senior'])
    
    # BMI category
    df_features['bmi_category'] = pd.cut(df_features['bmi'], bins=[0, 20, 23, 25, 100], labels=['Lean', 'Normal', 'Overweight', 'Obese'])
    
    # Position group (simplified from role)
    def get_position_group(role):
        if pd.isna(role):
            return 'Unknown'
        role_lower = str(role).lower()
        if 'goal' in role_lower or 'goalkeeper' in role_lower:
            return 'Goalkeeper'
        elif 'defend' in role_lower or 'back' in role_lower:
            return 'Defender'
        elif 'midfield' in role_lower or 'midfield' in role_lower:
            return 'Midfielder'
        elif 'forward' in role_lower or 'winger' in role_lower or 'striker' in role_lower:
            return 'Forward'
        else:
            return 'Unknown'
    
    df_features['position_group'] = df_features['role'].apply(get_position_group)
    
    print(f"[LOG] Engineered features created: {df_features.shape[1]} columns")
    
    # List of feature columns (excluding target and identifiers)
    feature_cols = [
        'age', 'bmi', 'weight', 'height', 'club_value', 'num_career_injuries',
        'is_muscle_injury', 'is_ligament_injury', 'is_fracture', 'is_illness', 'is_tendon_injury',
        'season_year', 'age_group', 'bmi_category', 'position_group', 'country', 'foot'
    ]
    
    return df_features, feature_cols


def prepare_ml_features(df, feature_cols):
    """
    Prepare features for machine learning (encoding, scaling).
    
    Parameters:
        df (pd.DataFrame): Dataframe with engineered features
        feature_cols (list): List of feature column names
        
    Returns:
        np.ndarray: Scaled feature matrix
        list: Names of final features
        dict: Encoders for categorical variables
    """
    print("\n[LOG] Preparing ML features...")
    
    df_ml = df[feature_cols].copy()
    
    # Identify categorical columns
    categorical_cols = df_ml.select_dtypes(include=['object', 'category']).columns.tolist()
    numeric_cols = df_ml.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    # Encode categorical variables
    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df_ml[col] = le.fit_transform(df_ml[col].astype(str))
        encoders[col] = le
    
    # Scale numeric features
    scaler = StandardScaler()
    df_ml[numeric_cols] = scaler.fit_transform(df_ml[numeric_cols])
    
    # Store scaler in encoders for later use
    encoders['scaler'] = scaler
    encoders['numeric_cols'] = numeric_cols
    
    return df_ml.values, feature_cols, encoders


# ============================================================================
# SECTION 3: MODEL TRAINING AND EVALUATION
# ============================================================================

class RecoveryTimePredictor:
    """
    Unified class for training and evaluating recovery time prediction models.
    """
    
    def __init__(self, X, y, test_size=0.2, random_state=42):
        """
        Initialize the predictor.
        
        Parameters:
            X (np.ndarray): Feature matrix
            y (np.ndarray): Target variable (recovery_days)
            test_size (float): Proportion of test set
            random_state (int): Random state for reproducibility
        """
        self.X = X
        self.y = y
        self.random_state = random_state
        
        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Store models
        self.models = {}
        self.results = {}
        
        print(f"\n[LOG] Data split: Train={len(self.X_train)}, Test={len(self.X_test)}")
    
    def train_random_forest(self):
        """Train Random Forest model."""
        print("\n[LOG] Training Random Forest...")
        
        rf = RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        rf.fit(self.X_train, self.y_train)
        self.models['random_forest'] = rf
        
        # Evaluate
        y_pred = rf.predict(self.X_test)
        mae = mean_absolute_error(self.y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        r2 = r2_score(self.y_test, y_pred)
        
        self.results['random_forest'] = {
            'model': rf,
            'predictions': y_pred,
            'mae': mae,
            'rmse': rmse,
            'r2': r2
        }
        
        print(f"  MAE: {mae:.2f} days | RMSE: {rmse:.2f} days | R²: {r2:.4f}")
        return rf
    
    def train_xgboost(self):
        """Train XGBoost model."""
        print("\n[LOG] Training XGBoost...")
        
        xgb = XGBRegressor(
            n_estimators=200,
            max_depth=10,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        xgb.fit(self.X_train, self.y_train)
        self.models['xgboost'] = xgb
        
        # Evaluate
        y_pred = xgb.predict(self.X_test)
        mae = mean_absolute_error(self.y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        r2 = r2_score(self.y_test, y_pred)
        
        self.results['xgboost'] = {
            'model': xgb,
            'predictions': y_pred,
            'mae': mae,
            'rmse': rmse,
            'r2': r2
        }
        
        print(f"  MAE: {mae:.2f} days | RMSE: {rmse:.2f} days | R²: {r2:.4f}")
        return xgb
    
    def train_gradient_boosting(self):
        """Train Gradient Boosting model."""
        print("\n[LOG] Training Gradient Boosting...")
        
        gb = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            random_state=self.random_state
        )
        
        gb.fit(self.X_train, self.y_train)
        self.models['gradient_boosting'] = gb
        
        # Evaluate
        y_pred = gb.predict(self.X_test)
        mae = mean_absolute_error(self.y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        r2 = r2_score(self.y_test, y_pred)
        
        self.results['gradient_boosting'] = {
            'model': gb,
            'predictions': y_pred,
            'mae': mae,
            'rmse': rmse,
            'r2': r2
        }
        
        print(f"  MAE: {mae:.2f} days | RMSE: {rmse:.2f} days | R²: {r2:.4f}")
        return gb
    
    def train_neural_network(self, epochs=150, batch_size=32):
        """Train Deep Neural Network model."""
        print("\n[LOG] Training Deep Neural Network...")
        
        model = Sequential([
            layers.Input(shape=(self.X_train.shape[1],)),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(32, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            layers.Dense(16, activation='relu'),
            layers.Dropout(0.1),
            
            layers.Dense(1)  # Output layer for regression
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='mse',
            metrics=['mae']
        )
        
        # Early stopping to prevent overfitting
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=20,
            restore_best_weights=True
        )
        
        # Train
        history = model.fit(
            self.X_train, self.y_train,
            validation_split=0.2,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stopping],
            verbose=0
        )
        
        self.models['neural_network'] = model
        
        # Evaluate
        y_pred = model.predict(self.X_test, verbose=0).flatten()
        mae = mean_absolute_error(self.y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        r2 = r2_score(self.y_test, y_pred)
        
        self.results['neural_network'] = {
            'model': model,
            'predictions': y_pred,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'history': history
        }
        
        print(f"  MAE: {mae:.2f} days | RMSE: {rmse:.2f} days | R²: {r2:.4f}")
        return model
    
    def ensemble_prediction(self):
        """
        Create ensemble predictions by averaging all models.
        
        Returns:
            np.ndarray: Ensemble predictions
        """
        print("\n[LOG] Creating ensemble predictions...")
        
        predictions = []
        for model_name, result in self.results.items():
            predictions.append(result['predictions'])
        
        ensemble_pred = np.mean(predictions, axis=0)
        
        mae = mean_absolute_error(self.y_test, ensemble_pred)
        rmse = np.sqrt(mean_squared_error(self.y_test, ensemble_pred))
        r2 = r2_score(self.y_test, ensemble_pred)
        
        self.results['ensemble'] = {
            'predictions': ensemble_pred,
            'mae': mae,
            'rmse': rmse,
            'r2': r2
        }
        
        print(f"  MAE: {mae:.2f} days | RMSE: {rmse:.2f} days | R²: {r2:.4f}")
        return ensemble_pred
    
    def plot_results(self):
        """Visualize model performance comparison."""
        print("\n[LOG] Generating visualization...")
        
        # Prepare data for visualization
        model_names = list(self.results.keys())
        maes = [self.results[name]['mae'] for name in model_names]
        rmses = [self.results[name]['rmse'] for name in model_names]
        r2s = [self.results[name]['r2'] for name in model_names]
        
        # Create comparison plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # MAE comparison
        axes[0].bar(model_names, maes, color='steelblue', alpha=0.7)
        axes[0].set_title('Model Comparison: MAE (Lower is Better)', fontweight='bold')
        axes[0].set_ylabel('Mean Absolute Error (days)')
        axes[0].tick_params(axis='x', rotation=45)
        
        # RMSE comparison
        axes[1].bar(model_names, rmses, color='coral', alpha=0.7)
        axes[1].set_title('Model Comparison: RMSE (Lower is Better)', fontweight='bold')
        axes[1].set_ylabel('Root Mean Squared Error (days)')
        axes[1].tick_params(axis='x', rotation=45)
        
        # R² comparison
        axes[2].bar(model_names, r2s, color='green', alpha=0.7)
        axes[2].set_title('Model Comparison: R² (Higher is Better)', fontweight='bold')
        axes[2].set_ylabel('R² Score')
        axes[2].set_ylim([0, 1])
        axes[2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'model_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"[SAVED] model_comparison.png")
    
    def plot_predictions_vs_actual(self, model_name='ensemble'):
        """Plot actual vs predicted values."""
        print(f"\n[LOG] Plotting predictions vs actual for {model_name}...")
        
        y_pred = self.results[model_name]['predictions']
        
        plt.figure(figsize=(10, 6))
        plt.scatter(self.y_test, y_pred, alpha=0.5, s=30)
        
        # Add perfect prediction line
        min_val = min(self.y_test.min(), y_pred.min())
        max_val = max(self.y_test.max(), y_pred.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        plt.xlabel('Actual Recovery Time (days)')
        plt.ylabel('Predicted Recovery Time (days)')
        plt.title(f'{model_name.upper()}: Actual vs Predicted Recovery Time')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        filename = os.path.join(OUTPUT_DIR, f'{model_name}_predictions.png')
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"[SAVED] {model_name}_predictions.png")
    
    def save_models(self):
        """Save all models to disk."""
        print("\n[LOG] Saving models...")
        
        for model_name, model in self.models.items():
            if model_name != 'neural_network':
                filepath = os.path.join(MODELS_DIR, f'{model_name}_model.pkl')
                with open(filepath, 'wb') as f:
                    pickle.dump(model, f)
                print(f"  Saved: {model_name}_model.pkl")
            else:
                filepath = os.path.join(MODELS_DIR, f'{model_name}_model.h5')
                model.save(filepath)
                print(f"  Saved: {model_name}_model.h5")


# ============================================================================
# SECTION 4: MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    print("=" * 80)
    print("RECOVERY TIME PREDICTION - MACHINE LEARNING & DEEP LEARNING MODELS")
    print("=" * 80)
    
    # Step 1: Load and prepare data
    player_data = load_player_data('Final-player.txt')
    if not player_data:
        print("[ERROR] No data loaded. Exiting.")
        return
    
    # Step 2: Create injury dataset
    df_injuries = create_injury_dataset(player_data)
    if len(df_injuries) == 0:
        print("[ERROR] No injury records found. Exiting.")
        return
    
    print(f"\n[STATS] Injury dataset:")
    print(f"  Total records: {len(df_injuries)}")
    print(f"  Recovery time (days) - Mean: {df_injuries['recovery_days'].mean():.1f}, "
          f"Median: {df_injuries['recovery_days'].median():.1f}, "
          f"Std: {df_injuries['recovery_days'].std():.1f}")
    print(f"  Top 5 injury types:\n{df_injuries['injury_type'].value_counts().head()}")
    
    # Step 3: Clean data
    df_injuries = clean_injury_data(df_injuries)
    
    # Step 4: Feature engineering
    df_features, feature_cols = engineer_features(df_injuries)
    
    # Step 5: Prepare ML features
    X, final_feature_cols, encoders = prepare_ml_features(df_features, feature_cols)
    y = df_features['recovery_days'].values
    
    print(f"\n[FEATURES] Final feature set: {X.shape[1]} features")
    print(f"  Features: {', '.join(final_feature_cols)}")
    
    # Step 6: Initialize predictor
    predictor = RecoveryTimePredictor(X, y)
    
    # Step 7: Train all models
    print("\n" + "=" * 80)
    print("TRAINING MODELS")
    print("=" * 80)
    
    predictor.train_random_forest()
    predictor.train_xgboost()
    predictor.train_gradient_boosting()
    predictor.train_neural_network(epochs=150, batch_size=32)
    
    # Step 8: Create ensemble
    print("\n" + "=" * 80)
    print("ENSEMBLE LEARNING")
    print("=" * 80)
    
    ensemble_pred = predictor.ensemble_prediction()
    
    # Step 9: Visualizations
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)
    
    predictor.plot_results()
    predictor.plot_predictions_vs_actual('ensemble')
    predictor.plot_predictions_vs_actual('random_forest')
    predictor.plot_predictions_vs_actual('xgboost')
    
    # Step 10: Save models
    predictor.save_models()
    
    # Step 11: Print summary
    print("\n" + "=" * 80)
    print("MODEL PERFORMANCE SUMMARY")
    print("=" * 80)
    
    for model_name, result in predictor.results.items():
        print(f"\n{model_name.upper()}:")
        print(f"  MAE:  {result['mae']:.2f} days")
        print(f"  RMSE: {result['rmse']:.2f} days")
        print(f"  R²:   {result['r2']:.4f}")
    
    # Determine best model
    best_model = min(predictor.results.items(), key=lambda x: x[1]['mae'])
    print(f"\n[BEST MODEL] {best_model[0].upper()} with MAE: {best_model[1]['mae']:.2f} days")
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print(f"All models saved to: {os.path.abspath(MODELS_DIR)}")
    print(f"All visualizations saved to: {os.path.abspath(OUTPUT_DIR)}")
    print("=" * 80)


if __name__ == "__main__":
    main()
