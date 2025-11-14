"""
test.py

Small test/inference script that loads a saved neural-network model and the
preprocessing encoders, constructs a single-player input (from CLI args or
defaults), predicts recovery time (days) and prints the expected recovery date.

Usage examples:
  python test.py                      # run with default sample player
  python test.py --age 28 --weight 78 --height 1.82 --injury "Hamstring Injury"

The script tries to load encoders from `models/encoders.pkl` (joblib) and model
from `models/nn_recovery.h5` (or falls back to `models/neural_network_model.h5`).
"""
import os
import argparse
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import joblib
import pickle

try:
    # tensorflow.keras import
    from keras.models import load_model
except Exception:
    from keras.models import load_model


# Feature columns must match the order used at training (see model.py)
FEATURE_COLS = [
    'age', 'bmi', 'weight', 'height', 'club_value', 'num_career_injuries',
    'is_muscle_injury', 'is_ligament_injury', 'is_fracture', 'is_illness', 'is_tendon_injury',
    'season_year', 'age_group', 'bmi_category', 'position_group', 'country', 'foot'
]


def safe_label_transform(le, val):
    """Transform with a LabelEncoder-like object; fall back to 0 if unseen."""
    try:
        classes = getattr(le, 'classes_', None)
        if classes is not None:
            if str(val) in classes:
                return int(le.transform([str(val)])[0])
            else:
                # unseen value -> map to first class
                return int(0)
        else:
            return int(le.transform([str(val)])[0])
    except Exception:
        return 0


def flags_from_injury(injury_type):
    s = '' if injury_type is None else str(injury_type).lower()
    return {
        'is_muscle_injury': int(any(k in s for k in ['muscle', 'hamstring', 'calf', 'thigh', 'adductor'])),
        'is_ligament_injury': int(any(k in s for k in ['ligament', 'cruciate', 'acl', 'ankle', 'knee'])),
        'is_fracture': int(any(k in s for k in ['fracture', 'break'])),
        'is_illness': int(any(k in s for k in ['ill', 'flu', 'fever', 'virus', 'cold', 'infection'])),
        'is_tendon_injury': int(any(k in s for k in ['tendon', 'achilles']))
    }


def season_to_year(season):
    try:
        if not season or len(season) < 2:
            return 2018
        x = season[:2]
        if x.isdigit():
            return int('20' + x)
        return 2018
    except Exception:
        return 2018


def position_group_from_role(role):
    if not role:
        return 'Unknown'
    rl = str(role).lower()
    if 'goal' in rl or 'goalkeeper' in rl:
        return 'Goalkeeper'
    if 'defend' in rl or 'back' in rl:
        return 'Defender'
    if 'midfield' in rl:
        return 'Midfielder'
    if 'forward' in rl or 'winger' in rl or 'striker' in rl:
        return 'Forward'
    return 'Unknown'


def age_group_from_age(age):
    try:
        age = float(age)
        if age <= 25:
            return 'Young'
        if age <= 30:
            return 'Prime'
        if age <= 35:
            return 'Veteran'
        return 'Senior'
    except Exception:
        return 'Prime'


def bmi_category_from_bmi(bmi):
    try:
        bmi = float(bmi)
        if bmi <= 20:
            return 'Lean'
        if bmi <= 23:
            return 'Normal'
        if bmi <= 25:
            return 'Overweight'
        return 'Obese'
    except Exception:
        return 'Normal'


def build_feature_row(sim, encoders):
    # Derived values
    weight = float(sim.get('weight', 75))
    height = float(sim.get('height', 1.8))
    bmi = None
    if height and height > 0:
        bmi = weight / (height ** 2)

    flags = flags_from_injury(sim.get('injury_type', ''))

    season_year = season_to_year(sim.get('season', '18/19'))
    pos_group = position_group_from_role(sim.get('role', None))
    age_group = age_group_from_age(sim.get('age', 25))
    bmi_cat = bmi_category_from_bmi(bmi if bmi is not None else 22)

    row = {
        'age': float(sim.get('age', 25)),
        'bmi': float(bmi) if bmi is not None else 22.0,
        'weight': weight,
        'height': height,
        'club_value': float(sim.get('club_value', 1.0)),
        'num_career_injuries': int(sim.get('num_career_injuries', 1)),
        'is_muscle_injury': flags['is_muscle_injury'],
        'is_ligament_injury': flags['is_ligament_injury'],
        'is_fracture': flags['is_fracture'],
        'is_illness': flags['is_illness'],
        'is_tendon_injury': flags['is_tendon_injury'],
        'season_year': season_year,
        'age_group': age_group,
        'bmi_category': bmi_cat,
        'position_group': pos_group,
        'country': str(sim.get('country', 'Unknown')),
        'foot': str(sim.get('foot', 'right'))
    }

    df = pd.DataFrame([row], columns=FEATURE_COLS)

    # Apply encoders: categorical label encoders + scaler for numeric
    enc = encoders

    # Categorical columns = object or category types in FEATURE_COLS
    categorical_cols = [c for c in FEATURE_COLS if c in enc and c != 'scaler' and c != 'numeric_cols']

    for col in categorical_cols:
        le = enc.get(col)
        if le is not None:
            df[col] = df[col].astype(str).apply(lambda v: safe_label_transform(le, v))

    # Scale numeric cols
    scaler = enc.get('scaler')
    numeric_cols = enc.get('numeric_cols', [c for c in FEATURE_COLS if c not in categorical_cols])
    try:
        if scaler is not None and len(numeric_cols) > 0:
            df[numeric_cols] = scaler.transform(df[numeric_cols])
    except Exception:
        # If scaler fails (shape mismatch), leave unscaled
        pass

    X = df[FEATURE_COLS].values.astype(float)
    return X


def load_encoders(enc_path):
    if not os.path.exists(enc_path):
        return None
    try:
        return joblib.load(enc_path)
    except Exception:
        try:
            with open(enc_path, 'rb') as f:
                return pickle.load(f)
        except Exception:
            return None


def find_model():
    candidates = [os.path.join('models', 'nn_recovery.h5'), os.path.join('models', 'neural_network_model.h5')]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def get_injury_baseline(injury_type):
    """Return a baseline (median, min, max) for common injury types in days.

    This is a simple rule-of-thumb table used for plausibility checks only.
    """
    s = '' if injury_type is None else str(injury_type).lower()
    table = [
        ('achilles', (180.0, 90.0, 360.0)),
        ('cruciate', (240.0, 120.0, 360.0)),
        ('acl', (240.0, 120.0, 360.0)),
        ('ligament', (90.0, 30.0, 240.0)),
        ('fracture', (90.0, 42.0, 180.0)),
        ('meniscal', (45.0, 14.0, 120.0)),
        ('tendon', (120.0, 60.0, 240.0)),
        ('hamstring', (28.0, 7.0, 84.0)),
        ('muscle', (21.0, 7.0, 60.0)),
        ('calf', (21.0, 7.0, 60.0)),
        ('ankle', (30.0, 7.0, 120.0)),
        ('knee', (60.0, 14.0, 180.0)),
        ('groin', (28.0, 7.0, 90.0)),
        ('concussion', (14.0, 3.0, 60.0)),
        ('ill', (7.0, 1.0, 21.0)),
        ('virus', (7.0, 1.0, 21.0)),
        ('infection', (7.0, 1.0, 21.0)),
    ]
    for key, val in table:
        if key in s:
            return val
    # default baseline if unknown
    return (30.0, 3.0, 240.0)


def compute_adjustment(sim):
    """Compute a simple multiplicative adjustment (percentage) based on age, BMI and history.

    Returns a decimal fraction e.g. 0.10 means +10% expected recovery time.
    """
    adj = 0.0
    try:
        age = float(sim.get('age', 25))
        if age > 35:
            adj += 0.25
        elif age > 30:
            adj += 0.10
    except Exception:
        pass

    try:
        bmi = None
        h = float(sim.get('height', 1.8))
        w = float(sim.get('weight', 75))
        if h > 0:
            bmi = w / (h ** 2)
        if bmi is not None:
            if bmi > 30:
                adj += 0.20
            elif bmi > 25:
                adj += 0.05
    except Exception:
        pass

    try:
        n = int(sim.get('num_career_injuries', 1))
        if n > 3:
            adj += 0.20
        elif n > 1:
            adj += 0.05 * (n - 1)
    except Exception:
        pass

    return adj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--age', type=float, help='Player age')
    parser.add_argument('--weight', type=float, help='Weight (kg)')
    parser.add_argument('--height', type=float, help='Height (m)')
    parser.add_argument('--club_value', type=float, default=1.0, help='Club value (millions)')
    parser.add_argument('--num_career_injuries', type=int, default=1)
    parser.add_argument('--injury', dest='injury', help='Injury type string')
    parser.add_argument('--season', default='18/19')
    parser.add_argument('--role', default='Midfielder')
    parser.add_argument('--country', default='Unknown')
    parser.add_argument('--foot', default='right')
    args = parser.parse_args()

    sim = {
        'age': args.age if args.age is not None else 25,
        'weight': args.weight if args.weight is not None else 75,
        'height': args.height if args.height is not None else 1.8,
        'club_value': args.club_value,
        'num_career_injuries': args.num_career_injuries,
        'injury_type': args.injury if args.injury is not None else 'Hamstring Injury',
        'season': args.season,
        'role': args.role,
        'country': args.country,
        'foot': args.foot
    }

    # Load model
    model_path = find_model()
    if model_path is None:
        print('[ERROR] No trained model found in models/ (expected nn_recovery.h5 or neural_network_model.h5).')
        print('Run train_nn.py first to produce the model and encoders.')
        return

    print(f'[LOAD] Model: {model_path}')
    # Load without compiling to avoid deserializing custom/legacy metrics or losses
    # which may not be serializable across keras/tensorflow versions.
    try:
        model = load_model(model_path, compile=False)
    except Exception as e:
        print(f"[WARN] load_model(..., compile=False) failed: {e}. Trying default load_model...")
        model = load_model(model_path)

    # Load encoders
    enc_path = os.path.join('models', 'encoders.pkl')
    encoders = load_encoders(enc_path)
    if encoders is None:
        print(f'[WARN] Encoders not found at {enc_path}. Trying other names...')
        # try scaler.pkl
        alt = os.path.join('models', 'scaler.pkl')
        encoders = load_encoders(alt)

    if encoders is None:
        print('[ERROR] No encoders available. The script expects preprocessing objects saved by training.')
        return

    X = build_feature_row(sim, encoders)

    pred = model.predict(X, verbose=0).flatten()[0]
    pred_days = max(0, float(pred))

    estimated_date = datetime.now() + timedelta(days=pred_days)

    print('\n[PREDICTION]')
    print(f"  Predicted recovery time: {pred_days:.1f} days")
    print(f"  Estimated return date: {estimated_date.date().isoformat()}")

    # ---- Detailed injury info and plausibility check ----
    print('\n[DETAILS]')
    injury = sim.get('injury_type', '')
    age = sim.get('age')
    weight = sim.get('weight')
    height = sim.get('height')
    num_prev = sim.get('num_career_injuries')

    # compute BMI for display
    bmi_val = None
    try:
        bmi_val = float(weight) / (float(height) ** 2)
    except Exception:
        bmi_val = None

    # Prepare BMI string safely for formatting
    bmi_str = f"{bmi_val:.1f}" if bmi_val is not None else "N/A"

    print(f"  Injury type (input): {injury}")
    print(f"  Player age: {age} | weight: {weight} kg | height: {height} m | BMI: {bmi_str}")
    print(f"  Number of prior injuries: {num_prev}")

    # Flags
    flags = flags_from_injury(injury)
    flag_list = [k for k, v in flags.items() if v]
    print(f"  Detected flags: {', '.join(flag_list) if flag_list else 'none'}")

    # Baseline and adjusted expectations
    baseline_median, baseline_min, baseline_max = get_injury_baseline(injury)
    adj = compute_adjustment(sim)
    adj_median = baseline_median * (1 + adj)
    adj_min = baseline_min * (1 + adj)
    adj_max = baseline_max * (1 + adj)

    print('\n[PLAUSIBILITY CHECK]')
    print(f"  Baseline median (days): {baseline_median:.1f} | range: [{baseline_min:.1f}, {baseline_max:.1f}]")
    print(f"  Adjusted median (age/BMI/history): {adj_median:.1f} | adjusted range: [{adj_min:.1f}, {adj_max:.1f}]")

    # Decision rules
    verdict = 'Unknown'
    reason = []
    if adj_min <= pred_days <= adj_max:
        verdict = 'Plausible'
        reason.append('prediction within adjusted typical range')
    elif pred_days < adj_min:
        verdict = 'Shorter than typical'
        reason.append('predicted recovery is shorter than expected for this injury')
    else:
        verdict = 'Longer than typical'
        reason.append('predicted recovery exceeds typical range for this injury')

    # Additional heuristic checks
    if age is not None:
        try:
            if float(age) < 20 and pred_days > adj_median * 1.5:
                reason.append('young player but long predicted recovery — check severity or data')
        except Exception:
            pass

    if num_prev is not None:
        try:
            if int(num_prev) > 5 and pred_days < adj_median * 0.7:
                reason.append('many prior injuries but short predicted recovery — possible underestimation')
        except Exception:
            pass

    percent_diff = (pred_days - adj_median) / adj_median * 100 if adj_median > 0 else 0.0
    print(f"  Verdict: {verdict}")
    print(f"  Delta vs adjusted median: {percent_diff:+.1f}%")
    if reason:
        print(f"  Notes: {'. '.join(reason)}")
    else:
        print('  Notes: none')


if __name__ == '__main__':
    main()
