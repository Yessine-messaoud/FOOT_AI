# Hyperparameter Tuning Guide — Neural Network

## Objectif

Optimiser les paramètres du modèle Neural Network pour réduire le MAE (Mean Absolute Error) en-dessous du baseline **13.17 jours**.

---

## 📊 Baseline vs Tuning

| Aspect | Baseline | Tuning |
|--------|----------|--------|
| MAE | 13.17 days | ? (objectif: < 12) |
| Paramètres | Fixes (défaut) | Recherche automatique |
| Méthode | Manual CV | Optuna + K-Fold |
| Temps | ~10 min | ~1-2h (20 trials) |

---

## 🔧 Paramètres à optimiser

### 1. **Learning Rate**
- Contrôle la vitesse d'apprentissage
- **Plage** : 1e-4 à 1e-2 (log scale)
- **Baseline** : 0.001
- **Impact** : 🔴 Élevé (converge trop lent ou trop vite)

### 2. **Batch Size**
- Nombre d'exemples par gradient update
- **Plage** : 8 à 64
- **Baseline** : 32
- **Impact** : 🟡 Moyen (stabilité du training)

### 3. **Nombre de couches**
- Architecture du réseau
- **Plage** : 2 à 5 hidden layers
- **Baseline** : 3
- **Impact** : 🔴 Élevé (capacité modèle)

### 4. **Unités par couche**
- Nombre de neurones dans 1ère couche
- **Plage** : 64 à 256
- **Baseline** : 128
- **Impact** : 🔴 Élevé (expressivité)

### 5. **Dropout**
- Prévention du surapprentissage
- **Plage** : 0 à 0.5
- **Baseline** : 0.2
- **Impact** : 🟡 Moyen (régularisation)

### 6. **L2 Regularization**
- Pénalité sur poids grands
- **Plage** : 1e-6 à 1e-3 (log scale)
- **Baseline** : 0
- **Impact** : 🟡 Moyen (surapprentissage)

---

## 🚀 Quick Start

### Étape 1 : Installer dépendances

```bash
pip install optuna
# ou si requirements.txt est à jour
pip install -r requirements.txt
```

### Étape 2 : Quick tuning (test rapide)

```bash
python tune_nn.py --quick
# 5 trials, 3-fold CV, 20 epochs ~ 10 minutes
```

### Étape 3 : Full tuning (recommandé)

```bash
python tune_nn.py --n-trials 50 --sampler tpe
# 50 trials, 5-fold CV, 50 epochs ~ 2-3 heures
```

### Étape 4 : Comparer les modèles

```bash
python compare_models.py
# Génère report + graphiques
```

---

## 📈 Résultats attendus

### Après tuning réussi
```
Best Trial: #23
Best MAE (CV): 12.14 days        ✅ Meilleur que 13.17
Improvement: 1.03 days (7.8%)
```

### Optimisation historique exemple
```
Trial 0:  MAE = 13.45 days
Trial 1:  MAE = 13.22 days
Trial 5:  MAE = 12.89 days
Trial 10: MAE = 12.45 days ⭐
Trial 20: MAE = 12.14 days ⭐ Best
Trial 25: MAE = 12.20 days
Trial 49: MAE = 12.18 days
```

---

## 🔍 Interprétation des résultats

### MAE Improvement
- **> 2 days** : Excellent (7.8% improvement minimum)
- **1-2 days** : Très bon (5-8%)
- **0.5-1 day** : Bon (2-5%)
- **< 0.5 days** : Marginal (< 2%)

### Quand arrêter la tuning ?
1. Pas d'amélioration sur 10+ essais consécutifs
2. Plateau atteint (amélioration < 0.1 days)
3. Temps alloué dépassé

---

## 📊 Fichiers générés

| Fichier | Description |
|---------|-------------|
| `models/nn_recovery_tuned.h5` | Meilleur modèle sauvegardé |
| `models/best_hyperparams.json` | Hyperparamètres optimaux (JSON) |
| `models/scaler_tuned.pkl` | Scaler pour données |
| `models/encoders_tuned.pkl` | Encodeurs (catégories) |
| `outputs/model_comparison.png` | Graphiques comparaison |
| `outputs/model_comparison_report.txt` | Rapport détaillé |

---

## 🛠️ Troubleshooting

### Erreur: "No best trial found"
→ Augmentez `--n-trials` ou vérifiez données

### Modèle tuned n'améliore pas
→ Vérifiez que données sont nettoyées (`python EDA.py` d'abord)
→ Essayez `--sampler random` si Optuna stagne

### Out of memory
→ Réduisez `batch_size` dans tune_nn.py (ligne ~200)
→ Réduisez `--n-splits` (ex: 3 au lieu de 5)

### Tuning trop lent
→ Utilisez `--quick` pour tester
→ Réduisez `--epochs` (ex: 30 au lieu de 50)

---

## 📝 Config avancée

### Samplers disponibles
```bash
# TPE (Tree-structured Parzen Estimator) — recommandé, efficace
python tune_nn.py --sampler tpe

# Random — baseline
python tune_nn.py --sampler random
```

### Customiser tune_nn.py

Ouvrez `tune_nn.py` et modifiez :

**Pour ajouter paramètre** :
```python
# Dans create_model()
my_param = trial.suggest_int('my_param', min_val, max_val)
```

**Pour changer plage** :
```python
# Exemple : réduire batch size
batch_size = trial.suggest_int('batch_size', 16, 32)  # Au lieu de 8-64
```

---

## ✅ Workflow complet

```bash
# 1. Préparer données (si nécessaire)
python EDA.py

# 2. Lancer tuning quick (validation)
python tune_nn.py --quick

# 3. Si OK, lancer tuning full
python tune_nn.py --n-trials 50

# 4. Comparer résultats
python compare_models.py

# 5. Si meilleur, utiliser tuned model
# Modifiez test.py pour charger: models/nn_recovery_tuned.h5
```

---

## 📚 Ressources

- [Optuna Documentation](https://optuna.readthedocs.io/)
- [Keras Hyperparameter Tuning](https://www.tensorflow.org/tutorials/keras/keras_tuner)
- [Hyperparameter Optimization Guide](https://arxiv.org/abs/1909.02196)

---

**Prochaines étapes après tuning** :
1. Utiliser meilleur modèle en production (`test.py`)
2. Publier résultats sur GitHub
3. Intégrer MLflow pour tracker automatiquement
