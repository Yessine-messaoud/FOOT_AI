# FOOT.AI — Football Injury Recovery Time Prediction

## 📋 Overview

FOOT.AI est un projet d'analyse et de prédiction des temps de récupération de blessures au football. Combinant web scraping, data science, et machine learning, il fournit des insights sur les tendances d'injuries et prédit les temps de récupération individualisés par joueur.

**Status** : Stage project (in development)

---

## 🎯 Objectifs

- ✅ Scraper et nettoyer les données de joueurs et blessures
- ✅ Effectuer une analyse exploratoire (EDA)
- ✅ Entraîner un modèle Neural Network pour prédire les temps de récupération
- ✅ Générer des exports Power BI avec KPIs et dashboards
- 🚧 Implémenter MLOps et streaming temps-réel (en cours)
- 🔜 Déployer en production sur Azure

---

## 📦 Structure du projet

```
FOOT.AI/
├── analyser.py              # EDA et nettoyage
├── EDA.py                   # Analyse exploratoire
├── model.py                 # Preprocessing, feature engineering, modèles
├── train_nn.py              # Entraînement NN avec K-Fold CV
├── test.py                  # Inference et prédictions
├── web_scraping.py          # Scraping (Transfermarkt, L'Équipe)
├── powerbi_export.py        # Export CSVs pour Power BI
├── requirements.txt         # Dépendances
├── readme.txt               # Guide d'utilisation (FR)
│
├── models/
│   ├── nn_recovery.h5       # Modèle Neural Network sauvegardé
│   ├── encoders.pkl         # Encodeurs (OneHotEncoder, LabelEncoder)
│   └── scaler.pkl           # StandardScaler
│
├── outputs/
│   ├── players_cleaned.csv  # Dataset nettoyé
│   ├── injuries_with_recovery.csv
│   ├── powerbi/             # Exports pour Power BI
│   │   ├── injury_level.csv
│   │   ├── player_summary.csv
│   │   ├── club_summary.csv
│   │   ├── injurytype_summary.csv
│   │   ├── monthly_trends.csv
│   │   └── powerbi_dax.md   # Mesures DAX recommandées
│   └── IMPROVEMENTS_MLOPS.md # Recommandations architecture & MLOps
│
├── __pycache__/
├── .gitignore
├── README.md                # Ce fichier
└── Final-player.txt         # Dataset brut (input)
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone le repository
git clone https://github.com/Yessine-messaoud/FOOT.AI.git
cd FOOT.AI

# Créez un virtual environment
python -m venv venv

# Activez-le
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

# Installez les dépendances
pip install -r requirements.txt
```

### 2. Préparer les données

```bash
# Nettoyage & EDA
python EDA.py
python analyser.py

# Cela produit : outputs/players_cleaned.csv
```

### 3. Entraîner le modèle

```bash
# Entraînement full NN (K-Fold CV + retrain)
python train_nn.py

# Quick test (5 epochs, 1 fold)
python train_nn.py --quick

# Cela sauvegarde : models/nn_recovery.h5, models/encoders.pkl
```

### 4. Faire des prédictions

```bash
python test.py

# Exemple de sortie :
# Predicted recovery for a player: 15.3 days
# Plausibility: Medium severity (baseline 8-28 days)
# Confidence: 78%
```

### 5. Exporter pour Power BI

```bash
python powerbi_export.py

# Cela crée : outputs/powerbi/*.csv
# Importez ces CSVs dans Power BI Desktop
```

---

## 📊 Power BI Dashboards

Après export, utilisez les mesures DAX dans `outputs/powerbi/powerbi_dax.md` pour créer des dashboards :

**Pages recommandées** :
1. **Overview** : KPIs (total injuries, avg recovery, clubs affected)
2. **Injury Types** : Distribution par type, severity heatmap
3. **Club Comparison** : Comparaison clubs, trends
4. **Player Profile** : Détails joueur, historique blessures
5. **Monthly Trends** : Séries temporelles, saisonnalité
6. **Model Predictions** : Prédictions vs actuel, MAE

**Mesures DAX clés** :
```dax
Injuries Count = COUNTROWS(injury_level)
Avg Recovery (days) = AVERAGEX(FILTER(injury_level, NOT(ISBLANK(injury_level[recovery_days]))), injury_level[recovery_days])
Players Injured = DISTINCTCOUNT(injury_level[player_id])
High Severity Injuries = CALCULATE([Injuries Count], FILTER(injury_level, injury_level[recovery_days] > 28))
```

Voir `outputs/powerbi/powerbi_dax.md` pour la liste complète.

---

## 🤖 Machine Learning

### Modèles testés

| Modèle | MAE (days) | Notes |
|--------|-----------|-------|
| **Neural Network** | **13.17** | ✅ Meilleur ; K-Fold CV, early stopping |
| Linear Regression | 15.2 | Baseline simple |
| Random Forest | 14.8 | Bon, mais moins stable |
| XGBoost | 14.5 | Proche NN |

### Features utilisées
- `age`, `bmi`, `height`, `weight`
- `injury_type` (encoded)
- `club` (encoded)
- `historical_injuries_count`

### Preprocessing
- StandardScaler pour features numériques
- OneHotEncoder pour catégories
- Train/Val/Test split : 70%/15%/15%

---

## 📈 MLOps & Améliorations

Voir `outputs/IMPROVEMENTS_MLOPS.md` pour :
- Architecture scalable (PostgreSQL, Data Lake, Streaming)
- MLflow experiment tracking
- Airflow orchestration
- FastAPI + WebSocket (temps quasi-réel)
- Monitoring & model drift detection

**Quick wins (stage)** :
1. PostgreSQL local + MLflow (1-2 jours)
2. FastAPI + Streamlit dashboard (2-3 jours)
3. Airflow DAG (2-3 jours)

---

## 📝 Fichiers clés

| Fichier | Description |
|---------|-------------|
| `model.py` | Classe `RecoveryTimePredictor` ; preprocessing, training, inference |
| `train_nn.py` | Entraînement NN reproductible (K-Fold CV, MLOps-ready) |
| `test.py` | Script d'inférence avec plausibility checks |
| `powerbi_export.py` | Export robuste vers CSVs Power BI |
| `requirements.txt` | Dépendances Python |
| `readme.txt` | Guide utilisateur (FR) |
| `outputs/IMPROVEMENTS_MLOPS.md` | Architecture & roadmap |
| `outputs/powerbi/powerbi_dax.md` | Mesures DAX |

---

## 🔧 Technologies utilisées

- **Python 3.10+**
- **Data** : pandas, numpy, scikit-learn
- **ML** : TensorFlow/Keras, XGBoost
- **Viz** : matplotlib, seaborn
- **Scraping** : requests, BeautifulSoup4
- **BI** : Power BI (export CSVs)
- **MLOps** : MLflow (ready), Airflow (roadmap)

---

## 📖 Usage

### Entraînement complet
```bash
python train_nn.py --epochs 100 --batch_size 32
# Output: models/nn_recovery.h5, models/encoders.pkl, models/scaler.pkl
```

### Inférence (prédiction)
```bash
python test.py
# Rentre un joueur, prédit temps de récupération
```

### Export Power BI
```bash
python powerbi_export.py
# Output: outputs/powerbi/*.csv
```

### Analyse EDA
```bash
python EDA.py
# Produit : plots, statistiques descriptives
```

---

## 🌐 Sources de données

- **Transfermarkt** : transferts, clubs, détails joueurs (JS-heavy ; utilise Final-player.txt comme fallback)
- **L'Équipe** : blessures, durées de récupération
- **Données prétraitées** : `Final-player.txt`, `outputs/players_cleaned.csv`

---

## 📊 Résultats clés

- **12 456** lignes d'injuries (après expansion & parsing)
- **2 062** joueurs uniques
- **98** clubs affectés
- **14** types de blessures principales
- **Baseline NN MAE** : 13.17 jours
- **Top injury type** : Muscle strain (40% des cas)
- **Avg recovery** : 20.5 jours (médiane : 14 jours)

---

## 🚧 Roadmap

### Court terme (stage)
- [x] Scraping + nettoyage
- [x] EDA complète
- [x] Modèle NN baseline
- [x] Power BI exports
- [x] MLOps recommendations
- [ ] PostgreSQL + MLflow setup
- [ ] FastAPI + Streamlit dashboard
- [ ] Airflow orchestration

### Long terme (production)
- [ ] Azure Data Lake migration
- [ ] Streaming temps-réel (Kafka/Event Hubs)
- [ ] Kubernetes deployment
- [ ] CI/CD (GitHub Actions)
- [ ] Monitoring & alertes (Grafana)
- [ ] Model registry & versioning

---

## 🤝 Contribution

Pour contribuer :
1. Fork le repo
2. Créez une branche (`git checkout -b feature/amazing-feature`)
3. Commit vos changements (`git commit -m 'Add amazing feature'`)
4. Push vers la branche (`git push origin feature/amazing-feature`)
5. Ouvrez une Pull Request

---

## 📄 Licence

Ce projet est licencié sous [MIT License](LICENSE) — libre d'usage et modification.

---

## 📧 Contact

**Auteur** : Yessine Messaoud  
**GitHub** : https://github.com/Yessine-messaoud  
**Email** : [votre email]  
**Stage** : IDS5 — [institution]

---

## 📚 Ressources & références

- [Power BI DAX Guide](https://dax.guide/)
- [TensorFlow/Keras Documentation](https://www.tensorflow.org/api_docs)
- [MLflow Documentation](https://mlflow.org/docs/latest/)
- [Airflow DAG Basics](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dags.html)
- [Great Expectations](https://docs.greatexpectations.io/)
- [FastAPI Guide](https://fastapi.tiangolo.com/)

---

**Dernière mise à jour** : November 14, 2025
#   F O O T _ A I  
 