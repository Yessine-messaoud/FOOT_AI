 
Projet FOOT.AI - Récapitulatif et guide d'utilisation
===================================================

Date: 13 novembre 2025

But
----
Prédire la durée de récupération (en jours) d'une blessure chez un joueur de football
à partir de l'historique de blessures et des attributs joueur.


1) Contexte et données
----------------------
- Source principale: `Final-player.txt` — fichier préparé contenant les joueurs et leurs blessures.
- Note: le scraping programmatique de Transfermarkt a échoué (contenu rendu par JavaScript /
  stub de consentement). Solution de contournement: utiliser `Final-player.txt` ou un navigateur
  automatisé (Playwright / Selenium) si vous voulez reprendre le scraping.


2) Ce qui a été fait
--------------------
- Scripts de nettoyage/EDA: `EDA.py`, `analyser.py` — génèrent CSV et figures sous `outputs/`.
- Pipeline de modélisation: `model.py` — parsing, feature engineering (âge, BMI, indicateurs
  de type de blessure), modèles alternatifs (RF / XGBoost / GB / NN) et utilitaires.
- Script de formation reproductible: `train_nn.py` — K-Fold CV + early stopping, option `--quick`
  pour des runs courts. Sauvegarde attendue: `models/nn_recovery.h5` et `models/encoders.pkl`.
- Script d'inférence: `test.py` — construit un exemple joueur, charge le modèle (fallback
  `compile=False` pour éviter les erreurs de désérialisation), prédit et fournit un contrôle
  de plausibilité (baseline par type de blessure + ajustement simple par âge/BMI/historique).


3) Fichiers importants
----------------------
- `Final-player.txt`  : données d'entrée (fourni).
- `web_scraping.py`   : outils de scraping / diagnostics (Transfermarkt + L'Équipe).
- `EDA.py`, `analyser.py`: EDA et nettoyage (produisent `outputs/`).
- `model.py`          : preprocessing, feature engineering et modèles.
- `train_nn.py`       : script de formation (CV, retrain, sauvegarde).
- `test.py`           : script d'inférence + heuristiques de plausibilité.
- `requirements.txt`  : dépendances.


4) Comment reproduire (PowerShell — Windows)
-------------------------------------------
-- Installer dépendances (virtuenv recommandé):
```powershell
python -m pip install -r requirements.txt
```

-- Run rapide (smoke test, quelques epochs) — produit les artefacts si tout va bien:
```powershell
python train_nn.py --epochs 5 --quick
```

-- Run complet (exemple):
```powershell
python train_nn.py --epochs 150 --batch_size 32
```

-- Exécuter l'EDA:
```powershell
python EDA.py
python analyser.py
```

-- Faire une prédiction d'exemple (inférence) — exemple d'utilisation de `test.py`:
```powershell
python test.py
# ou pour fournir arguments (si le script expose flags):
python test.py --age 28 --weight 78 --height 1.82 --injury "Hamstring Injury"
```


5) Emplacement des artefacts générés
----------------------------------
- Modèles: `models/nn_recovery.h5` (modèle Keras)
- Préprocesseurs/encoders: `models/encoders.pkl` (scaler + label encoders)
- Visualisations / CSV: `outputs/`


6) Notes importantes / limitations
----------------------------------
- Transfermarkt: rendu par JS / stub de consentement — pour reprendre ce site, utiliser
  Playwright/Selenium ou une API. Sinon, continuer avec `Final-player.txt`.
- Model loading: `test.py` charge le modèle avec `compile=False` par sécurité pour éviter
  erreurs de désérialisation de métriques/objets Keras (utile pour l'inférence seule).
- `test.py` inclut désormais une vérification de plausibilité : il compare la prédiction
  au baseline médian attendu pour le type de blessure et applique un petit ajustement
  selon l'âge, le BMI et l'historique de blessures. C'est heuristique — à compléter
  avec SHAP pour explications fines.


7) Prochaines étapes recommandées
--------------------------------
1. Lancer un run rapide (`--quick`) pour produire les artefacts dans `models/`.
2. Ajouter une analyse SHAP pour expliquer les prédictions (aide la confiance/validation).
3. Hyperparameter tuning (Optuna) puis réentraîner le modèle final et archiver les versions.
4. Si besoin de données supplémentaires, écrire un scraper via Playwright/Selenium.

-- Fin


