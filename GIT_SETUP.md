# 📌 Instructions Git — Publier sur GitHub

## Prérequis

1. **Git installé** : https://git-scm.com/download
2. **Compte GitHub** : https://github.com/Yessine-messaoud
3. **SSH key configurée** OU **Personal Access Token** (PAT)

---

## Option A : Première publication (nouveau repo)

### 1. Créer un repo GitHub

Allez sur https://github.com/new et :
- **Repository name** : `FOOT.AI`
- **Description** : `Football Injury Recovery Time Prediction — ML/Data Science project`
- **Public** / **Private** : à votre choix
- **Initialize with README** : **NON** (nous l'avons déjà)
- Cliquez **Create repository**

### 2. Initialiser Git localement (si pas déjà fait)

```bash
cd c:\Users\User\OneDrive\Desktop\IDS5\FOOT.AI

# Initialiser le repo
git init

# Ajouter tous les fichiers (respecte .gitignore)
git add .

# Vérifier les fichiers à committer
git status

# Premier commit
git commit -m "Initial commit: FOOT.AI project with EDA, NN model, and Power BI exports"
```

### 3. Connecter à GitHub et push

```bash
# Ajouter remote (remplacez Yessine-messaoud par votre username)
git remote add origin https://github.com/Yessine-messaoud/FOOT.AI.git

# Renommer branche main (si nécessaire)
git branch -M main

# Push vers GitHub
git push -u origin main
```

**Résultat** : Votre projet est maintenant sur GitHub ! 🎉

---

## Option B : Push avec SSH (recommandé, plus sécurisé)

Si vous avez SSH key configurée :

```bash
git remote add origin git@github.com:Yessine-messaoud/FOOT.AI.git
git branch -M main
git push -u origin main
```

---

## Option C : Push avec Personal Access Token (PAT)

Si SSH n'est pas configuré :

1. Créez un PAT : https://github.com/settings/tokens
   - Sélectionnez `repo` scope
   - Copiez le token

2. Push avec le token :
```bash
# Windows : Git va demander login
git push -u origin main
# Username: Yessine-messaoud
# Password: [paste votre PAT]
```

---

## Commandes Git courantes après

```bash
# Voir le statut
git status

# Ajouter des changements
git add .

# Committer
git commit -m "Description du changement"

# Push vers GitHub
git push

# Pull les derniers changements
git pull

# Voir l'historique
git log --oneline
```

---

## 📊 Vérifier la publication

Allez sur https://github.com/Yessine-messaoud/FOOT.AI

Vous devriez voir :
- ✅ Tous vos fichiers Python
- ✅ README.md affiché automatiquement
- ✅ Dossiers `models/`, `outputs/`, etc. (vides car .gitignore)
- ✅ `requirements.txt`
- ✅ `.gitignore`

---

## 🔄 Updates ultérieures

À chaque modification :

```bash
# 1. Vérifier changements
git status

# 2. Ajouter fichiers
git add .

# 3. Committer
git commit -m "feat: add MLflow integration for experiment tracking"

# 4. Push
git push
```

**Convention de messages** :
- `feat:` nouvelle fonctionnalité
- `fix:` bug fix
- `docs:` documentation
- `refactor:` refactoring
- `perf:` optimisation
- `test:` tests

Exemple :
```
git commit -m "feat: implement FastAPI endpoint for injury predictions"
git commit -m "fix: correct date parsing in powerbi_export.py"
git commit -m "docs: update README with MLOps roadmap"
```

---

## 📝 Branch management (optionnel)

Pour travailler avec branches (recommandé) :

```bash
# Créer une branche
git checkout -b feature/streaming-api

# Travailler, committer
git add .
git commit -m "feat: add WebSocket streaming for live injuries"

# Push la branche
git push -u origin feature/streaming-api

# Créer une Pull Request sur GitHub (UI)

# Après merge, revenir à main
git checkout main
git pull
git branch -d feature/streaming-api
```

---

## ⚠️ Points importants

1. **`.gitignore` est actif** — les fichiers suivants NE SERONT PAS poussés :
   - `models/*.pkl`, `models/*.h5`
   - `outputs/*.csv`
   - `__pycache__/`
   - `.env`
   - `*.log`

   **Raison** : trop volumineux ou sensibles. Les téléchargements/clonage seront rapides.

2. **Ajouter les modèles/données en production** :
   - Option 1 : Utilisez Git LFS (Large File Storage)
   - Option 2 : Stockage séparé (Azure Blob, S3, OneDrive)
   - Option 3 : Documentez comment les générer (`python train_nn.py`)

3. **Secrets** : Ne poussez JAMAIS de clés API, passwords, tokens. Utilisez `.env` (ignoré).

---

## 🎯 Prochaines étapes (optionnel)

- [ ] Créer un fichier `LICENSE` (MIT recommandé)
- [ ] Ajouter un `CONTRIBUTING.md` pour les contributeurs
- [ ] Setup GitHub Actions pour CI/CD (tests auto)
- [ ] Créer des **Issues** pour tracker les TODOs
- [ ] Setup **GitHub Pages** (doc site)

---

**Vous êtes prêt !** Exécutez les commandes de l'Option A et votre projet sera publié. 🚀
