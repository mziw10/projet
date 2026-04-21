# Python for Data Science 2 — Projet Machine Learning Complet

> **Enseignant** : Haythem Ghazouani  
> **Durée** : 13 semaines | 100% Projet  
> **Dataset de référence** : Adult Income (UCI ML Repository)  
> **Objectif** : Prédire si le revenu annuel d'un individu dépasse 50 000 $/an

---

## 🗂️ Structure du Projet

```
Python-for-Data-Science-Project/
├── guide_projet.tex/pdf        ← Guide maître du projet
├── requirements.txt            ← Dépendances Python
│
├── code/                       ← Scripts Python (référence)
│   ├── scraping.py             ← Web Scraping (BS4 + Selenium)
│   ├── data_exploration.py     ← EDA & Visualisation
│   ├── preprocessing.py        ← Nettoyage + Pipeline sklearn
│   ├── feature_selection.py    ← Méthodes de sélection de features
│   ├── modeling.py             ← Boosting + Ensembling + MLflow
│   └── app.py                  ← API FastAPI
│
├── cours/                      ← Slides de cours (Beamer LaTeX)
│   ├── 01_Boosting.tex
│   ├── 02_Feature_Selection.tex
│   ├── 03_MLflow.tex
│   ├── 04_FastAPI.tex
│   └── 05_Docker.tex
│
├── tutos/                      ← Tutoriels étudiants (LaTeX → PDF)
│   ├── latex_template.tex      ← Template commun
│   ├── tuto_00_scraping.tex
│   ├── tuto_01_eda.tex
│   ├── tuto_02_preprocessing.tex
│   ├── tuto_03_feature_sel.tex
│   ├── tuto_04_modeling.tex
│   ├── tuto_05_fastapi.tex
│   ├── tuto_06_react.tex
│   └── tuto_07_docker.tex
│
├── data/                       ← Données (non versionnées pour les gros fichiers)
├── frontend/                   ← Application React (Vite)
├── Dockerfile.backend
├── Dockerfile.frontend
└── docker-compose.yml
```

## ⚙️ Installation & Démarrage

```bash
# 1. Cloner le repo
git clone https://github.com/haythemghz/Python-for-Data-Science-Project.git
cd Python-for-Data-Science-Project

# 2. Créer un environnement virtuel
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Télécharger le dataset
python code/data_exploration.py

# 5. Lancer l'API
uvicorn code.app:app --reload

# 6. Lancer avec Docker
docker compose up --build
```

## 📅 Planning 13 Semaines

| Semaine | Sujet | Tuto | Livrable |
|---------|-------|------|----------|
| S1 | Setup + Web Scraping | `tuto_00_scraping` | Choix dataset validé |
| S2 | EDA & Visualisation | `tuto_01_eda` | Rapport EDA |
| S3-4 | Preprocessing + Pipeline | `tuto_02_preprocessing` | Code pipeline |
| S5 | Feature Selection | `tuto_03_feature_sel` | Rapport sélection |
| S6-7 | Boosting + MLflow | `tuto_04_modeling` | Modèle + expériences |
| S8-9 | FastAPI Backend | `tuto_05_fastapi` | API fonctionnelle |
| S10-11 | Frontend React | `tuto_06_react` | Interface graphique |
| S12 | Docker | `tuto_07_docker` | App containerisée |
| S13 | Soutenance finale | — | Projet complet |

## 📊 Dataset : Adult Income (UCI)

- **Source** : https://archive.ics.uci.edu/ml/datasets/adult
- **Taille** : ~48 000 individus, 14 features
- **Cible** : `income` (>50K ou <=50K)
- **Features** : âge, niveau d'études, profession, heures/semaine, pays...

© 2025-2026 Haythem Ghazouani
