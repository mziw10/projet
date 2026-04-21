"""
preprocessing.py — Nettoyage, Feature Engineering & Pipeline sklearn
Module Python pour Data Science 2
Dataset : Adult Income (UCI)
"""

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score


# -------------------------------------------------------
# 1. Chargement et nettoyage
# -------------------------------------------------------

def load_and_clean(path="data/adult.csv"):
    """
    Charge le dataset Adult Income et effectue le nettoyage de base.

    Returns:
        pd.DataFrame: dataset nettoyé
    """
    df = pd.read_csv(path)
    print(f"Dataset chargé : {df.shape}")

    # Remplacer "?" par NaN
    df = df.replace("?", np.nan)

    # Supprimer les doublons
    n_before = len(df)
    df = df.drop_duplicates()
    print(f"Doublons supprimés : {n_before - len(df)}")

    # Supprimer les colonnes redondantes ou non pertinentes
    cols_to_drop = ["fnlwgt", "education"]  # education-num est plus précis
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

    print(f"Dataset après nettoyage : {df.shape}")
    return df


# -------------------------------------------------------
# 2. Feature Engineering
# -------------------------------------------------------

def feature_engineering(df):
    """
    Crée de nouvelles features à partir des features existantes.

    Nouvelles features :
    - capital_net       : gains - pertes en capital
    - is_married        : indicateur mariage (0/1)
    - work_hours_cat    : catégorie heures de travail
    - age_group         : tranche d'âge

    Returns:
        pd.DataFrame
    """
    df = df.copy()

    # 1. Bilan en capital
    if "capital-gain" in df.columns and "capital-loss" in df.columns:
        df["capital_net"] = df["capital-gain"] - df["capital-loss"]

    # 2. Statut marital simplifié
    if "marital-status" in df.columns:
        df["is_married"] = df["marital-status"].apply(
            lambda x: 1 if isinstance(x, str) and "Married" in x else 0
        )

    # 3. Catégorie heures de travail
    if "hours-per-week" in df.columns:
        df["work_hours_cat"] = pd.cut(
            df["hours-per-week"],
            bins=[0, 20, 35, 40, 60, 100],
            labels=["part-time", "reduced", "full-time", "overtime", "excessive"]
        ).astype(str)

    # 4. Tranche d'âge
    if "age" in df.columns:
        df["age_group"] = pd.cut(
            df["age"],
            bins=[17, 25, 35, 45, 55, 65, 100],
            labels=["18-25", "26-35", "36-45", "46-55", "56-65", "65+"]
        ).astype(str)

    print(f"Feature Engineering : {df.shape[1]} colonnes (+ nouvelles features)")
    return df


# -------------------------------------------------------
# 3. Séparation X / y et split
# -------------------------------------------------------

def split_data(df, target="income", test_size=0.2, random_state=42):
    """
    Sépare les features de la cible et effectue le train/test split.

    Returns:
        X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"Train : {X_train.shape[0]:,} | Test : {X_test.shape[0]:,}")
    print(f"Répartition cible train : {y_train.value_counts(normalize=True).round(3).to_dict()}")
    return X_train, X_test, y_train, y_test


# -------------------------------------------------------
# 4. Construction du Pipeline
# -------------------------------------------------------

def build_pipeline(X_train, model=None):
    """
    Construit un Pipeline sklearn complet avec ColumnTransformer.

    Args:
        X_train : DataFrame d'entraînement (pour identifier les colonnes)
        model   : Modèle sklearn (default: RandomForestClassifier)

    Returns:
        sklearn.pipeline.Pipeline
    """
    if model is None:
        model = RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        )

    # --- Identification des colonnes ---
    numerical_features   = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X_train.select_dtypes(include=["object"]).columns.tolist()

    print(f"  Numériques ({len(numerical_features)}) : {numerical_features}")
    print(f"  Catégorielles ({len(categorical_features)}) : {categorical_features}")

    # --- Transformers ---
    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numerical_transformer,   numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    # --- Pipeline final ---
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier",   model)
    ])

    return pipeline


# -------------------------------------------------------
# 5. Évaluation
# -------------------------------------------------------

def evaluate(pipeline, X_test, y_test):
    """Évalue le pipeline et affiche le rapport de classification."""
    y_pred = pipeline.predict(X_test)
    f1     = f1_score(y_test, y_pred)

    print("\n" + "=" * 55)
    print("  ÉVALUATION DU PIPELINE")
    print("=" * 55)
    print(classification_report(y_test, y_pred,
                                 target_names=["<=50K", ">50K"]))
    print(f"  F1-score : {f1:.4f}")
    return f1


# -------------------------------------------------------
# Main
# -------------------------------------------------------

def run_preprocessing(data_path="data/adult.csv",
                       model_path="data/pipeline.pkl"):
    """Pipeline complet : chargement → preprocessing → entraînement → sauvegarde."""

    os.makedirs("data", exist_ok=True)

    print("=" * 55)
    print("  PREPROCESSING — Module Python DS2")
    print("=" * 55)

    # 1. Chargement & nettoyage
    df = load_and_clean(data_path)

    # 2. Feature Engineering
    df = feature_engineering(df)

    # 3. Split
    X_train, X_test, y_train, y_test = split_data(df)

    # 4. Pipeline
    print("\nConstruction du pipeline...")
    pipeline = build_pipeline(X_train)

    # 5. Entraînement
    print("Entraînement...")
    pipeline.fit(X_train, y_train)

    # 6. Évaluation
    evaluate(pipeline, X_test, y_test)

    # 7. Sauvegarde
    joblib.dump(pipeline, model_path)
    print(f"\n✅ Pipeline sauvegardé : {model_path}")

    return pipeline, X_test, y_test


if __name__ == "__main__":
    pipeline, X_test, y_test = run_preprocessing()
