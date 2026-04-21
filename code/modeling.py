"""
modeling.py — Modélisation Avancée : Boosting, Stacking & MLflow
Module Python pour Data Science 2
Dataset : Adult Income (UCI)
"""

import pandas as pd
import numpy as np
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, f1_score, accuracy_score,
    precision_score, recall_score, roc_auc_score, confusion_matrix
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

import xgboost as xgb
import lightgbm as lgb
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

import mlflow
import mlflow.sklearn


# -------------------------------------------------------
# 0. Chargement et préparation
# -------------------------------------------------------

def load_data(path="data/adult.csv"):
    """Charge et prépare les données pour la modélisation."""
    df = pd.read_csv(path).replace("?", np.nan)

    drop_cols = ["fnlwgt", "education"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    TARGET = "income"
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    return X, y, num_cols, cat_cols


def get_preprocessor(num_cols, cat_cols):
    """Construit le ColumnTransformer de preprocessing."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ])


# -------------------------------------------------------
# 1. Evaluation helper
# -------------------------------------------------------

def compute_metrics(y_true, y_pred, y_prob=None):
    """Calcule toutes les métriques de classification."""
    metrics = {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "f1_score":  round(f1_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall":    round(recall_score(y_true, y_pred), 4)
    }
    if y_prob is not None:
        metrics["roc_auc"] = round(roc_auc_score(y_true, y_prob), 4)
    return metrics


def plot_confusion_matrix(y_true, y_pred, title, save_path):
    """Sauvegarde la matrice de confusion."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["<=50K", ">50K"],
                yticklabels=["<=50K", ">50K"])
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel("Réel")
    ax.set_xlabel("Prédit")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    return save_path


# -------------------------------------------------------
# 2. Expérience MLflow
# -------------------------------------------------------

def run_mlflow_experiment(model_name, pipeline, X_train, X_test,
                          y_train, y_test, extra_params=None,
                          save_dir="data"):
    """
    Entraîne un pipeline et logue tous les résultats dans MLflow.

    Args:
        model_name  : Nom du run MLflow
        pipeline    : Pipeline sklearn ou imblearn
        extra_params: Dict de paramètres supplémentaires à logger

    Returns:
        (pipeline entraîné, dict métriques)
    """
    with mlflow.start_run(run_name=model_name):

        # --- Tag ---
        mlflow.set_tag("model_name", model_name)
        mlflow.set_tag("dataset", "Adult Income (UCI)")

        # --- Paramètres ---
        if extra_params:
            mlflow.log_params(extra_params)

        # --- Entraînement ---
        pipeline.fit(X_train, y_train)

        # --- Prédictions ---
        y_pred = pipeline.predict(X_test)
        y_prob = None
        if hasattr(pipeline, "predict_proba"):
            try:
                y_prob = pipeline.predict_proba(X_test)[:, 1]
            except Exception:
                pass

        # --- Métriques ---
        metrics = compute_metrics(y_test, y_pred, y_prob)
        mlflow.log_metrics(metrics)

        # --- Rapport ---
        print(f"\n[{model_name}]")
        for k, v in metrics.items():
            print(f"  {k:<12} : {v:.4f}")

        # --- Confusion matrix ---
        cm_path = f"{save_dir}/cm_{model_name.replace(' ', '_')}.png"
        plot_confusion_matrix(y_test, y_pred, f"CM — {model_name}", cm_path)
        mlflow.log_artifact(cm_path)

        # --- Modèle ---
        try:
            mlflow.sklearn.log_model(pipeline, "model")
        except Exception as e:
            print(f"  (Avertissement MLflow model log : {e})")

    return pipeline, metrics


# -------------------------------------------------------
# 3. Modèles disponibles
# -------------------------------------------------------

def get_models(preprocessor):
    """Retourne un dict de pipelines prêts à entraîner."""
    models = {}

    # --- Random Forest (baseline) ---
    models["RandomForest"] = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=-1
        ))
    ])

    # --- XGBoost ---
    models["XGBoost"] = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   xgb.XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="logloss", random_state=42, n_jobs=-1,
            verbosity=0
        ))
    ])

    # --- LightGBM ---
    models["LightGBM"] = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   lgb.LGBMClassifier(
            n_estimators=200, num_leaves=31, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbose=-1
        ))
    ])

    # --- Stacking ---
    base_learners = [
        ("rf",  RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
        ("xgb", xgb.XGBClassifier(n_estimators=100, eval_metric="logloss",
                                    random_state=42, verbosity=0)),
        ("lgb", lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1))
    ]
    stacking = StackingClassifier(
        estimators=base_learners,
        final_estimator=LogisticRegression(max_iter=500),
        cv=5, n_jobs=-1
    )
    models["Stacking"] = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   stacking)
    ])

    return models


# -------------------------------------------------------
# 4. GridSearchCV sur le meilleur modèle
# -------------------------------------------------------

def optimize_xgboost(preprocessor, X_train, X_test,
                     y_train, y_test, save_dir="data"):
    """Optimise les hyperparamètres XGBoost avec GridSearchCV + MLflow."""

    param_grid = {
        "classifier__n_estimators":  [100, 200],
        "classifier__max_depth":     [3, 5, 7],
        "classifier__learning_rate": [0.05, 0.1, 0.2]
    }

    base_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   xgb.XGBClassifier(
            eval_metric="logloss", random_state=42, verbosity=0
        ))
    ])

    print("\nGridSearchCV XGBoost (peut prendre quelques minutes)...")
    gs = GridSearchCV(
        base_pipeline, param_grid, cv=StratifiedKFold(3),
        scoring="f1", n_jobs=-1, verbose=1
    )

    with mlflow.start_run(run_name="XGBoost_GridSearch"):
        gs.fit(X_train, y_train)
        mlflow.log_params(gs.best_params_)
        y_pred = gs.best_estimator_.predict(X_test)
        metrics = compute_metrics(y_test, y_pred,
                                   gs.best_estimator_.predict_proba(X_test)[:, 1])
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(gs.best_estimator_, "best_xgb_optimized")

    print(f"  Meilleurs params : {gs.best_params_}")
    print(f"  F1 : {metrics['f1_score']:.4f}")
    return gs.best_estimator_


# -------------------------------------------------------
# Main
# -------------------------------------------------------

def run_modeling(data_path="data/adult.csv",
                 model_out="data/best_model_pipeline.pkl",
                 experiment_name="Adult_Income_Modeling"):
    """Pipeline complet de modélisation avec MLflow."""

    os.makedirs("data", exist_ok=True)
    mlflow.set_experiment(experiment_name)

    print("=" * 55)
    print("  MODÉLISATION AVANCÉE — Module Python DS2")
    print("=" * 55)

    # 1. Données
    X, y, num_cols, cat_cols = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train : {X_train.shape[0]:,} | Test : {X_test.shape[0]:,}")

    # 2. Preprocesseur
    preprocessor = get_preprocessor(num_cols, cat_cols)

    # 3. Entraîner tous les modèles
    models  = get_models(preprocessor)
    results = {}

    print("\n" + "─" * 40)
    print("  EXPÉRIENCES MLFLOW")
    print("─" * 40)
    print("Lancez l'UI : mlflow ui --port 5000")
    print("URL         : http://localhost:5000")
    print("─" * 40)

    best_pipeline, best_f1, best_name = None, -1, ""

    for name, pipeline in models.items():
        params = {}
        try:
            clf = pipeline.named_steps["classifier"]
            params = {k: v for k, v in clf.get_params().items()
                      if not hasattr(v, "__call__")}
        except Exception:
            pass

        trained, metrics = run_mlflow_experiment(
            name, pipeline, X_train, X_test, y_train, y_test,
            extra_params=params
        )
        results[name] = metrics

        if metrics["f1_score"] > best_f1:
            best_f1, best_pipeline, best_name = metrics["f1_score"], trained, name

    # 4. Optimisation du meilleur modèle (XGBoost)
    print("\n" + "─" * 40)
    print("  OPTIMISATION HYPERPARAMÈTRES")
    print("─" * 40)
    best_xgb = optimize_xgboost(preprocessor, X_train, X_test, y_train, y_test)

    # Comparer avec le meilleur
    opt_f1 = f1_score(y_test, best_xgb.predict(X_test))
    if opt_f1 > best_f1:
        best_f1, best_pipeline, best_name = opt_f1, best_xgb, "XGBoost_Optimized"

    # 5. Tableau récapitulatif
    print("\n" + "=" * 55)
    print("  RÉCAPITULATIF DES PERFORMANCES")
    print("=" * 55)
    summary = pd.DataFrame(results).T
    print(summary.to_string())

    # 6. Sauvegarde du meilleur
    joblib.dump(best_pipeline, model_out)
    print(f"\n✅ Meilleur modèle : {best_name} (F1={best_f1:.4f})")
    print(f"   Sauvegardé : {model_out}")

    return best_pipeline, results


if __name__ == "__main__":
    pipeline, results = run_modeling()
