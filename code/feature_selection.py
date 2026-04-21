"""
feature_selection.py — Sélection de Features
Module Python pour Data Science 2
Méthodes : Filter, Wrapper (RFE), Embedded (Lasso, Feature Importances)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import (
    VarianceThreshold, SelectKBest, f_classif, chi2,
    RFE, RFECV
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb


# -------------------------------------------------------
# 0. Préparation des données
# -------------------------------------------------------

def prepare_data(path="data/adult.csv"):
    """
    Charge, nettoie et prépare les données pour la feature selection.

    Returns:
        X_num   : Features numériques (imputed + scaled)
        X_cat   : Features catégorielles (imputed + encoded)
        X_full  : Toutes les features encodées
        y       : Cible
        feature_names : Noms des features
    """
    df = pd.read_csv(path).replace("?", np.nan)

    TARGET = "income"
    DROP   = ["fnlwgt", "education"]
    df = df.drop(columns=[c for c in DROP if c in df.columns])

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Imputation
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

    imp_num = SimpleImputer(strategy="median")
    imp_cat = SimpleImputer(strategy="most_frequent")

    X_num_raw = pd.DataFrame(imp_num.fit_transform(X[num_cols]), columns=num_cols)
    X_cat_raw = pd.DataFrame(imp_cat.fit_transform(X[cat_cols]), columns=cat_cols)

    # Scaling numériques
    scaler = StandardScaler()
    X_num  = pd.DataFrame(scaler.fit_transform(X_num_raw), columns=num_cols)

    # OHE catégorielles
    from sklearn.preprocessing import OneHotEncoder
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    X_cat_encoded = pd.DataFrame(
        ohe.fit_transform(X_cat_raw),
        columns=ohe.get_feature_names_out(cat_cols)
    )

    X_full = pd.concat([X_num.reset_index(drop=True),
                        X_cat_encoded.reset_index(drop=True)], axis=1)

    print(f"Données préparées : {X_full.shape[1]} features totales")
    print(f"  - Numériques : {len(num_cols)}")
    print(f"  - Catégorielles encodées : {X_cat_encoded.shape[1]}")

    return X_num, X_cat_encoded, X_full, y, num_cols


# -------------------------------------------------------
# 1. Méthodes Filter
# -------------------------------------------------------

def filter_variance(X, threshold=0.01, save_dir="data"):
    """Supprime les features à faible variance."""
    print("\n[Filter] VarianceThreshold...")
    sel = VarianceThreshold(threshold=threshold)
    X_filtered = sel.fit_transform(X)
    kept = X.columns[sel.get_support()].tolist()
    removed = X.columns[~sel.get_support()].tolist()
    print(f"  Retenues : {len(kept)} | Supprimées : {len(removed)}")
    if removed:
        print(f"  Supprimées : {removed}")
    return pd.DataFrame(X_filtered, columns=kept)


def filter_kbest(X_num, y, k=6, save_dir="data"):
    """Sélectionne les k meilleures features numériques (F-test ANOVA)."""
    print(f"\n[Filter] SelectKBest (f_classif, k={k})...")
    sel = SelectKBest(score_func=f_classif, k=k)
    sel.fit(X_num, y)

    scores = pd.Series(sel.scores_, index=X_num.columns).sort_values(ascending=True)

    # Visualisation
    plt.figure(figsize=(10, 5))
    colors = ["#E37222" if s in scores.nlargest(k).values else "#94a3b8"
              for s in scores.values]
    scores.plot(kind="barh", color=colors)
    plt.axvline(x=scores.nlargest(k).min(), color="red",
                linestyle="--", label=f"Seuil top-{k}")
    plt.title(f"SelectKBest (F-ANOVA) — Top {k}", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/kbest_scores.png", dpi=150, bbox_inches="tight")
    plt.close()

    selected = X_num.columns[sel.get_support()].tolist()
    print(f"  Features sélectionnées : {selected}")
    return selected, scores


def filter_correlation(X_num, threshold=0.85, save_dir="data"):
    """Supprime les features trop corrélées entre elles."""
    print(f"\n[Filter] Corrélation (seuil={threshold})...")
    corr = X_num.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    print(f"  Features supprimées : {to_drop if to_drop else 'aucune'}")
    return X_num.drop(columns=to_drop)


# -------------------------------------------------------
# 2. Méthodes Wrapper — RFE
# -------------------------------------------------------

def wrapper_rfe(X_num, y, n_features=6, save_dir="data"):
    """Sélection par RFE (Recursive Feature Elimination)."""
    print(f"\n[Wrapper] RFE (n_features={n_features})...")
    rf  = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    rfe = RFE(estimator=rf, n_features_to_select=n_features, step=1)
    rfe.fit(X_num, y)

    ranking   = pd.Series(rfe.ranking_, index=X_num.columns).sort_values()
    selected  = X_num.columns[rfe.support_].tolist()

    print(f"  Features sélectionnées : {selected}")

    # Visualisation ranking
    plt.figure(figsize=(8, 5))
    colors = ["#0054A0" if r == 1 else "#94a3b8" for r in ranking.values]
    plt.barh(ranking.index, ranking.values, color=colors)
    plt.title("RFE — Ranking des features (1 = sélectionnée)", fontweight="bold")
    plt.xlabel("Ranking")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/rfe_ranking.png", dpi=150, bbox_inches="tight")
    plt.close()

    return selected, rfe


def wrapper_rfecv(X_num, y, save_dir="data"):
    """RFECV : trouve automatiquement le nombre optimal de features."""
    print("\n[Wrapper] RFECV (sélection automatique)...")
    rfecv = RFECV(
        estimator=RandomForestClassifier(n_estimators=50, random_state=42),
        step=1,
        cv=StratifiedKFold(5),
        scoring="f1",
        n_jobs=-1,
        min_features_to_select=2
    )
    rfecv.fit(X_num, y)

    print(f"  Nombre optimal de features : {rfecv.n_features_}")
    print(f"  Features : {X_num.columns[rfecv.support_].tolist()}")

    # Courbe
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(rfecv.cv_results_["mean_test_score"]) + 1),
             rfecv.cv_results_["mean_test_score"],
             marker="o", color="#0054A0", linewidth=2)
    plt.fill_between(
        range(1, len(rfecv.cv_results_["mean_test_score"]) + 1),
        rfecv.cv_results_["mean_test_score"] - rfecv.cv_results_["std_test_score"],
        rfecv.cv_results_["mean_test_score"] + rfecv.cv_results_["std_test_score"],
        alpha=0.2, color="#0054A0"
    )
    plt.axvline(x=rfecv.n_features_, color="#E37222", linestyle="--",
                label=f"Optimal : {rfecv.n_features_} features")
    plt.xlabel("Nombre de features")
    plt.ylabel("F1-score (CV)")
    plt.title("RFECV — Score selon le nombre de features", fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/rfecv_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    return X_num.columns[rfecv.support_].tolist()


# -------------------------------------------------------
# 3. Méthodes Embedded
# -------------------------------------------------------

def embedded_lasso(X_num, y, C=0.1, save_dir="data"):
    """Régularisation L1 (Lasso) via Logistic Regression."""
    print(f"\n[Embedded] Lasso L1 (C={C})...")
    lasso = LogisticRegression(
        penalty="l1", solver="liblinear", C=C,
        random_state=42, max_iter=1000
    )
    lasso.fit(X_num, y)

    coefs = pd.Series(
        np.abs(lasso.coef_[0]), index=X_num.columns
    ).sort_values(ascending=True)

    n_zero = (coefs == 0).sum()
    print(f"  Features mises à zéro : {n_zero}/{len(coefs)}")
    print(f"  Features retenues : {coefs[coefs > 0].index.tolist()}")

    plt.figure(figsize=(9, 5))
    colors = ["#E37222" if v > 0 else "#cccccc" for v in coefs.values]
    plt.barh(coefs.index, coefs.values, color=colors)
    plt.title(f"Coefficients Lasso L1 (C={C})", fontweight="bold")
    plt.xlabel("|Coefficient|")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/lasso_coefficients.png", dpi=150, bbox_inches="tight")
    plt.close()

    return coefs[coefs > 0].index.tolist()


def embedded_importances(X_num, y, save_dir="data"):
    """Feature Importances via Random Forest et XGBoost."""
    print("\n[Embedded] Feature Importances (RF + XGB)...")

    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(X_num, y)
    rf_imp = pd.Series(rf.feature_importances_, index=X_num.columns)

    xgb_model = xgb.XGBClassifier(
        n_estimators=100, random_state=42,
        eval_metric="logloss", verbosity=0
    )
    xgb_model.fit(X_num, y)
    xgb_imp = pd.Series(xgb_model.feature_importances_, index=X_num.columns)

    # Comparaison
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    rf_imp.sort_values().plot(kind="barh", ax=axes[0], color="#0054A0")
    axes[0].set_title("Random Forest\nFeature Importances", fontweight="bold")
    axes[0].set_xlabel("Importance")

    xgb_imp.sort_values().plot(kind="barh", ax=axes[1], color="#E37222")
    axes[1].set_title("XGBoost\nFeature Importances", fontweight="bold")
    axes[1].set_xlabel("Importance")

    plt.tight_layout()
    plt.savefig(f"{save_dir}/feature_importances.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Top features communes
    top_rf  = set(rf_imp.nlargest(5).index)
    top_xgb = set(xgb_imp.nlargest(5).index)
    common  = top_rf & top_xgb
    print(f"  Top-5 RF  : {list(top_rf)}")
    print(f"  Top-5 XGB : {list(top_xgb)}")
    print(f"  Communes  : {list(common)}")

    return rf_imp, xgb_imp


# -------------------------------------------------------
# 4. Comparaison des méthodes
# -------------------------------------------------------

def compare_methods(X_num, y, selected_sets, save_dir="data"):
    """
    Compare le F1-score obtenu avec différents sous-ensembles de features.

    Args:
        selected_sets: dict {nom: liste_de_features}
    """
    print("\n" + "=" * 55)
    print("  COMPARAISON DES MÉTHODES")
    print("=" * 55)

    model   = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    cv      = StratifiedKFold(5, shuffle=True, random_state=42)
    results = {}

    # Baseline : toutes les features
    score_all = cross_val_score(model, X_num, y, cv=cv, scoring="f1").mean()
    results["Toutes features"] = score_all

    for name, feats in selected_sets.items():
        if not feats:
            continue
        valid = [f for f in feats if f in X_num.columns]
        if not valid:
            continue
        score = cross_val_score(model, X_num[valid], y, cv=cv, scoring="f1").mean()
        results[f"{name} ({len(valid)} feat.)"] = score

    # Affichage
    results_df = pd.DataFrame.from_dict(
        results, orient="index", columns=["F1-score (CV)"
    ]).sort_values("F1-score (CV)", ascending=False)

    print(results_df.to_string())

    # Graphique
    plt.figure(figsize=(10, 5))
    colors = ["#0054A0" if i == 0 else "#94a3b8"
              for i in range(len(results_df))]
    results_df["F1-score (CV)"].plot(kind="barh", color=colors)
    plt.axvline(x=score_all, color="red", linestyle="--", label="Baseline")
    plt.title("Comparaison F1-score selon la méthode de sélection",
              fontweight="bold")
    plt.xlabel("F1-score (Validation Croisée)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{save_dir}/feature_selection_comparison.png",
                dpi=150, bbox_inches="tight")
    plt.close()

    return results_df


# -------------------------------------------------------
# Main
# -------------------------------------------------------

def run_feature_selection(data_path="data/adult.csv", save_dir="data"):
    """Lance l'analyse complète de feature selection."""
    os.makedirs(save_dir, exist_ok=True)

    print("=" * 55)
    print("  FEATURE SELECTION — Module Python DS2")
    print("=" * 55)

    # Préparation
    X_num, X_cat, X_full, y, num_cols = prepare_data(data_path)

    # --- Filter ---
    print("\n" + "─" * 40)
    print("  MÉTHODES FILTER")
    print("─" * 40)
    X_var = filter_variance(X_num, save_dir=save_dir)
    selected_kbest, scores_kbest = filter_kbest(X_num, y, k=5, save_dir=save_dir)
    X_uncorr = filter_correlation(X_num, save_dir=save_dir)

    # --- Wrapper ---
    print("\n" + "─" * 40)
    print("  MÉTHODES WRAPPER")
    print("─" * 40)
    selected_rfe, _ = wrapper_rfe(X_num, y, n_features=5, save_dir=save_dir)
    selected_rfecv  = wrapper_rfecv(X_num, y, save_dir=save_dir)

    # --- Embedded ---
    print("\n" + "─" * 40)
    print("  MÉTHODES EMBEDDED")
    print("─" * 40)
    selected_lasso     = embedded_lasso(X_num, y, save_dir=save_dir)
    rf_imp, xgb_imp    = embedded_importances(X_num, y, save_dir=save_dir)
    selected_rf_top5   = rf_imp.nlargest(5).index.tolist()
    selected_xgb_top5  = xgb_imp.nlargest(5).index.tolist()

    # --- Comparaison ---
    selected_sets = {
        "Filter-KBest":   selected_kbest,
        "Wrapper-RFE":    selected_rfe,
        "Wrapper-RFECV":  selected_rfecv,
        "Embedded-Lasso": selected_lasso,
        "Embedded-RF":    selected_rf_top5,
        "Embedded-XGB":   selected_xgb_top5
    }

    results = compare_methods(X_num, y, selected_sets, save_dir=save_dir)

    best_method = results.index[0]
    print(f"\n✅ Meilleure méthode : {best_method}")
    print(f"   F1-score : {results.iloc[0, 0]:.4f}")

    return results


if __name__ == "__main__":
    results = run_feature_selection()
