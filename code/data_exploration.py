"""
data_exploration.py — EDA & Visualisation avancée
Module Python pour Data Science 2
Dataset : Adult Income (UCI)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

try:
    import missingno as msno
    HAS_MISSINGNO = True
except ImportError:
    HAS_MISSINGNO = False
    print("missingno non installé : pip install missingno")


# -------------------------------------------------------
# 1. Chargement du dataset
# -------------------------------------------------------

def load_adult_dataset(save_path="data/adult.csv"):
    """
    Charge le dataset Adult Income depuis sklearn ou depuis un CSV local.

    Returns:
        pd.DataFrame
    """
    if os.path.exists(save_path):
        print(f"Chargement depuis {save_path}...")
        return pd.read_csv(save_path)

    print("Téléchargement du dataset Adult Income depuis OpenML...")
    from sklearn.datasets import fetch_openml
    dataset = fetch_openml("adult", version=2, as_frame=True, parser="auto")
    df = dataset.frame

    # Encoder la cible
    df["income"] = (df["class"] == ">50K").astype(int)
    df = df.drop(columns=["class"])

    os.makedirs("data", exist_ok=True)
    df.to_csv(save_path, index=False)
    print(f"Dataset sauvegardé : {save_path} ({df.shape})")
    return df


# -------------------------------------------------------
# 2. Inspection générale
# -------------------------------------------------------

def inspect_dataset(df):
    """Affiche les informations générales sur le dataset."""
    print("\n" + "=" * 55)
    print("  INSPECTION DU DATASET")
    print("=" * 55)
    print(f"Dimensions : {df.shape[0]:,} lignes × {df.shape[1]} colonnes")
    print(f"\nTypes de colonnes :\n{df.dtypes.value_counts().to_string()}")
    print(f"\nValeurs manquantes totales : {df.isnull().sum().sum():,}")

    missing = df.isnull().sum()
    if missing.any():
        print("\nColonnes avec valeurs manquantes :")
        print((missing[missing > 0] / len(df) * 100).round(2).to_string())

    print("\nStatistiques numériques :")
    print(df.describe().round(2).to_string())


# -------------------------------------------------------
# 3. Analyse des valeurs manquantes
# -------------------------------------------------------

def analyze_missing(df, save_dir="data"):
    """Visualise les valeurs manquantes."""
    # Remplacer "?" si présent
    df = df.replace("?", np.nan)
    missing_count = df.isnull().sum().sum()

    if missing_count == 0:
        print("\nAucune valeur manquante détectée.")
        return df

    print(f"\nValeurs manquantes : {missing_count:,}")

    if HAS_MISSINGNO:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        msno.bar(df, ax=axes[0], color="#0054A0")
        axes[0].set_title("Complétude par colonne", fontweight="bold")
        msno.matrix(df, ax=axes[1], color=(0, 0.33, 0.62))
        axes[1].set_title("Matrice des valeurs manquantes", fontweight="bold")
        plt.tight_layout()
        plt.savefig(f"{save_dir}/missing_analysis.png", dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Graphique sauvegardé : {save_dir}/missing_analysis.png")

    return df


# -------------------------------------------------------
# 4. Analyse de la variable cible
# -------------------------------------------------------

def analyze_target(df, target="income", save_dir="data"):
    """Analyse la distribution de la variable cible."""
    counts = df[target].value_counts()
    pcts   = df[target].value_counts(normalize=True) * 100

    print("\n" + "=" * 55)
    print("  ANALYSE DE LA VARIABLE CIBLE")
    print("=" * 55)
    labels_map = {0: "<=50K", 1: ">50K"} if df[target].dtype != object else {}

    for cls in counts.index:
        lbl = labels_map.get(cls, str(cls))
        print(f"  {lbl} : {counts[cls]:,} ({pcts[cls]:.1f}%)")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    display_labels = [labels_map.get(c, str(c)) for c in counts.index]
    axes[0].bar(display_labels, counts.values,
                color=["#0054A0", "#E37222"], edgecolor="white", linewidth=1.5)
    axes[0].set_title("Distribution de la cible", fontsize=14, fontweight="bold")
    axes[0].set_ylabel("Nombre d'individus")
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 100, f"{v:,}", ha="center", fontweight="bold")

    axes[1].pie(counts.values, labels=display_labels,
                colors=["#0054A0", "#E37222"],
                autopct="%1.1f%%", startangle=90,
                wedgeprops={"edgecolor": "white", "linewidth": 2})
    axes[1].set_title("Proportion des classes", fontsize=14, fontweight="bold")

    plt.suptitle("Variable Cible : income (>50K ou <=50K)",
                 fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(f"{save_dir}/target_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Graphique sauvegardé : {save_dir}/target_distribution.png")


# -------------------------------------------------------
# 5. Visualisations univariées
# -------------------------------------------------------

def plot_numerical(df, save_dir="data"):
    """Histogrammes des variables numériques."""
    numerical = df.select_dtypes(include=[np.number]).columns.tolist()
    numerical = [c for c in numerical if c != "income"]

    n = len(numerical)
    cols = 3
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 4))
    axes = axes.flatten()

    for i, col in enumerate(numerical):
        sns.histplot(df[col].dropna(), kde=True, color="#0054A0",
                     ax=axes[i], bins=30)
        axes[i].set_title(f"Distribution : {col}", fontweight="bold")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Distributions des variables numériques",
                 fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/numerical_distributions.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Graphique sauvegardé : {save_dir}/numerical_distributions.png")


def plot_categorical(df, save_dir="data", max_cats=8):
    """Barplots des variables catégorielles."""
    categorical = df.select_dtypes(include=["object"]).columns.tolist()

    n = len(categorical)
    cols = 2
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 5))
    axes = axes.flatten()

    for i, col in enumerate(categorical):
        order = df[col].value_counts().nlargest(max_cats).index
        sns.countplot(y=col, data=df, order=order,
                      palette="Blues_r", ax=axes[i])
        axes[i].set_title(f"Distribution : {col}", fontweight="bold")
        axes[i].set_xlabel("Effectif")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Distributions des variables catégorielles",
                 fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/categorical_distributions.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Graphique sauvegardé : {save_dir}/categorical_distributions.png")


# -------------------------------------------------------
# 6. Visualisations bivariées (vs cible)
# -------------------------------------------------------

def plot_vs_target(df, target="income", save_dir="data"):
    """Boxplots et taux par catégorie vs cible."""
    numerical   = [c for c in df.select_dtypes(include=[np.number]).columns
                   if c != target]
    categorical = df.select_dtypes(include=["object"]).columns.tolist()

    # --- Boxplots numériques ---
    n = len(numerical)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, rows * 4))
    axes = axes.flatten()

    for i, col in enumerate(numerical):
        sns.boxplot(x=target, y=col, data=df,
                    palette={0: "#0054A0", 1: "#E37222"}, ax=axes[i])
        axes[i].set_title(f"{col} vs revenu", fontweight="bold")
        axes[i].set_xticklabels(["<=50K", ">50K"])

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Variables numériques selon le revenu",
                 fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/boxplots_vs_target.png",
                dpi=150, bbox_inches="tight")
    plt.close()

    # --- Taux par catégorie ---
    n = len(categorical)
    rows = (n + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(16, rows * 5))
    axes = axes.flatten()

    global_rate = df[target].mean()

    for i, col in enumerate(categorical):
        rate = df.groupby(col)[target].mean().sort_values()
        colors = ["#E37222" if v > global_rate else "#0054A0"
                  for v in rate.values]
        rate.plot(kind="barh", ax=axes[i], color=colors)
        axes[i].set_title(f"Taux revenu>50K par {col}", fontweight="bold")
        axes[i].axvline(x=global_rate, color="red", linestyle="--",
                        label=f"Moy. globale ({global_rate:.1%})")
        axes[i].legend(fontsize=8)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle("Taux revenu >50K par catégorie",
                 fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/categorical_vs_target.png",
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Graphiques bivariés sauvegardés dans {save_dir}/")


# -------------------------------------------------------
# 7. Matrice de corrélation
# -------------------------------------------------------

def plot_correlation(df, target="income", save_dir="data"):
    """Heatmap de corrélation."""
    num_df = df.select_dtypes(include=[np.number])
    corr   = num_df.corr()

    plt.figure(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlBu_r",
                mask=mask, linewidths=0.5, vmin=-1, vmax=1,
                annot_kws={"size": 10})
    plt.title("Matrice de corrélation", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{save_dir}/correlation_heatmap.png",
                dpi=150, bbox_inches="tight")
    plt.close()

    print(f"\n  Corrélations avec '{target}' :")
    if target in corr:
        print(corr[target].sort_values(ascending=False).to_string())


# -------------------------------------------------------
# 8. Détection des outliers
# -------------------------------------------------------

def detect_outliers(df, save_dir="data"):
    """Détecte les outliers par la méthode IQR."""
    numerical = df.select_dtypes(include=[np.number]).columns.tolist()

    print("\n" + "=" * 55)
    print("  DÉTECTION DES OUTLIERS (IQR)")
    print("=" * 55)
    print(f"  {'Variable':<20} {'Lower':>8} {'Upper':>8} {'N':>8} {'%':>7}")
    print("  " + "-" * 55)

    results = []
    for col in numerical:
        Q1, Q3 = df[col].quantile([0.25, 0.75])
        IQR = Q3 - Q1
        lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        n_out = ((df[col] < lower) | (df[col] > upper)).sum()
        pct   = n_out / len(df) * 100
        print(f"  {col:<20} {lower:>8.1f} {upper:>8.1f} {n_out:>8} {pct:>6.1f}%")
        results.append({"col": col, "n_outliers": n_out, "pct": pct})

    return pd.DataFrame(results)


# -------------------------------------------------------
# Main — EDA complète
# -------------------------------------------------------

def run_full_eda(data_path="data/adult.csv", save_dir="data"):
    """Lance l'EDA complète sur le dataset Adult Income."""
    os.makedirs(save_dir, exist_ok=True)

    print("\n" + "=" * 55)
    print("  EDA COMPLÈTE — Adult Income Dataset")
    print("=" * 55)

    # 1. Chargement
    df = load_adult_dataset(data_path)

    # 2. Remplacement des "?"
    df = df.replace("?", np.nan)

    # 3. Inspection
    inspect_dataset(df)

    # 4. Valeurs manquantes
    print("\n[4/8] Analyse des valeurs manquantes...")
    df = analyze_missing(df, save_dir)

    # 5. Variable cible
    print("\n[5/8] Analyse de la variable cible...")
    analyze_target(df, save_dir=save_dir)

    # 6. Univarié
    print("\n[6/8] Visualisations univariées...")
    plot_numerical(df, save_dir)
    plot_categorical(df, save_dir)

    # 7. Bivarié
    print("\n[7/8] Visualisations bivariées...")
    plot_vs_target(df, save_dir=save_dir)

    # 8. Corrélation & outliers
    print("\n[8/8] Corrélation et outliers...")
    plot_correlation(df, save_dir=save_dir)
    detect_outliers(df, save_dir)

    print("\n" + "=" * 55)
    print("  ✅ EDA terminée. Fichiers sauvegardés dans data/")
    print("=" * 55)
    return df


if __name__ == "__main__":
    df = run_full_eda()
