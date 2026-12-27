
import pandas as pd
import numpy as np


def validate_synthetic_data():

    # Caricamento dataset originale
    real_df = pd.read_csv("data/pima_diabetes.csv")

    # Gestione degli zeri anomali, come nel preprocessing
    missing_columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    for column in missing_columns:
        real_df[column] = real_df[column].replace(0, np.nan)
        real_df[column] = real_df[column].fillna(
            real_df[column].median()
        )

    real_df = real_df.drop(columns=["Outcome"])

    # Caricamento dati sintetici
    synthetic_df = pd.read_csv("data/synthetic/pima_synthetic.csv")

    # Statistiche descrittive
    print("\n===== STATISTICHE DATI REALI =====")
    print(real_df.describe().round(2).to_string())

    print("\n===== STATISTICHE DATI SINTETICI =====")
    print(synthetic_df.describe().round(2).to_string())

    # Confronto statistiche
    comparison = pd.DataFrame({
        "Real Mean": real_df.mean(),
        "Synthetic Mean": synthetic_df.mean(),
        "Real Std": real_df.std(),
        "Synthetic Std": synthetic_df.std()
    })

    print("\n===== CONFRONTO STATISTICO =====")
    print(comparison.round(2).to_string())

    # Correlazioni
    real_corr = real_df.corr()
    synthetic_corr = synthetic_df.corr()

    correlation_difference = np.abs(
        real_corr - synthetic_corr
    ).mean().mean()

    print("\n===== CORRELAZIONI =====")
    print(
        "Differenza media assoluta:",
        round(correlation_difference, 4)
    )

    # Duplicati
    duplicates = synthetic_df.duplicated().sum()

    print("\n===== CONTROLLO DUPLICATI =====")
    print("Record sintetici duplicati:", duplicates)

    # Controllo range
    print("\n===== CONTROLLO RANGE =====")

    for column in real_df.columns:
        real_min = real_df[column].min()
        real_max = real_df[column].max()

        outside = (
            (synthetic_df[column] < real_min) |
            (synthetic_df[column] > real_max)
        ).sum()

        print(
            f"{column}: {outside} valori fuori range "
            f"(range reale: {real_min:.2f} - {real_max:.2f})"
        )

    print("\nValidazione completata!")


import matplotlib.pyplot as plt
import seaborn as sns


def plot_distributions():

    real_df = pd.read_csv("data/pima_diabetes.csv")
    synthetic_df = pd.read_csv("data/synthetic/pima_synthetic.csv")

    missing_columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    for column in missing_columns:
        real_df[column] = real_df[column].replace(0, np.nan)
        real_df[column] = real_df[column].fillna(
            real_df[column].median()
        )

    real_df = real_df.drop(columns=["Outcome"])

    columns = real_df.columns

    fig, axes = plt.subplots(4, 2, figsize=(14, 16))
    axes = axes.flatten()

    for i, column in enumerate(columns):

        sns.histplot(
            real_df[column],
            color="blue",
            stat="density",
            kde=True,
            label="Reale",
            ax=axes[i],
            alpha=0.4
        )

        sns.histplot(
            synthetic_df[column],
            color="orange",
            stat="density",
            kde=True,
            label="Sintetico",
            ax=axes[i],
            alpha=0.4
        )

        axes[i].set_title(column)
        axes[i].legend()

    plt.tight_layout()

    plt.savefig("data/synthetic/distribution_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()




if __name__ == "__main__":
    validate_synthetic_data()
    plot_distributions()
