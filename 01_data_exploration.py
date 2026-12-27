import pandas as pd
import numpy as np

# Percorso del dataset
file_path = "data/pima_diabetes.csv"

# Caricamento del dataset
df = pd.read_csv(file_path)

# Colonne cliniche in cui lo zero rappresenta un dato mancante
columns_with_missing = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

# Sostituzione degli zeri con NaN
df[columns_with_missing] = df[columns_with_missing].replace(0, np.nan)

# Imputazione dei valori mancanti con la mediana
for column in columns_with_missing:
    median_value = df[column].median()
    df[column] = df[column].fillna(median_value)

# Verifica dei valori mancanti
print("\nVERIFICA DOPO IMPUTAZIONE")
print(df[columns_with_missing].isnull().sum())

print("\nSTATISTICHE DESCRITTIVE")
print(df[columns_with_missing].describe())

# Dimensioni del dataset
print("DIMENSIONI DATASET")
print(df.shape)

# Prime 5 righe
print("\nPRIME 5 RIGHE")
print(df.head())

# Informazioni sulle colonne
print("\nINFORMAZIONI DATASET")
df.info()

# Valori mancanti
print("\nVALORI MANCANTI")
print(df.isnull().sum())

# Analisi degli zeri nelle variabili cliniche
columns_to_check = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

print("\nANALISI DEGLI ZERI")

for column in columns_to_check:
    zero_count = (df[column] == 0).sum()
    percentage = (zero_count / len(df)) * 100

    print(f"{column}: {zero_count} zeri ({percentage:.2f}%)")

    print("\nVERIFICA VALORI MANCANTI DOPO IMPUTAZIONE")
print(df.isnull().sum())

print("\nDIMENSIONI FINALI")
print(df.shape)

from sklearn.preprocessing import MinMaxScaler

# Separazione delle caratteristiche dalla variabile target
X = df.drop(columns=["Outcome"])
y = df["Outcome"]

# Creazione dello scaler
scaler = MinMaxScaler()

# Normalizzazione delle variabili
X_scaled = scaler.fit_transform(X)

# Conversione in DataFrame
X_scaled = pd.DataFrame(
    X_scaled,
    columns=X.columns
)

print("\nVERIFICA NORMALIZZAZIONE")
print(X_scaled.describe())

print("\nVALORI MINIMI")
print(X_scaled.min())

print("\nVALORI MASSIMI")
print(X_scaled.max())

# Normalizzazione MinMaxScaler #

from sklearn.preprocessing import MinMaxScaler

# Separazione delle caratteristiche dalla variabile target
X = df.drop(columns=["Outcome"])
y = df["Outcome"]

# Creazione dello scaler
scaler = MinMaxScaler()

# Normalizzazione delle variabili
X_scaled = scaler.fit_transform(X)

# Conversione in DataFrame
X_scaled = pd.DataFrame(
    X_scaled,
    columns=X.columns
)

print("\nVERIFICA NORMALIZZAZIONE")
print(X_scaled.describe())

print("\nVALORI MINIMI")
print(X_scaled.min())

print("\nVALORI MASSIMI")
print(X_scaled.max())

import joblib
import os

# Ricostruzione del dataset preprocessato
df_processed = X_scaled.copy()
df_processed["Outcome"] = y.values

# Creazione della cartella processed
os.makedirs("data/processed", exist_ok=True)

# Salvataggio del dataset
df_processed.to_csv(
    "data/processed/pima_processed.csv",
    index=False
)

# Salvataggio dello scaler
joblib.dump(
    scaler,
    "data/processed/scaler.pkl"
)

print("\nSALVATAGGIO COMPLETATO")
print("Dataset:", df_processed.shape)
print("File CSV e scaler salvati in data/processed/")