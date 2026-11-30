"""
Fase 1 - ETL: fintech_fraud.db
Objetivo: tabla unificada de transacciones para preguntas A1-A3.

Pasos (solo los indicados/necesarios):
1. Join transacciones + clientes + comercios (FK sin huérfanos).
2. Limpieza de sentinels en `monto` (>=900000 o negativo -> fila descartada).
3. Normalización de categorías con casing/espacios inconsistentes
   (categoria_mcc, dispositivo) -> strip + lower.
4. Extracción de `hora` desde timestamp (necesaria para A2: madrugada).
5. `is_fraud` NO se modifica: el ruido de ~1.5% de etiquetas invertidas ya
   existe en la BD (indicado en A3); se documenta, no se agrega.
"""
import sqlite3
import numpy as np
import pandas as pd

DB = "fintech_fraud.db"
OUT = "data/fintech_transacciones.csv"

con = sqlite3.connect(DB)
tx = pd.read_sql("SELECT * FROM transacciones", con)
cli = pd.read_sql("SELECT * FROM clientes", con)
com = pd.read_sql("SELECT * FROM comercios", con)
con.close()

n0 = len(tx)
print(f"transacciones iniciales: {n0}")

mask_monto = (tx["monto"] >= 900000) | (tx["monto"] < 0)
print(f"filas con monto sentinel/negativo descartadas: {mask_monto.sum()}")
tx = tx[~mask_monto]

tx["dispositivo"] = tx["dispositivo"].str.strip().str.lower()
tx.loc[tx["dispositivo"].isin(["", None]), "dispositivo"] = np.nan
com["categoria_mcc"] = com["categoria_mcc"].str.strip().str.lower()
com.loc[com["categoria_mcc"].isin(["", None]), "categoria_mcc"] = np.nan

df = tx.merge(cli, on="client_id", how="left").merge(com, on="merchant_id", how="left")
print(f"huérfanos tras join (deben ser 0): "
      f"{df['edad'].isna().sum()}")
print(f"valores faltantes legítimos: mcc={df['categoria_mcc'].isna().sum()}, "
      f"dispositivo={df['dispositivo'].isna().sum()}")

df["hora"] = pd.to_datetime(df["timestamp"]).dt.hour

df.to_csv(OUT, index=False)
print(f"filas finales: {len(df)} -> {OUT}")
print(df["categoria_mcc"].value_counts().to_dict())
print(df["dispositivo"].value_counts().to_dict())
print(f"tasa de fraude en limpio: {df['is_fraud'].mean():.4f}")
