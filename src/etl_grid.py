"""
Fase 1 - ETL: smart_grid_energy.db
Objetivo: tabla unificada de lecturas para preguntas C1-C3.

Pasos (solo los indicados/necesarios):
1. Join lecturas_medidores + subestaciones (substation_id)
   y telemetria_clima (zona + hora_idx).
2. Normalización de `zona` (casing/espacios inconsistentes entre tablas).
3. Limpieza de sentinels:
   - voltaje_v (TEXT): strip, quitar sufijo ' V', cast a float;
     '' / 999999.9 / -999.0 / -50.0 -> NaN.
   - corriente_a, factor_potencia, consumo_kwh, temperatura_c:
     sentinels (>=900000) o negativos -> NaN.
4. Derivación de clase de sobrecarga (la BD NO trae etiqueta):
   3 clases por cuantiles del consumo horario válido:
   - 0 nominal:  consumo <  p50
   - 1 elevada:  p50 <= consumo < p90
   - 2 crítica:  consumo >= p90
   (Corroboración: corr(consumo, corriente) = 0.80 -> la clase es
   físicamente coherente con la corriente medida.)
"""
import sqlite3
import numpy as np
import pandas as pd

DB = "smart_grid_energy.db"
OUT = "data/grid_lecturas.csv"

con = sqlite3.connect(DB)
lec = pd.read_sql("SELECT * FROM lecturas_medidores", con)
sub = pd.read_sql("SELECT * FROM subestaciones", con)
clima = pd.read_sql("SELECT * FROM telemetria_clima", con)
con.close()

n0 = len(lec)
print(f"lecturas iniciales: {n0}")

lec["zona"] = lec["zona"].str.strip().str.lower()
lec.loc[lec["zona"].isin(["", None]), "zona"] = np.nan
clima["zona"] = clima["zona"].str.strip().str.lower()
clima.loc[clima["zona"].isin(["", None]), "zona"] = np.nan
sub["zona"] = sub["zona"].str.strip().str.lower()

# telemetria_clima: ~6 lecturas por (zona, hora) (multiples sensores) y
# 48,478 filas con zona vacia (orfanas, no enlazables) -> se agregan por
# (zona, hora_idx) para que el join sea 1:1.
n_clima_orfanas = clima["zona"].isna().sum() + (clima["zona"] == "").sum()
clima = clima[clima["zona"].notna() & (clima["zona"] != "")]
print(f"clima: orfanas (zona nula/vacia) descartadas: {n_clima_orfanas}")

def clean_voltaje(v):
    s = str(v).strip().removesuffix(" V")
    if s == "":
        return np.nan
    try:
        x = float(s)
    except ValueError:
        return np.nan
    return x if 0 < x < 900000 else np.nan

lec["voltaje_v"] = lec["voltaje_v"].map(clean_voltaje)

for col in ["corriente_a", "factor_potencia", "consumo_kwh"]:
    bad = (lec[col] >= 900000) | (lec[col] < 0)
    print(f"{col}: sentinels -> NaN: {bad.sum()}")
    lec[col] = lec[col].where(~bad)

bad_t = (clima["temperatura_c"] >= 900000) | (clima["temperatura_c"] < 0)
print(f"temperatura_c: sentinels -> NaN: {bad_t.sum()}")
clima["temperatura_c"] = clima["temperatura_c"].where(~bad_t)

clima_agg = (clima.groupby(["zona", "hora_idx"], as_index=False)
             [["temperatura_c", "humedad_pct", "velocidad_viento"]]
             .mean())
print(f"clima: {len(clima)} filas -> {len(clima_agg)} pares (zona, hora)")

# 274,828 lecturas traen zona NULL -> se imputa desde subestaciones (FK).
n_zona_null = lec["zona"].isna().sum()
sub2 = sub.rename(columns={"zona": "zona_sub"})
df = lec.merge(sub2, on="substation_id", how="left")
df["zona"] = df["zona"].fillna(df["zona_sub"])
df = df.drop(columns=["zona_sub"])
print(f"lecturas con zona NULL imputadas desde subestaciones: {n_zona_null}")

df = df.merge(clima_agg, on=["zona", "hora_idx"], how="left")
print(f"huérfanos tras join (deben ser 0): {df['anio_instalacion'].isna().sum()}")
print(f"cobertura clima tras join: {(df['temperatura_c'].notna().sum() / len(df)) * 100:.2f}%")

cons = df["consumo_kwh"].dropna()
p50, p90 = cons.quantile(0.50), cons.quantile(0.90)
print(f"p50={p50:.1f} kWh, p90={p90:.1f} kWh")
df["clase_sobrecarga"] = np.nan
df.loc[df["consumo_kwh"] < p50, "clase_sobrecarga"] = 0
df.loc[(df["consumo_kwh"] >= p50) & (df["consumo_kwh"] < p90), "clase_sobrecarga"] = 1
df.loc[df["consumo_kwh"] >= p90, "clase_sobrecarga"] = 2

df.to_csv(OUT, index=False)
print(f"filas finales: {len(df)} -> {OUT}")
print(df["clase_sobrecarga"].value_counts().sort_index().to_dict())
