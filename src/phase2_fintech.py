"""
Fase 2 - Caracterización de variables: fintech_fraud (preguntas A1-A3).
Genera figuras y estadísticas de caracterización (sin entrenamiento).
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("data/fintech_transacciones.csv")
stats = {}

# --- Tasa de fraude global y por hora (A2: interacción horario) ---
stats["n_filas"] = len(df)
stats["tasa_fraude"] = float(df["is_fraud"].mean())
by_hora = df.groupby("hora")["is_fraud"].mean()
stats["tasa_fraude_por_hora"] = {int(k): round(float(v), 4) for k, v in by_hora.items()}
madrugada = df[df["hora"].between(0, 5)]
stats["tasa_fraude_madrugada_0_5"] = round(float(madrugada["is_fraud"].mean()), 4)
stats["tasa_fraude_resto"] = round(float(df[~df["hora"].between(0, 5)]["is_fraud"].mean()), 4)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(by_hora.index, by_hora.values, color="#4C72B0")
ax.axhline(stats["tasa_fraude"], color="k", ls="--", lw=1)
ax.set_xlabel("Hora del día")
ax.set_ylabel("Tasa de fraude")
ax.set_title("Tasa de fraude por hora del día")
fig.tight_layout()
fig.savefig("figures/figA_hora.png", dpi=150)
plt.close(fig)

# --- Distribución de monto por clase (A2: monto alto) ---
fig, ax = plt.subplots(figsize=(8, 4.5))
for c, col in [(0, "#4C72B0"), (1, "#C44E52")]:
    v = df.loc[df["is_fraud"] == c, "monto"]
    ax.hist(v, bins=60, range=(0, 5000), alpha=0.6, label=f"clase {c}", color=col)
ax.set_xlabel("Monto (moneda local)")
ax.set_ylabel("Frecuencia")
ax.set_title("Distribución del monto por clase (recorte 0–5000)")
ax.legend()
fig.tight_layout()
fig.savefig("figures/figA_monto.png", dpi=150)
plt.close(fig)
stats["monto_mediana_legit"] = round(float(df.loc[df["is_fraud"] == 0, "monto"].median()), 2)
stats["monto_mediana_fraude"] = round(float(df.loc[df["is_fraud"] == 1, "monto"].median()), 2)

# --- Tasa de fraude por MCC y por dispositivo (A2) ---
mcc = df.dropna(subset=["categoria_mcc"]).groupby("categoria_mcc")["is_fraud"].agg(["mean", "count"])
disp = df.dropna(subset=["dispositivo"]).groupby("dispositivo")["is_fraud"].agg(["mean", "count"])
stats["tasa_fraude_por_mcc"] = {k: round(float(v), 4) for k, v in mcc["mean"].items()}
stats["tasa_fraude_por_dispositivo"] = {k: round(float(v), 4) for k, v in disp["mean"].items()}

fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
axes[0].bar(mcc.index, mcc["mean"], color="#4C72B0")
axes[0].set_title("Tasa de fraude por MCC")
axes[0].set_ylabel("Tasa de fraude")
axes[0].tick_params(axis="x", rotation=30)
axes[1].bar(disp.index, disp["mean"], color="#DD8452")
axes[1].set_title("Tasa de fraude por dispositivo")
axes[1].set_ylabel("Tasa de fraude")
axes[1].tick_params(axis="x", rotation=30)
fig.tight_layout()
fig.savefig("figures/figA_mcc_disp.png", dpi=150)
plt.close(fig)

# --- Interacción MCC x madrugada (A2) ---
df["madrugada"] = df["hora"].between(0, 5).astype(int)
inter = (df.dropna(subset=["categoria_mcc"])
         .groupby(["categoria_mcc", "madrugada"])["is_fraud"]
         .agg(["mean", "count"]))
stats["interaccion_mcc_madrugada"] = {
    f"{mcc_}/{mad}": round(float(t), 4)
    for (mcc_, mad), t in inter["mean"].items()
}

# --- Variables cliente/comercio por clase (contexto A1) ---
for col in ["edad", "ingreso_anual", "score_buro", "antiguedad_meses", "riesgo_historico"]:
    stats[f"{col}_mediana_legit"] = round(float(df.loc[df["is_fraud"] == 0, col].median()), 2)
    stats[f"{col}_mediana_fraude"] = round(float(df.loc[df["is_fraud"] == 1, col].median()), 2)
stats["intentos_pin_mediana_legit"] = float(df.loc[df["is_fraud"] == 0, "intentos_pin"].median())
stats["intentos_pin_mediana_fraude"] = float(df.loc[df["is_fraud"] == 1, "intentos_pin"].median())

with open("stats_fintech.json", "w") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)
print(json.dumps(stats, indent=2, ensure_ascii=False))
