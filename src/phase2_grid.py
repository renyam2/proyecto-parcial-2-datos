"""
Fase 2 - Caracterización de variables: smart_grid_energy (preguntas C1-C3).
Genera figuras y estadísticas de caracterización (sin entrenamiento).
"""
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("data/grid_lecturas.csv")
stats = {}
stats["n_filas"] = len(df)
stats["clases"] = {int(k): int(v) for k, v in df["clase_sobrecarga"].value_counts().sort_index().items()}

# --- Distribución del consumo y clases ---
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].hist(df["consumo_kwh"].dropna(), bins=80, color="#4C72B0")
axes[0].set_xlabel("consumo_kwh")
axes[0].set_title("Distribución del consumo horario")
vc = df["clase_sobrecarga"].value_counts().sort_index()
axes[1].bar(vc.index, vc.values, color=["#4C72B0", "#DD8452", "#C44E52"])
axes[1].set_xlabel("clase_sobrecarga (0 nominal, 1 elevada, 2 crítica)")
axes[1].set_title("Frecuencia de clases")
fig.tight_layout()
fig.savefig("figures/figC_consumo.png", dpi=150)
plt.close(fig)

# --- C1: subconjunto zonas industriales con temperatura > 30 C ---
ind = df[(df["zona"] == "norte_industrial") & (df["temperatura_c"] > 30)]
stats["C1_subconjunto_industrial_temp30"] = {
    "n_filas": len(ind),
    "clases": {int(k): int(v) for k, v in ind["clase_sobrecarga"].value_counts().sort_index().items()},
    "tasa_critica": round(float((ind["clase_sobrecarga"] == 2).mean()), 4),
}
stats["C1_total_industrial"] = int((df["zona"] == "norte_industrial").sum())
stats["C1_total_temp_gt_30"] = int((df["temperatura_c"] > 30).sum())

# --- C2: PCA de variables físicas ---
vars_pca = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c"]
X = df[vars_pca].dropna()
Xs = (X - X.mean()) / X.std()
pca = PCA(n_components=3)
pca.fit(Xs)
loadings = pd.DataFrame(pca.components_.T, index=vars_pca,
                        columns=[f"PC{i+1}" for i in range(3)])
stats["C2_varianza_por_componente"] = [round(float(x), 4) for x in pca.explained_variance_ratio_]
stats["C2_loadings"] = loadings.round(4).to_dict()

# Promedio de PC1 por clase (separación nominal vs elevada)
Xc = X.copy()
Xc["clase"] = df.loc[X.index, "clase_sobrecarga"]
Xc["PC1"] = pca.transform(Xs)[:, 0]
stats["C2_PC1_promedio_por_clase"] = {
    int(k): round(float(v), 4)
    for k, v in Xc.groupby("clase")["PC1"].mean().items()
}

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(range(3), pca.explained_variance_ratio_ * 100, color="#4C72B0")
ax.set_xlabel("Componente")
ax.set_ylabel("Varianza explicada (%)")
ax.set_title("PCA: varianza explicada (voltaje, corriente, FP, temperatura)")
fig.tight_layout()
fig.savefig("figures/figC_pca_var.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4.5))
loadings.plot(kind="bar", ax=ax)
ax.set_ylabel("Carga (loading)")
ax.set_title("Loadings PCA por variable física")
ax.legend(title="", loc="center left", bbox_to_anchor=(1.01, 0.5))
fig.tight_layout()
fig.savefig("figures/figC_pca_loadings.png", dpi=150)
plt.close(fig)

# --- C3: subestaciones pre-2005 vs modernas ---
df["pre_2005"] = (df["anio_instalacion"] < 2005).astype(int)
g = df.groupby("pre_2005")["clase_sobrecarga"].agg(
    n="count", critica=lambda s: int((s == 2).sum()))
g["tasa_critica"] = (g["critica"] / g["n"]).round(4)
stats["C3_por_generacion"] = {
    int(k): {"n": int(r["n"]), "criticas": int(r["critica"]),
             "tasa_critica": float(r["tasa_critica"])}
    for k, r in g.iterrows()
}
stats["C3_n_sub_pre_2005"] = int((df["anio_instalacion"] < 2005).sum())
stats["C3_n_sub_modernas"] = int((df["anio_instalacion"] >= 2005).sum())

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar([0, 1], g["tasa_critica"].values, color=["#C44E52", "#4C72B0"])
ax.set_xticks([0, 1])
ax.set_xticklabels(["pre-2005", "modernas (>=2005)"])
ax.set_ylabel("Tasa de eventos críticos (clase 2)")
ax.set_title("Frecuencia de sobrecarga crítica por generación de subestación")
fig.tight_layout()
fig.savefig("figures/figC_generacion.png", dpi=150)
plt.close(fig)

with open("stats_grid.json", "w") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False, default=str)
print(json.dumps(stats, indent=2, ensure_ascii=False, default=str))
