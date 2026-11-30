"""
Fase 2 - Caracterización de variables: ecommerce_churn_ltv (preguntas B1-B3).
Genera figuras y estadísticas de caracterización (sin entrenamiento).
"""
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("data/ecommerce_usuarios.csv")
stats = {}
stats["n_usuarios"] = len(df)
stats["clases"] = df["riesgo_abandono"].value_counts().sort_index().to_dict()

CL12 = df[df["riesgo_abandono"].isin([1, 2])]

# --- B1: variables navegación + logística, clase 1 vs clase 2 ---
vars_b1 = ["tasa_rebote", "duracion_promedio_sesion", "dias_envio", "tasa_devoluciones"]
stats["B1_resumen_por_clase"] = {
    int(c): {v: round(float(df.loc[df["riesgo_abandono"] == c, v].mean()), 4)
             for v in vars_b1}
    for c in (0, 1, 2)
}

# AUC de cada variable individual (binaria clase1 vs clase2)
aucs = {}
for v in vars_b1:
    d = CL12.dropna(subset=[v])
    aucs[v] = round(float(roc_auc_score(d["riesgo_abandono"], d[v])), 4)
stats["B1_auc_individual"] = aucs

# AUC combinada de las 4 variables (RegLog rápida, solo caracterización)
d = CL12.dropna(subset=vars_b1)
lr = LogisticRegression(max_iter=300)
lr.fit(d[vars_b1], d["riesgo_abandono"])
stats["B1_auc_combinada_4vars"] = round(float(roc_auc_score(d["riesgo_abandono"], lr.predict_proba(d[vars_b1])[:, 1])), 4)

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
for ax, v in zip(axes.ravel(), vars_b1):
    for c, col in [(1, "#DD8452"), (2, "#C44E52")]:
        vals = df.loc[df["riesgo_abandono"] == c, v].dropna()
        ax.hist(vals, bins=60, alpha=0.6, label=f"clase {c}", color=col)
    ax.set_title(v)
    ax.legend()
fig.suptitle("Variables de navegación y logística: clase 1 (medio) vs clase 2 (alto)")
fig.tight_layout()
fig.savefig("figures/figB_vars.png", dpi=150)
plt.close(fig)

# --- B2: PCA del comportamiento del cliente ---
vars_pca = ["n_sesiones", "tasa_rebote", "duracion_promedio_sesion",
            "paginas_promedio_sesion", "n_ordenes", "total_pagado",
            "dias_envio", "tasa_devoluciones", "calificacion_promedio"]
X = df[vars_pca].dropna()
Xs = (X - X.mean()) / X.std()
pca_full = PCA()
pca_full.fit(Xs)
evr = pca_full.explained_variance_ratio_
stats["B2_varianza_cumulativa_5comp"] = round(float(evr[:5].sum()), 4)
stats["B2_varianza_por_componente"] = [round(float(x), 4) for x in evr[:10]]

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(range(1, len(evr) + 1), evr, color="#4C72B0")
ax.axhline(evr[:5].sum(), color="r", ls="--", lw=1,
           label=f"5 comp = {evr[:5].sum() * 100:.1f}%")
ax.set_xlabel("Componente principal")
ax.set_ylabel("Varianza explicada")
ax.set_title("Varianza explicada por componente (PCA, 9 variables)")
ax.legend()
fig.tight_layout()
fig.savefig("figures/figB_pca.png", dpi=150)
plt.close(fig)

# --- B3: distribución de clases por canal (base para FN) ---
canal_clases = df.groupby("canal_adquisicion")["riesgo_abandono"].value_counts().unstack()
stats["B3_clases_por_canal"] = {
    k: {int(ci): int(n) for ci, n in row.items()}
    for k, row in canal_clases.iterrows()
}
stats["B3_tasa_clase2_por_canal"] = {
    k: round(float(row.get(2, 0) / row.sum()), 4)
    for k, row in canal_clases.iterrows()
}

with open("stats_churn.json", "w") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False, default=str)
print(json.dumps(stats, indent=2, ensure_ascii=False, default=str))
