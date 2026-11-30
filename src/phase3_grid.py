"""
Fase 3 - Entrenamiento y resultados: smart_grid_energy (preguntas C1-C3).
  C1: Red Neuronal clasifica eventos críticos (clase 2) en zonas industriales con T>30C.
  C2: PCA sobre variables físicas (voltaje_v, corriente_a, factor_potencia, temperatura_c).
  C3: error de clasificación pre-2005 vs modernas.
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, precision_recall_fscore_support, recall_score, precision_score
from sklearn.decomposition import PCA
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
sys.path.insert(0, ".")
from nn_util import NN

rng = 42
df = pd.read_csv("data/grid_lecturas.csv")

NUM = ["voltaje_v", "corriente_a", "factor_potencia", "consumo_kwh",
       "temperatura_c", "humedad_pct", "velocidad_viento", "capacidad_mw", "anio_instalacion"]
df[NUM] = df[NUM].fillna(df[NUM].median())

stats = {}
X = df[NUM].values.astype(np.float64)
y = df["clase_sobrecarga"].astype(int).values
stats["n_filas"] = len(df)

# ---------------- C1: NN en subconjunto industrial T>30C ----------------
ind = df[(df["zona"] == "norte_industrial") & (df["temperatura_c"] > 30)]
Xi = ind[NUM].values.astype(np.float64)
yi = ind["clase_sobrecarga"].astype(int).values

# Entrenar NN sobre el subconjunto (clase crítica) - 3 clases
Xtr, Xte, ytr, yte = train_test_split(Xi, yi, test_size=0.25, stratify=yi, random_state=rng)
sc = StandardScaler().fit(Xtr)
Xtr_s, Xte_s = sc.transform(Xtr).astype(np.float32), sc.transform(Xte).astype(np.float32)

# NN: multiclase (3 clases)
nn = NN(Xtr_s.shape[1], hidden=(64, 32), lr=1e-3, n_classes=3)
hist = nn.fit(Xtr_s, ytr, Xte_s, yte, epochs=50, batch=4096)

# predicción última época
P = nn._softmax_prob(Xte_s)
pred = P.argmax(axis=1)
recall_c2 = recall_score(yte, pred, labels=[2], average="macro")
prec_c2 = precision_score(yte, pred, labels=[2], average="macro", zero_division=0)
stats["C1_nn_epoca_min_val_loss"] = int(np.argmin(hist["val_loss"]) + 1)
stats["C1_nn_val_loss_final"] = round(float(hist["val_loss"][-1]), 5)
stats["C1_nn_recall_c2"] = round(float(recall_c2), 4)
stats["C1_nn_precision_c2"] = round(float(prec_c2), 4)
stats["C1_nn_val_loss"] = hist["val_loss"]  # curva
stats["C1_nn_train_loss"] = hist["train_loss"]

# curvas de la NN
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(hist["train_loss"], label="train", color="#4C72B0")
ax.plot(hist["val_loss"], label="val", color="#C44E52")
ax.set_xlabel("Época")
ax.set_ylabel("Pérdida (entropía cruzada)")
ax.set_title("NN (C1): curvas de entrenamiento - criticidad")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/figC_nn_curves.png", dpi=150)
plt.close(fig)

# ---------------- C2: PCA sobre variables físicas ----------------
vars_phys = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c"]
Xp = df[vars_phys].values.astype(np.float64)
Xp_s = StandardScaler().fit_transform(Xp)
pca = PCA(n_components=3)
Xp_pca = pca.fit_transform(Xp_s)
stats["C2_varianza_por_componente"] = [round(float(x), 4) for x in pca.explained_variance_ratio_]
loadings = pd.DataFrame(np.array(pca.components_).T, index=vars_phys,
                        columns=["PC1", "PC2", "PC3"])
stats["C2_loadings"] = loadings.round(4).to_dict()

# separación nominal (clase 0) vs elevada (clase 1): PC1
Xc = pd.DataFrame({"PC1": Xp_pca[:, 0], "clase": y})
stats["C2_PC1_promedio_por_clase"] = {
    int(k): round(float(v), 4) for k, v in Xc.groupby("clase")["PC1"].mean().items()
}
# brecha nominal vs elevada
nom = Xc[Xc["clase"] == 0]["PC1"]
sev = Xc[Xc["clase"] == 1]["PC1"]
stats["C2_separacion_nominal_vs_elevada_PC1"] = {
    "delta_media_PC1": round(float(sev.mean() - nom.mean()), 4),
    "std_nominal": round(float(nom.std()), 4),
    "std_elevada": round(float(sev.std()), 4),
    "separation_z_score": round(float((sev.mean() - nom.mean()) / np.sqrt(0.5 * (nom.var() + sev.var()))), 4),
}

# ---------------- C3: error de clasificación pre-2005 vs modernas ----------------
modern = (df["anio_instalacion"] >= 2005).astype(int).values
# XGBoost (3 clases) entrenado sobre todo
sc_full = StandardScaler().fit(X)
X_full = sc_full.transform(X)
xgb_full = xgb.XGBClassifier(n_estimators=900, learning_rate=0.05, max_depth=8,
                             subsample=0.8, random_state=rng, n_jobs=-1,
                             eval_metric="mlogloss")

# train/test split por substation generation para medir error por generación
Xtr, Xte, ytr, yte, m_tr, m_te = train_test_split(
    X_full, y, modern, test_size=0.25, stratify=y, random_state=rng)
xgb_full.fit(Xtr, ytr)
pred_te = xgb_full.predict(Xte)
stats["C3_error_full_global"] = round(float((pred_te != yte).mean()), 4)
err_modern = float((pred_te[m_te == 1] != yte[m_te == 1]).mean())
err_pre = float((pred_te[m_te == 0] != yte[m_te == 0]).mean())
stats["C3_error_pre_2005"] = round(err_pre, 4)
stats["C3_error_modernas"] = round(err_modern, 4)
stats["C3_n_pre_2005_test"] = int((m_te == 0).sum())
stats["C3_n_modernas_test"] = int((m_te == 1).sum())
stats["C3_f1_full"] = round(float(f1_score(yte, pred_te, average="macro")), 4)

# tasa de eventos críticos por generación (sin clasificar, solo frecuencia)
stats["C3_tasa_critica_pre_2005"] = round(float((df.loc[df["anio_instalacion"] < 2005, "clase_sobrecarga"] == 2).mean()), 4)
stats["C3_tasa_critica_modernas"] = round(float((df.loc[df["anio_instalacion"] >= 2005, "clase_sobrecarga"] == 2).mean()), 4)

with open("stats_grid_fase3.json", "w") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)
print(json.dumps(stats, indent=2, ensure_ascii=False))
