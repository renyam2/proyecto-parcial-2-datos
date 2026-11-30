"""
Fase 3 - Entrenamiento y resultados: ecommerce_churn_ltv (preguntas B1-B3).
  B1: variables de navegación/logística discriminar clase 1 vs clase 2.
  B2: PCA 5 componentes; RegLog vs XGBoost; Macro F1 (full vs PCA-5).
  B3: falsos negativos en abandono alto por canal de adquisición.
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_fscore_support, classification_report
from sklearn.utils import resample
import xgboost as xgb

rng = 42
df = pd.read_csv("data/ecommerce_usuarios.csv")

NUM_VARS = ["edad", "n_sesiones", "tasa_rebote", "duracion_promedio_sesion",
            "paginas_promedio_sesion", "n_ordenes", "total_pagado",
            "dias_envio", "tasa_devoluciones", "calificacion_promedio"]
B1_VARS = ["tasa_rebote", "duracion_promedio_sesion", "dias_envio", "tasa_devoluciones"]
BEHAV_VARS = ["n_sesiones", "tasa_rebote", "duracion_promedio_sesion",
              "paginas_promedio_sesion", "n_ordenes", "total_pagado",
              "dias_envio", "tasa_devoluciones", "calificacion_promedio"]

df[NUM_VARS] = df[NUM_VARS].fillna(df[NUM_VARS].median())
df["canal_adquisicion"] = df["canal_adquisicion"].fillna("NA")
df["suscripcion_prime"] = df["suscripcion_prime"].fillna(0).astype(int)

stats = {}

# ---------------- B1 ----------------
d12 = df[df["riesgo_abandono"].isin([1, 2])].copy()
X = d12[B1_VARS]
y = d12["riesgo_abandono"].astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=rng)
sc = StandardScaler().fit(Xtr)
lr = LogisticRegression(max_iter=300, random_state=rng)
lr.fit(sc.transform(Xtr), ytr)
p = lr.predict_proba(sc.transform(Xte))[:, 1]
auc = roc_auc_score(yte, p)
stats["B1_auc_clase1_vs_clase2"] = round(float(auc), 4)
stats["B1_coefs"] = {v: round(float(c), 4) for v, c in zip(B1_VARS, lr.coef_[0])}
stats["B1_intercept"] = round(float(lr.intercept_[0]), 4)
stats["B1_n_clase1"] = int((y == 1).sum())
stats["B1_n_clase2"] = int((y == 2).sum())

# ---------------- B2 ----------------
Xfull = df[BEHAV_VARS].copy()
yfull = df["riesgo_abandono"].astype(int)
Xtr, Xte, ytr, yte = train_test_split(Xfull, yfull, test_size=0.25, stratify=yfull, random_state=rng)
sc = StandardScaler().fit(Xtr)
Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)

pca = PCA(n_components=5)
Xtr_pca = pca.fit_transform(Xtr_s)
Xte_pca = pca.transform(Xte_s)
stats["B2_varianza_5comp"] = round(float(pca.explained_variance_ratio_.sum()), 4)
stats["B2_varianza_por_comp"] = [round(float(x), 4) for x in pca.explained_variance_ratio_]

# full-feature models
lr_full = LogisticRegression(max_iter=300, random_state=rng)
lr_full.fit(Xtr_s, ytr)
f1_full_lr = f1_score(yte, lr_full.predict(Xte_s), average="macro")

xgb_full = xgb.XGBClassifier(n_estimators=900, learning_rate=0.05, max_depth=8,
                            subsample=0.8, random_state=rng, n_jobs=-1,
                            eval_metric="mlogloss")
xgb_full.fit(Xtr_s, ytr)
f1_full_xgb = f1_score(yte, xgb_full.predict(Xte_s), average="macro")

# PCA-5 models
lr_pca = LogisticRegression(max_iter=300, random_state=rng)
lr_pca.fit(Xtr_pca, ytr)
f1_pca_lr = f1_score(yte, lr_pca.predict(Xte_pca), average="macro")

xgb_pca = xgb.XGBClassifier(n_estimators=900, learning_rate=0.05, max_depth=8,
                            subsample=0.8, random_state=rng, n_jobs=-1,
                            eval_metric="mlogloss")
xgb_pca.fit(Xtr_pca, ytr)
f1_pca_xgb = f1_score(yte, xgb_pca.predict(Xte_pca), average="macro")

stats["B2_f1_reglog_full"] = round(float(f1_full_lr), 4)
stats["B2_f1_xgb_full"] = round(float(f1_full_xgb), 4)
stats["B2_f1_reglog_pca5"] = round(float(f1_pca_lr), 4)
stats["B2_f1_xgb_pca5"] = round(float(f1_pca_xgb), 4)
stats["B2_degradation_reglog"] = round(float(f1_full_lr - f1_pca_lr), 4)
stats["B2_degradation_xgb"] = round(float(f1_full_xgb - f1_pca_xgb), 4)
stats["B2_loadings_pca"] = pd.DataFrame(pca.components_.T, index=BEHAV_VARS,
                                       columns=[f"PC{i+1}" for i in range(5)]).round(4).to_dict()

# ---------------- B3 ----------------
# Clasificador binario (clase 2 vs no clase 2) sobre variables B1 (navegación+logística)
d_high = df[df["riesgo_abandono"].isin([1, 2])].copy()  # clase1/2 como contexto
d2 = df[df["riesgo_abandono"] == 2]
d_rest = df[df["riesgo_abandono"] != 2]
db = pd.concat([d2, d_rest])
db["high"] = (db["riesgo_abandono"] == 2).astype(int)
X = db[B1_VARS].values
y = db["high"].values.astype(int)
ch = db["canal_adquisicion"].values
Xtr, Xte, ytr, yte, dtr, dte = train_test_split(
    X, y, ch, test_size=0.25, stratify=y, random_state=rng)
sc = StandardScaler().fit(Xtr)
clf = LogisticRegression(max_iter=300, random_state=rng)
clf.fit(sc.transform(Xtr), ytr)
pred_te = clf.predict(sc.transform(Xte))

# FN = clase 2 detectada como no-clase-2 (pred==0) por canal
fn = (pred_te == 0) & (yte == 1)
fn_by_channel = {}
for c in np.unique(dte):
    mask = (dte == c) & fn
    n_fn = int(mask.sum())
    n_total_class2 = int((dte == c).sum())
    fn_by_channel[c] = {"FN": n_fn, "clase2_total": n_total_class2,
                        "tasa_FN": round(float(n_fn / n_total_class2), 4) if n_total_class2 else None}

stats["B3_fn_por_canal"] = fn_by_channel
stats["B3_canal_mas_FN"] = max(fn_by_channel, key=lambda c: fn_by_channel[c]["FN"])

with open("stats_churn_fase3.json", "w") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)
print(json.dumps(stats, indent=2, ensure_ascii=False))
