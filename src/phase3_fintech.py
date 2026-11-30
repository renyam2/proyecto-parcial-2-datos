"""
Fase 3 - Entrenamiento y resultados: fintech_fraud (preguntas A1-A3).
Modelos según el catálogo del proyecto:
  - Regresión Logística: max_iter 150-300
  - XGBoost: 800-1000 árboles, lr=0.05
  - Red Neuronal: mínimo 50 épocas
"""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.utils import resample
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = 42
df = pd.read_csv("data/fintech_transacciones.csv")

FEATURES_NUM = ["monto", "hora", "intentos_pin", "edad", "ingreso_anual",
                "score_buro", "antiguedad_meses", "riesgo_historico"]
FEATURES_CAT = ["dispositivo", "categoria_mcc", "segmento"]

X = df[FEATURES_NUM + FEATURES_CAT].copy()
# valores faltantes legítimos de origen: imputación con mediana (numéricas)
X[FEATURES_NUM] = X[FEATURES_NUM].fillna(X[FEATURES_NUM].median())
for c in FEATURES_CAT:
    X[c] = X[c].fillna("NA")
X = pd.get_dummies(X, columns=FEATURES_CAT)
y = df["is_fraud"].values

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=rng)
scaler = StandardScaler().fit(Xtr)
Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)
print("Train:", len(Xtr), "Test:", len(Xte))

stats = {}

# ---------------- A1: XGBoost + análisis de umbral ----------------
xgb1 = xgb.XGBClassifier(n_estimators=900, learning_rate=0.05,
                          max_depth=6, subsample=0.8, random_state=rng,
                          eval_metric="logloss", n_jobs=-1)
xgb1.fit(Xtr_s, ytr, eval_set=[(Xte_s, yte)], verbose=False)
p = xgb1.predict_proba(Xte_s)[:, 1]
stats["A1_xgb_pr_auc"] = round(float(average_precision_score(yte, p)), 4)

def metrics_at(t):
    pred = (p >= t).astype(int)
    tp = int(((pred == 1) & (yte == 1)).sum())
    fp = int(((pred == 1) & (yte == 0)).sum())
    fn = int(((pred == 0) & (yte == 1)).sum())
    tn = int(((pred == 0) & (yte == 0)).sum())
    return {"recall": round(tp / (tp + fn), 4),
            "fp_rate": round(fp / (fp + tn), 4),
            "precision": round(tp / (tp + fp), 4) if tp + fp else None}

for t in (0.65, 0.82):
    stats[f"A1_umbral_{t}"] = metrics_at(t)

# tabla de trade-off completa (recall / fp / precisión vs umbral)
ts = np.arange(0.05, 0.99, 0.01)
tradeoff = []
for t in ts:
    m = metrics_at(t)
    tradeoff.append({"t": float(t), **m})
stats["A1_tradeoff"] = tradeoff
ok_recall = [x for x in tradeoff if x["recall"] >= 0.80]
if ok_recall:
    best_prec = max(ok_recall, key=lambda x: (x["precision"] or 0.0))
    min_fp = min(ok_recall, key=lambda x: x["fp_rate"])
    stats["A1_recall80_max_precision_thresh"] = best_prec["t"]
    stats["A1_recall80_max_precision_metrics"] = {k: v for k, v in best_prec.items() if k != "t"}
    stats["A1_recall80_min_fp_thresh"] = min_fp["t"]
    stats["A1_recall80_min_fp_metrics"] = {k: v for k, v in min_fp.items() if k != "t"}
    stats["A1_recall80_min_fp"] = min_fp["fp_rate"]
    stats["A1_feasible_fp_015"] = any(x["fp_rate"] < 0.015 for x in ok_recall)
else:
    stats["A1_recall80_max_precision_thresh"] = None
    stats["A1_recall80_min_fp_thresh"] = None
    stats["A1_recall80_min_fp"] = None
    stats["A1_feasible_fp_015"] = False
    stats["A1_recall80_max_precision_metrics"] = None
    stats["A1_recall80_min_fp_metrics"] = None

# ---------------- A2: PR-AUC RegLog vs XGB vs NN ----------------
lr = LogisticRegression(max_iter=300, random_state=rng)
lr.fit(Xtr_s, ytr)
p_lr = lr.predict_proba(Xte_s)[:, 1]
stats["A2_pr_auc_reglog"] = round(float(average_precision_score(yte, p_lr)), 4)
stats["A2_pr_auc_xgb"] = stats["A1_xgb_pr_auc"]

# NN: submuestreo estratificado (restricción computacional documentada)
n_sub = 1_000_000
idx = resample(np.arange(len(Xtr_s)), n_samples=n_sub,
                replace=False, stratify=ytr, random_state=rng)
Xtr_n, ytr_n = Xtr_s[idx].astype(np.float32), ytr[idx]
Xte_s32 = Xte_s.astype(np.float32)

class NN:
    """Red neuronal 2 capas ocultas (ReLU) + salida softmax, optimizador Adam."""
    def __init__(self, d_in, hidden=(128, 64), lr=1e-3, seed=42):
        r = np.random.default_rng(seed)
        dims = [d_in] + list(hidden) + [1]
        self.W = [r.normal(0, np.sqrt(2 / dims[i]), (dims[i], dims[i + 1])).astype(np.float32)
                  for i in range(len(dims) - 1)]
        self.b = [np.zeros(d, dtype=np.float32) for d in dims[1:]]
        self.lr = lr

    def _fwd(self, X):
        A = X
        acts = []
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            Z = A @ W + b
            A = np.maximum(Z, 0) if i < len(self.W) - 1 else Z
            acts.append(A)
        return acts, A

    def predict_proba(self, X):
        _, Z = self._fwd(X)
        p1 = 1.0 / (1.0 + np.exp(-Z))
        return np.column_stack([1.0 - p1, p1])

    def fit(self, X, y, Xv, yv, epochs=100, batch=4096):
        mW = [np.zeros_like(W) for W in self.W]
        vW = [np.zeros_like(W) for W in self.W]
        mb = [np.zeros_like(b) for b in self.b]
        vb = [np.zeros_like(b) for b in self.b]
        t = 0
        n = len(X)
        hist = {"train_loss": [], "val_loss": []}
        for ep in range(epochs):
            perm = np.random.permutation(n)
            tot = 0.0
            for i in range(0, n, batch):
                idx = perm[i:i + batch]
                Xb, yb = X[idx], y[idx]
                t += 1
                A = Xb
                acts = []
                for i, (W, b) in enumerate(zip(self.W, self.b)):
                    Z = A @ W + b
                    A = np.maximum(Z, 0) if i < len(self.W) - 1 else Z
                    acts.append(A)
                Z = A
                P1 = 1.0 / (1.0 + np.exp(-Z))
                ybf = yb.astype(np.float32)[:, None]
                tot += float(-(ybf * np.log(P1 + 1e-12)
                              + (1 - ybf) * np.log(1 - P1 + 1e-12)).sum())
                dZ = (P1 - ybf) / len(yb)
                gW = [None] * len(self.W)
                gb = [None] * len(self.b)
                dA = dZ
                for l in range(len(self.W) - 1, -1, -1):
                    X_input = acts[l - 1] if l > 0 else Xb
                    gW[l] = X_input.T @ dA
                    gb[l] = dA.sum(axis=0)
                    if l > 0:
                        dA = (dA @ self.W[l].T) * (acts[l - 1] > 0)
                for l in range(len(self.W)):
                    mW[l] = 0.9 * mW[l] + 0.1 * gW[l]
                    vW[l] = 0.999 * vW[l] + 0.001 * gW[l] ** 2
                    self.W[l] -= self.lr * mW[l] / np.sqrt(vW[l] + 1e-8)
                    mb[l] = 0.9 * mb[l] + 0.1 * gb[l]
                    vb[l] = 0.999 * vb[l] + 0.001 * gb[l] ** 2
                    self.b[l] -= self.lr * mb[l] / np.sqrt(vb[l] + 1e-8)
            hist["train_loss"].append(tot / n)
            hist["val_loss"].append(float(log_loss(yv, self.predict_proba(Xv), labels=[0, 1])))
        return hist

nn = NN(Xtr_n.shape[1])
hist = nn.fit(Xtr_n, ytr_n, Xte_s32, yte, epochs=100)
p_nn = nn.predict_proba(Xte_s32)[:, 1]
stats["A2_pr_auc_nn"] = round(float(average_precision_score(yte, p_nn)), 4)
stats["A2_nn_epochs"] = 100

fig, ax = plt.subplots(figsize=(7, 5))
key_map = {"RegLog": "A2_pr_auc_reglog", "XGBoost": "A2_pr_auc_xgb", "NN": "A2_pr_auc_nn"}
for name, pv, col in [("RegLog", p_lr, "#4C72B0"),
                      ("XGBoost", p, "#DD8452"),
                      ("NN", p_nn, "#C44E52")]:
    from sklearn.metrics import precision_recall_curve
    pr, rc, _ = precision_recall_curve(yte, pv)
    ax.plot(rc, pr, color=col, label=f"{name} (PR-AUC={stats[key_map[name]]:.4f})")
ax.set_xlabel("Recall")
ax.set_ylabel("Precisión")
ax.set_title("Curvas PR: RegLog vs XGBoost vs NN")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/figA_pr_curves.png", dpi=150)
plt.close(fig)

# Interacciones: importancia de features (XGB) + lift en datos
imp = sorted(zip(list(X.columns), xgb1.feature_importances_),
             key=lambda t: -t[1])[:10]
stats["A2_top_features_xgb"] = {k: round(float(v), 4) for k, v in imp}

# lift de interacción: madrugada x monto alto (top decil)
mad = Xte["hora"].between(0, 5)
alto = Xte["monto"] >= Xtr["monto"].quantile(0.9)
base = yte.mean()
m_only = yte[mad].mean()
a_only = yte[alto].mean()
ma = yte[mad & alto]
stats["A2_lift_interaccion"] = {
    "base": round(float(base), 4),
    "madrugada": round(float(m_only), 4),
    "monto_alto": round(float(a_only), 4),
    "madrugada_y_monto_alto": round(float(ma.mean()), 4),
    "lift_vs_producto_marginales": round(float(ma.mean() / (m_only * a_only)), 3),
}

# ---------------- A3: curvas de la NN y época de sobreajuste ----------------
train_loss = hist["train_loss"]
val_loss = hist["val_loss"]
epochs = np.arange(1, len(train_loss) + 1)
min_idx = int(np.argmin(val_loss))
divergence = int(epochs[min_idx + 1]) if min_idx + 1 < len(val_loss) else int(epochs[-1])
stats["A3_curvas"] = {"train_loss": [round(x, 5) for x in train_loss],
                      "val_loss": [round(x, 5) for x in val_loss]}
stats["A3_epoca_min_val_loss"] = int(epochs[min_idx])
stats["A3_epoca_divergencia"] = divergence

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(epochs, train_loss, label="pérdida de entrenamiento", color="#4C72B0")
ax.plot(epochs, val_loss, label="pérdida de validación", color="#C44E52")
ax.axvline(stats["A3_epoca_min_val_loss"], color="g", ls="--",
          label=f"mín. val_loss (época {stats['A3_epoca_min_val_loss']})")
if divergence:
    ax.axvline(divergence, color="k", ls=":", label=f"divergencia (época {divergence})")
ax.set_xlabel("Época")
ax.set_ylabel("Pérdida (logloss)")
ax.set_title("Curvas de entrenamiento de la red neuronal (A3)")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("figures/figA_nn_curves.png", dpi=150)
plt.close(fig)

with open("stats_fintech_fase3.json", "w") as f:
    json.dump(stats, f, indent=2, ensure_ascii=False)
print(json.dumps({k: v for k, v in stats.items() if k != "A3_curvas"}, indent=2, ensure_ascii=False))
