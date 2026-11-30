"""Red neuronal compacta (NumPy) con optimizador Adam, para uso en fases 2/3."""
import numpy as np


class NN:
    """2 capas ocultas (ReLU) + salida sigmoid binaria o softmax multiclase."""

    def __init__(self, d_in, hidden=(128, 64), lr=1e-3, seed=42, n_classes=2):
        r = np.random.default_rng(seed)
        dims = [d_in] + list(hidden) + [n_classes]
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
        if self.W[-1].shape[1] == 1:
            p = 1.0 / (1.0 + np.exp(-Z))
            return np.column_stack([1.0 - p, p])
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def _softmax_prob(self, X):
        _, Z = self._fwd(X)
        Z = Z - Z.max(axis=1, keepdims=True)
        E = np.exp(Z)
        return E / E.sum(axis=1, keepdims=True)

    def fit(self, X, y, Xv=None, yv=None, epochs=100, batch=4096):
        # y codificado como clase única (int) para softmax;
        # para binaria, y es 0/1.
        is_binary = self.W[-1].shape[1] == 1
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
                Xb = X[idx]
                yb = y[idx]
                t += 1
                A = Xb
                acts = []
                for i_, (W, b) in enumerate(zip(self.W, self.b)):
                    Z = A @ W + b
                    A = np.maximum(Z, 0) if i_ < len(self.W) - 1 else Z
                    acts.append(A)
                if is_binary:
                    Z = acts[-1]
                    P1 = 1.0 / (1.0 + np.exp(-Z))
                    ybf = yb.astype(np.float32)[:, None]
                    tot += float(-(ybf * np.log(P1 + 1e-12)
                                   + (1 - ybf) * np.log(1 - P1 + 1e-12)).sum())
                    dZ = (P1 - ybf) / len(yb)
                else:
                    # one-hot y para softmax
                    k = self.W[-1].shape[1]
                    Y = np.zeros((len(yb), k), dtype=np.float32)
                    Y[np.arange(len(yb)), yb] = 1.0
                    Z = acts[-1]
                    Zs = Z - Z.max(axis=1, keepdims=True)
                    Es = np.exp(Zs)
                    P = Es / Es.sum(axis=1, keepdims=True)
                    tot += float(-np.sum(Y * np.log(P + 1e-12)))
                    dZ = (P - Y) / len(yb)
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
            if Xv is not None:
                if is_binary:
                    P1v = self.predict_proba(Xv)[:, 1]
                    yv = yv.astype(np.float32)
                    vloss = float(-(yv * np.log(P1v + 1e-12)
                                   + (1 - yv) * np.log(1 - P1v + 1e-12)).mean())
                else:
                    k = self.W[-1].shape[1]
                    Yv = np.zeros((len(yv), k), dtype=np.float32)
                    Yv[np.arange(len(yv)), yv] = 1.0
                    P = self._softmax_prob(Xv)
                    vloss = float(-np.sum(Yv * np.log(P + 1e-12)) / len(yv))
                hist["val_loss"].append(vloss)
        return hist
