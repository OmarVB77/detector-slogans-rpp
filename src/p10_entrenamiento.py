"""Paso 10 (fuera de línea): entrenamiento de la red neuronal (MLP: entrada - oculta - salida).
- Partición con StratifiedGroupKFold (k=5): estratificado por clase y agrupado por emisión,
  para que ventanas de una misma emisión no estén en entrenamiento y prueba a la vez (evita fuga).
- Sobremuestreo SMOTE solo dentro del pliegue de entrenamiento.
- Búsqueda experimental del número de neuronas de la capa oculta."""
import time, warnings, numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score
from imblearn.over_sampling import SMOTE
from config import RES, FIG, MOD, SEED
warnings.filterwarnings("ignore")

def crear_mlp(n, capas=1):
    return MLPClassifier(hidden_layer_sizes=(n,) * capas, activation="relu", solver="adam", alpha=1e-3,
                         learning_rate_init=1e-3, max_iter=400, early_stopping=True,
                         validation_fraction=0.1, n_iter_no_change=20, random_state=SEED)

def pliegues(X, y, g, k=5):
    return list(StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED).split(X, y, g))

def cv_modelo(X, y, folds, n, capas=1, smote=True):
    X = np.asarray(X); oof = np.zeros(len(y), int); proba = np.zeros((len(y), len(np.unique(y))))
    acc, f1, ep = [], [], []
    for tr, te in folds:
        Xtr, ytr = X[tr], y[tr]
        if smote:
            kmin = max(1, min(5, np.bincount(ytr).min() - 1))
            Xtr, ytr = SMOTE(k_neighbors=kmin, random_state=SEED).fit_resample(Xtr, ytr)
        m = crear_mlp(n, capas).fit(Xtr, ytr)
        p = m.predict(X[te]); oof[te] = p; proba[te] = m.predict_proba(X[te]); ep.append(m.n_iter_)
        acc.append(accuracy_score(y[te], p)); f1.append(f1_score(y[te], p, average="macro"))
    return {"n": n, "capas": capas, "acc_media": np.mean(acc), "acc_desv": np.std(acc),
            "f1_media": np.mean(f1), "f1_desv": np.std(f1), "epocas": np.mean(ep)}, oof, proba

def buscar_neuronas(X, y, folds, grilla=(2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)):
    filas = []
    for n in grilla:
        t0 = time.time(); r, _, _ = cv_modelo(X, y, folds, n); r["seg"] = time.time() - t0
        filas.append(r); print(f"  n={n:4d} acc={r['acc_media']:.4f} f1={r['f1_media']:.4f}", flush=True)
    for n in (32, 64, 128):                      # comparación con 2 capas ocultas
        r, _, _ = cv_modelo(X, y, folds, n, capas=2); filas.append(r)
    df = pd.DataFrame(filas); df.to_csv(RES / "entrenamiento_neuronas.csv", index=False, encoding="utf-8-sig")
    d1 = df[df.capas == 1]
    best = d1.loc[d1.f1_media.idxmax()]
    # criterio de parsimonia: la menor n cuyo F1 está a menos de 1 desviación del mejor
    n_opt = int(d1[d1.f1_media >= best.f1_media - best.f1_desv].n.min())
    plt.figure(figsize=(8, 4))
    plt.errorbar(d1.n, d1.acc_media, d1.acc_desv, marker="o", capsize=3, label="Exactitud")
    plt.errorbar(d1.n, d1.f1_media, d1.f1_desv, marker="s", capsize=3, label="F1 macro")
    plt.axvline(n_opt, color="red", ls="--", label=f"n óptimo = {n_opt}")
    plt.xscale("log", base=2); plt.xlabel("Neuronas en la capa oculta"); plt.ylabel("Métrica (CV 5 pliegues)")
    plt.title("Determinación experimental de la capa oculta"); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(FIG / "entrenamiento_neuronas.png", dpi=120); plt.close()
    return df, n_opt

def entrenar_final(X, y, n_opt):
    kmin = max(1, min(5, np.bincount(y).min() - 1))
    Xs, ys = SMOTE(k_neighbors=kmin, random_state=SEED).fit_resample(np.asarray(X), y)
    m = crear_mlp(n_opt).fit(Xs, ys)
    joblib.dump(m, MOD / "mlp.joblib")
    plt.figure(figsize=(7, 3.5)); plt.plot(m.loss_curve_, label="pérdida entrenamiento")
    plt.plot(1 - np.array(m.validation_scores_), label="1 - exactitud validación")
    plt.xlabel("Época"); plt.legend(); plt.grid(alpha=.3); plt.title(f"Curva de aprendizaje MLP ({n_opt} neuronas)")
    plt.tight_layout(); plt.savefig(FIG / "entrenamiento_curva_perdida.png", dpi=120); plt.close()
    return m, {"antes_smote": np.bincount(y).tolist(), "despues_smote": np.bincount(ys).tolist()}
