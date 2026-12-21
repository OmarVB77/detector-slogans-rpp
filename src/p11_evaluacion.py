"""Paso 11: verificación de resultados con varias técnicas:
(1) matriz de confusión fuera de pliegue, (2) precisión/recall/F1 por clase, (3) curvas ROC y AUC
uno-contra-todos, (4) kappa de Cohen y MCC, (5) prueba sobre horas no vistas (partición temporal)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import (confusion_matrix, classification_report, roc_curve, auc, roc_auc_score,
                             cohen_kappa_score, matthews_corrcoef, accuracy_score, f1_score)
from sklearn.preprocessing import label_binarize
from config import RES, FIG

def evaluar(y, oof, proba, le, prefijo="eval"):
    cl = le.classes_
    cm = confusion_matrix(y, oof)
    plt.figure(figsize=(9, 7.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=cl, yticklabels=cl, cbar=False)
    plt.xlabel("Predicho"); plt.ylabel("Real"); plt.title("Matriz de confusión (validación cruzada)")
    plt.tight_layout(); plt.savefig(FIG / f"{prefijo}_confusion.png", dpi=120); plt.close()
    rep = pd.DataFrame(classification_report(y, oof, target_names=cl, output_dict=True, zero_division=0)).T
    rep.to_csv(RES / f"{prefijo}_reporte.csv", encoding="utf-8-sig")
    Y = label_binarize(y, classes=range(len(cl)))
    plt.figure(figsize=(7, 6)); aucs = {}
    for i, c in enumerate(cl):
        fpr, tpr, _ = roc_curve(Y[:, i], proba[:, i]); aucs[c] = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=1.2, label=f"{c} (AUC={aucs[c]:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=.8); plt.xlabel("Tasa falsos positivos"); plt.ylabel("Tasa verdaderos positivos")
    plt.title("Curvas ROC uno-contra-todos"); plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig(FIG / f"{prefijo}_roc.png", dpi=120); plt.close()
    res = {"exactitud": accuracy_score(y, oof), "f1_macro": f1_score(y, oof, average="macro"),
           "kappa": cohen_kappa_score(y, oof), "mcc": matthews_corrcoef(y, oof),
           "auc_macro": roc_auc_score(Y, proba, average="macro"), "auc_por_clase": aucs}
    pd.DataFrame(cm, index=cl, columns=cl).to_csv(RES / f"{prefijo}_confusion.csv", encoding="utf-8-sig")
    return res, rep
