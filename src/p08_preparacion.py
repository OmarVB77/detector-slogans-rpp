"""Paso 8: preparación de datos: nulos, valores extremos, normalización, codificación de la clase
y selección de atributos."""
import numpy as np, pandas as pd, joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from config import RES, MOD

def preparar(df, ranking, n_sel=60, z_lim=4.0):
    rep = {"filas_inicio": len(df)}
    X = df.drop(columns=["archivo", "clase"]).replace([np.inf, -np.inf], np.nan)
    # 1) Nulos: se eliminan columnas totalmente nulas y filas con nulos
    X = X.dropna(axis=1, how="all"); ok = X.notna().all(axis=1)
    rep["filas_con_nulos"] = int((~ok).sum())
    df, X = df[ok], X[ok]
    # 2) Valores extremos: recorte (winsorización) por percentiles 0.5-99.5 y eliminación de filas
    #    con más del 10 % de atributos con |z|>z_lim. OTROS se analiza igual que las demás clases.
    z = (X - X.mean()) / X.std(ddof=0)
    extremo = (z.abs() > z_lim).mean(axis=1) > 0.10
    rep["filas_extremas_eliminadas"] = int(extremo.sum())
    df, X = df[~extremo], X[~extremo]
    lo, hi = X.quantile(0.005), X.quantile(0.995)
    X = X.clip(lo, hi, axis=1)
    # 3) Selección de atributos: top-n del ranking combinado (ANOVA, MI, RF)
    sel = [a for a in ranking.atributo if a in X.columns][:n_sel]
    X = X[sel]
    # 4) Normalización z-score
    sc = StandardScaler().fit(X)
    Xn = pd.DataFrame(sc.transform(X), columns=sel, index=X.index)
    # 5) Codificación de la clase (LabelEncoder)
    le = LabelEncoder().fit(df.clase)
    y = le.transform(df.clase)
    joblib.dump({"scaler": sc, "encoder": le, "atributos": sel, "lo": lo[sel], "hi": hi[sel]}, MOD / "preproceso.joblib")
    rep.update({"filas_final": len(Xn), "atributos_final": len(sel),
                "codigos": dict(zip(le.classes_, range(len(le.classes_))))})
    pd.DataFrame({"atributo": sel, "media": sc.mean_, "desv": sc.scale_}).to_csv(
        RES / "prep_normalizacion.csv", index=False, encoding="utf-8-sig")
    return Xn, y, le, df, rep
