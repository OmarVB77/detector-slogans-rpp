"""Paso 11c: evaluación a nivel de emisión (como opera en tiempo real).
Partición temporal: entrenamiento con segmentos de las horas 02:35-13:34 y prueba con el barrido
continuo (salto 1 s) de las horas 13:34-18:34, que el modelo nunca vio.
Una detección = racha de ventanas consecutivas de la misma clase con p >= umbral.
Acierto = detección que se solapa (±1 s) con una emisión etiquetada de la misma clase."""
import numpy as np, pandas as pd, joblib
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from config import RES, SEED, K
from p10_entrenamiento import crear_mlp

CORTE = "rpp_2026-12-16_13-34-50"

def predecir_barrido(arch, modelo, sc, atr, lo, hi, clases, umbral):
    B = pd.read_parquet(RES / "barrido" / f"{arch}.parquet")
    X = sc.transform(B[atr].clip(lo, hi, axis=1))
    P = modelo.predict_proba(X)
    i = P.argmax(1); p = P.max(1)
    c = np.where(p >= umbral, np.array(clases)[i], "OTROS")
    return pd.DataFrame({"t": B.t.values, "clase": c, "prob": p.round(3)})

def eventos(pred, min_ventanas=1):
    ev, cur = [], None
    for r in pred.itertuples():
        if r.clase == "OTROS":
            cur = None; continue
        if cur and cur["clase"] == r.clase and r.t - cur["t_ult"] <= 1.01:
            cur["fin"] = r.t + K; cur["t_ult"] = r.t; cur["n"] += 1; cur["pmax"] = max(cur["pmax"], r.prob)
        else:
            cur = {"clase": r.clase, "ini": r.t, "fin": r.t + K, "t_ult": r.t, "n": 1, "pmax": r.prob}; ev.append(cur)
    return pd.DataFrame([e for e in ev if e["n"] >= min_ventanas])

def comparar(ev, gt, tol=1.0):
    gt = gt.copy(); gt["detectado"] = False; ev = ev.copy(); ev["acierto"] = False
    for i, e in ev.iterrows():
        m = (gt.clase == e.clase) & (gt.ini - tol < e.fin) & (gt.fin + tol > e.ini)
        if m.any(): ev.at[i, "acierto"] = True; gt.loc[m, "detectado"] = True
    return ev, gt

def evaluar_eventos(umbral=0.8, min_ventanas=2):
    df = pd.read_csv(RES / "dataset.csv"); seg = pd.read_csv(RES / "segmentos.csv")
    df = df.merge(seg[["archivo", "origen"]], on="archivo")
    prep = joblib.load(RES / "modelo/preproceso.joblib"); atr, lo, hi, le = prep["atributos"], prep["lo"], prep["hi"], prep["encoder"]
    tr = df[df.origen < CORTE]
    Xtr = tr[atr].clip(lo, hi, axis=1); sc = StandardScaler().fit(Xtr)
    ytr = le.transform(tr.clase)
    Xs, ys = SMOTE(k_neighbors=min(5, np.bincount(ytr).min() - 1), random_state=SEED).fit_resample(sc.transform(Xtr), ytr)
    n_opt = int(__import__("json").load(open(RES / "resumen_modelo.json"))["n_opt"])
    m = crear_mlp(n_opt).fit(Xs, ys)
    occ = pd.read_csv(RES / "etiquetas_slogans.csv")
    gt_all = occ[(occ.archivo >= CORTE) & (occ.validado == 1)]
    filas_ev, filas_gt, horas = [], [], 0
    for arch in sorted({f.stem for f in (RES / "barrido").glob("*.parquet") if f.stem >= CORTE}):
        pred = predecir_barrido(arch, m, sc, atr, lo, hi, le.classes_, umbral)
        horas += len(pred) / 3600
        ev = eventos(pred, min_ventanas); ev["archivo"] = arch
        if len(ev) == 0: ev = pd.DataFrame(columns=["clase", "ini", "fin", "n", "pmax", "archivo"])
        e2, g2 = comparar(ev, gt_all[gt_all.archivo == arch])
        # detecciones que caen sobre una emisión propuesta pero no validada (mención en vivo) se reportan aparte
        prop = occ[(occ.archivo == arch) & (occ.validado == 0)]
        e2["sobre_no_validada"] = [((prop.clase == e.clase) & (prop.ini - 1 < e.fin) & (prop.fin + 1 > e.ini)).any() for e in e2.itertuples()]
        filas_ev.append(e2); filas_gt.append(g2)
    E = pd.concat(filas_ev, ignore_index=True); G = pd.concat(filas_gt, ignore_index=True)
    E.to_csv(RES / "eventos_prueba_detecciones.csv", index=False, encoding="utf-8-sig")
    G.to_csv(RES / "eventos_prueba_verdad.csv", index=False, encoding="utf-8-sig")
    tab = []
    for c in sorted(set(G.clase) | set(E.clase)):
        tp = int(E[(E.clase == c)].acierto.sum()); fp = int(((E.clase == c) & ~E.acierto).sum())
        n_gt = int((G.clase == c).sum()); det = int(G[(G.clase == c)].detectado.sum())
        tab.append({"clase": c, "emisiones_reales": n_gt, "detectadas": det, "recall": det / n_gt if n_gt else np.nan,
                    "detecciones": tp + fp, "falsas": fp, "precision": tp / (tp + fp) if tp + fp else np.nan})
    T = pd.DataFrame(tab); T.to_csv(RES / "eventos_prueba_resumen.csv", index=False, encoding="utf-8-sig")
    glob = {"horas_prueba": horas, "emisiones": len(G), "detectadas": int(G.detectado.sum()),
            "recall": G.detectado.mean(), "detecciones": len(E), "aciertos": int(E.acierto.sum()),
            "precision": E.acierto.mean() if len(E) else np.nan, "falsas_por_hora": (~E.acierto).sum() / horas,
            "falsas_sobre_menciones_no_validadas": int((~E.acierto & E.sobre_no_validada).sum())}
    return T, glob
