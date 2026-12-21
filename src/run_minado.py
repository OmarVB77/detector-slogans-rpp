"""Ejecuta el ciclo de re-etiquetado (paso 5c) sobre las horas de entrenamiento."""
import numpy as np, pandas as pd, joblib
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from config import RES, SEED, K
import p05c_minado as m, p11c_eventos as ev
from p10_entrenamiento import crear_mlp

def ciclo(umbral=0.5, horas="entrenamiento"):
    df = pd.read_csv(RES / "dataset.csv").merge(pd.read_csv(RES / "segmentos.csv")[["archivo", "origen"]], on="archivo")
    prep = joblib.load(RES / "modelo/preproceso.joblib"); atr, lo, hi, le = prep["atributos"], prep["lo"], prep["hi"], prep["encoder"]
    tr = df[df.origen < ev.CORTE] if horas == "entrenamiento" else df
    sc = StandardScaler().fit(tr[atr].clip(lo, hi, axis=1)); y = le.transform(tr.clase)
    Xs, ys = SMOTE(k_neighbors=5, random_state=SEED).fit_resample(sc.transform(tr[atr].clip(lo, hi, axis=1)), y)
    mod = crear_mlp(int(__import__("json").load(open(RES / "resumen_modelo.json"))["n_opt"])).fit(Xs, ys)
    occ = pd.read_csv(RES / "etiquetas_slogans.csv")
    refs = joblib.load(RES / "modelo/referencias_mfcc.joblib")
    archivos = sorted(f.stem for f in (RES / "barrido").glob("*.parquet") if (f.stem < ev.CORTE) == (horas == "entrenamiento"))
    filas = []
    for a in archivos:
        E = ev.eventos(ev.predecir_barrido(a, mod, sc, atr, lo, hi, le.classes_, umbral), 1)
        if not len(E): continue
        o = occ[occ.archivo == a]
        libre = [not ((o.ini - 2 < e.fin) & (o.fin + 2 > e.ini)).any() for e in E.itertuples()]
        filas.append(E[libre].assign(archivo=a))
    D = pd.concat(filas, ignore_index=True)
    print(f"{len(D)} detecciones sin etiqueta en horas de {horas}")
    return m.minar(D, occ, refs)

if __name__ == "__main__":
    R = ciclo()
    R.to_csv(RES / "minado_entrenamiento.csv", index=False, encoding="utf-8-sig")
    print(R.groupby(["clase", "tipo"]).size().unstack(fill_value=0))
