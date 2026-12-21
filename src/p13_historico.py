"""Paso 13: aplica el modelo final al barrido de las 13 h grabadas y construye la línea de tiempo
histórica con hora real (para la página de resultados) y las estadísticas por slogan."""
import json, datetime as dt, numpy as np, pandas as pd, joblib
from config import RES, RAW, MOD, K
import p11c_eventos as ev
from p12_tiempo_real import UMBRAL

def historico():
    p = joblib.load(MOD / "preproceso.joblib"); m = joblib.load(MOD / "mlp.joblib")
    ini = pd.read_csv(RAW / "archivos.csv", encoding="utf-8-sig").set_index("archivo").hora_real_inicio
    E = []
    for f in sorted((RES / "barrido").glob("*.parquet")):
        pred = ev.predecir_barrido(f.stem, m, p["scaler"], p["atributos"], p["lo"], p["hi"], p["encoder"].classes_, UMBRAL)
        e = ev.eventos(pred, 1)
        if not len(e): continue
        t0 = dt.datetime.fromisoformat(ini[f.stem + ".wav"])
        e["archivo"] = f.stem; e["hora_ini"] = [(t0 + dt.timedelta(seconds=x)).isoformat(timespec="seconds") for x in e.ini]
        e["prueba"] = f.stem >= ev.CORTE
        E.append(e.drop(columns=["t_ult"]))
    E = pd.concat(E, ignore_index=True); E["dur"] = E.fin - E.ini
    E.to_csv(RES / "historico_detecciones.csv", index=False, encoding="utf-8-sig")
    st = E.groupby("clase").agg(veces=("ini", "size"), segundos=("dur", "sum")).reset_index()
    st.to_csv(RES / "historico_estadisticas.csv", index=False, encoding="utf-8-sig")
    return E, st

if __name__ == "__main__":
    E, st = historico(); print(st.to_string()); print(len(E))
