"""Re-ejecución de los pasos 5 a 11 tras el re-etiquetado."""
import json, time, pandas as pd, numpy as np
import p05_etiquetado as d5, p05b_evidencia as d5b, p06_dataset as d6, p07_eda as d7, p08_preparacion as d8, \
    p09_pca as d9, p10_entrenamiento as d10, p11_evaluacion as d11
from config import RES
T = {}
t = time.time(); seg = d5.etiquetar(n_otros=1000); T["etiquetado"] = time.time() - t
print(seg.clase.value_counts().to_string(), flush=True)
d5b.cuadro_muestras(); d5b.pagina_revision()
t = time.time(); df = d6.construir_dataset(); T["dataset"] = time.time() - t
t = time.time(); info, rk = d7.eda(df); T["eda"] = time.time() - t; print(info)
d6.histogramas(df, rk.atributo.head(4).tolist())
g = df.merge(seg[["archivo", "grupo"]], on="archivo").grupo
Xn, y, le, dfp, rep = d8.preparar(df, rk); print(rep)
r9, c9, D9 = d9.pca_visual(Xn, y, le); print(r9)
folds = d10.pliegues(Xn, y, g.loc[Xn.index].values)
t = time.time(); tab, n_opt = d10.buscar_neuronas(Xn, y, folds); T["busqueda_neuronas"] = time.time() - t
print("n_opt", n_opt)
r, oof, proba = d10.cv_modelo(Xn, y, folds, n_opt)
res, rep11 = d11.evaluar(y, oof, proba, le); print(res); print(rep11.round(3).to_string())
t = time.time(); m, sm = d10.entrenar_final(Xn, y, n_opt); T["entrenamiento_final"] = time.time() - t
json.dump({"n_opt": n_opt, "cv": r, "eval": res, "smote": sm, "eda": info, "prep": rep, "pca": r9, "tiempos": T},
          open(RES / "resumen_modelo.json", "w"), default=float, indent=1, ensure_ascii=False)
