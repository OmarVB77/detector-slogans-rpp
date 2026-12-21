"""Paso 6: preparación del dataset. Recorre la carpeta de segmentos etiquetados
(nombre = ETIQUETA__archivo__ms.wav), extrae atributos y genera dataset.csv.
También produce histogramas de las variables más significativas por slogan."""
import time
import numpy as np, pandas as pd, soundfile as sf
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from config import SEG, RES, FIG
import features

def _fila(p):
    y, sr = sf.read(str(p), dtype="float32")
    d = features.extraer(y, sr)
    d["archivo"] = p.name; d["clase"] = p.name.split("__")[0]
    return d

def construir_dataset():
    t0 = time.time()
    archivos = sorted(SEG.glob("*.wav"))
    filas = Parallel(n_jobs=-1, batch_size=16)(delayed(_fila)(p) for p in archivos)
    df = pd.DataFrame(filas)
    df.to_csv(RES / "dataset.csv", index=False, encoding="utf-8-sig")
    print(f"dataset: {df.shape} en {time.time()-t0:.1f}s")
    return df

def histogramas(df, variables, archivo="hist_por_slogan.png"):
    clases = sorted(df.clase.unique())
    fig, ax = plt.subplots(len(clases), len(variables), figsize=(3.2*len(variables), 1.9*len(clases)))
    for i, c in enumerate(clases):
        for j, v in enumerate(variables):
            a = ax[i, j]
            a.hist(df[v], bins=40, color="#cccccc", density=True, label="todas")
            a.hist(df.loc[df.clase == c, v], bins=25, color="C%d" % (i % 10), alpha=.85, density=True, label=c)
            a.tick_params(labelsize=6)
            if i == 0: a.set_title(v, fontsize=8)
            if j == 0: a.set_ylabel(c, fontsize=7)
    fig.tight_layout(); fig.savefig(FIG / archivo, dpi=110); plt.close(fig)

if __name__ == "__main__":
    construir_dataset()
