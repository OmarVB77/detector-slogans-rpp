"""Paso 11b: barrido continuo de cada hora grabada con ventanas de K s y salto de 1 s (igual que en
tiempo real). Guarda los atributos por ventana (resultados/barrido/<archivo>.parquet) para evaluar a
nivel de emisión y alimentar la visualización histórica."""
import sys, time, numpy as np, pandas as pd, soundfile as sf
from joblib import Parallel, delayed
from config import RAW, RES, SR, K
import features

OUT = RES / "barrido"; OUT.mkdir(exist_ok=True)

def _bloque(y, t0, ts):
    return [dict(t=t, **features.extraer(y[int((t - t0) * SR): int((t - t0 + K) * SR)], SR)) for t in ts]

def barrer(wav, salto=1.0):
    dst = OUT / (wav.stem + ".parquet")
    if dst.exists(): return
    t0 = time.time()
    y, _ = sf.read(str(wav), dtype="float32")
    ts = np.arange(0, len(y) / SR - K, salto)
    lotes = np.array_split(ts, max(1, len(ts) // 60))
    filas = Parallel(n_jobs=-1)(delayed(_bloque)(y[int(l[0]*SR): int((l[-1]+K)*SR)+1], l[0], l) for l in lotes)
    df = pd.DataFrame([f for b in filas for f in b]); df.to_parquet(dst)
    print(f"{wav.name}: {len(df)} ventanas en {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    for w in sorted(RAW.glob("rpp_*.wav")):
        if w.stat().st_size > 1e6: barrer(w)
