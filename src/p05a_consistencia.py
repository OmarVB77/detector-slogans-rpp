"""Paso 5a: verificación del etiquetado. Para cada emisión propuesta calcula los MFCC del tramo del
slogan y la distancia DTW (librosa.sequence.dtw) a las demás emisiones. Una emisión que es la misma
grabación (spot pregrabado) tiene distancia baja con las de su clase; una mención en vivo o un error
de transcripción queda alejada (se marca para revisión)."""
import numpy as np, pandas as pd, soundfile as sf, librosa
from joblib import Parallel, delayed
from config import RAW, RES, SR

def mfcc_tramo(arch, ini, fin, dur_max=2.5):
    y, _ = sf.read(str(RAW / (arch + ".wav")), start=int(ini * SR), frames=int(min(fin - ini, dur_max) * SR), dtype="float32")
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, hop_length=256)[1:]
    return (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6)

def dtw(a, b):
    D, wp = librosa.sequence.dtw(a, b, subseq=False)
    return D[-1, -1] / len(wp)

def consistencia(occ):
    M = Parallel(n_jobs=-1)(delayed(mfcc_tramo)(r.archivo, r.ini, r.fin) for r in occ.itertuples())
    n = len(M)
    pares = [(i, j) for i in range(n) for j in range(i + 1, n)]
    d = Parallel(n_jobs=-1, batch_size=256)(delayed(dtw)(M[i], M[j]) for i, j in pares)
    Dm = np.zeros((n, n))
    for (i, j), v in zip(pares, d): Dm[i, j] = Dm[j, i] = v
    cl = occ.clase.values
    intra = np.array([np.median(Dm[i, (cl == cl[i]) & (np.arange(n) != i)]) if (cl == cl[i]).sum() > 1 else np.nan for i in range(n)])
    inter = np.array([np.median(Dm[i, cl != cl[i]]) for i in range(n)])
    occ = occ.assign(dtw_intra=intra.round(3), dtw_inter=inter.round(3), ratio=(intra / inter).round(3))
    return occ, Dm

ELEGIDOS = ["INCA_KOLA", "CAJA_ICA", "CARITAS", "ASBANC_1820", "BCP", "SCOTIABANK", "PLUSPETROL",
            "RPP_CONFIANZA", "RPP_897", "RPP_ALERTA"]

def proponer_validacion(occ, Dm, umbral=1.8, min_vecinos=2):
    """Pre-validación: emisión aceptada si al menos `min_vecinos` emisiones de su clase son la misma
    grabación (DTW < umbral). La decisión final la confirma el etiquetador escuchando cada clip."""
    cl = occ.clase.values
    vec = np.array([((Dm[i] < umbral) & (cl == cl[i])).sum() - 1 for i in range(len(occ))])
    occ = occ.assign(vecinos_dtw=vec, validado=((vec >= min_vecinos) & occ.clase.isin(ELEGIDOS)).astype(int))
    occ.loc[~occ.clase.isin(ELEGIDOS), "nota"] = "clase no elegida"
    occ.loc[occ.clase.isin(ELEGIDOS) & (vec < min_vecinos), "nota"] = "no coincide acústicamente (mención en vivo / error)"
    return occ
