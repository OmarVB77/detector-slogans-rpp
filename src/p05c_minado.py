"""Paso 5c: re-etiquetado asistido (minado de negativos difíciles y emisiones omitidas).
1) Se aplica el modelo al barrido continuo de las horas de ENTRENAMIENTO.
2) Cada detección que no coincide con una emisión etiquetada se compara (DTW de subsecuencia sobre
   MFCC, distancia coseno) con todas las emisiones validadas de su clase (plantillas):
     costo < umbral  -> es una emisión real que Whisper no transcribió: se agrega como positivo.
     costo >= umbral -> falsa alarma: se agrega como OTROS (negativo difícil).
3) Se guardan los nuevos segmentos con el mismo formato de nombre en la carpeta de etiquetados."""
import numpy as np, pandas as pd
import soundfile as sf, librosa, joblib
from scipy.spatial.distance import cdist
from joblib import Parallel, delayed
from config import RAW, RES, SEG, SR, K, SEED

def mfcc(y):
    return librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, hop_length=256)[1:]

def leer(arch, ini, dur):
    y, _ = sf.read(str(RAW / (arch + ".wav")), start=int(max(0, ini) * SR), frames=int(dur * SR), dtype="float32")
    return y

def referencias(occ):
    """Plantillas MFCC de todas las emisiones validadas de cada clase (cubre las distintas versiones
    grabadas de un mismo slogan). Devuelve {clase: [(id_emision, mfcc), ...]}."""
    ref = {}
    for c, g in occ.groupby("clase"):
        ref[c] = [(i, mfcc(leer(r.archivo, r.ini, r.fin - r.ini))) for i, r in zip(g.index, g.itertuples())]
    return ref

def costo_clase(refs, arch, ini, fin, excluir=None):
    return min(costo_subsecuencia(m, arch, ini, fin) for i, m in refs if i != excluir)

def costo_subsecuencia(ref, arch, ini, fin, margen=1.5):
    y = leer(arch, ini - margen, fin - ini + 2 * margen)
    R = mfcc(y)
    if R.shape[1] < ref.shape[1]: return np.inf
    C = np.nan_to_num(cdist(ref.T, R.T, metric="cosine"), nan=1.0)
    D, wp = librosa.sequence.dtw(C=C, subseq=True)
    return float(D[-1, :].min() / ref.shape[1])

UMBRAL_DTW = 0.035      # calibrado: emisiones reales <= 0.013 ; audio ajeno >= 0.063

def localizar(refs, arch, ini, fin, margen=1.5):
    """Devuelve (costo, ini_real, fin_real) de la mejor plantilla dentro de [ini-margen, fin+margen]."""
    y = leer(arch, ini - margen, fin - ini + 2 * margen); R = mfcc(y); best = (np.inf, None, None)
    for _, ref in refs:
        if R.shape[1] < ref.shape[1]: continue
        C = np.nan_to_num(cdist(ref.T, R.T, metric="cosine"), nan=1.0)
        D, wp = librosa.sequence.dtw(C=C, subseq=True)
        j = int(D[-1, :].argmin()); c = D[-1, j] / ref.shape[1]
        if c < best[0]:
            dur = ref.shape[1] * 256 / SR
            fin_r = max(0, ini - margen) + (j + 1) * 256 / SR
            best = (float(c), round(fin_r - dur, 3), round(fin_r, 3))
    return best

def minar(detecciones, occ_todas, refs):
    """detecciones: DataFrame (archivo, clase, ini, fin) de eventos que NO coinciden con etiquetas.
    Clasifica cada una en emisión omitida (positivo) o negativo difícil."""
    def uno(r):
        c, a, b = localizar(refs[r.clase], r.archivo, r.ini, r.fin)
        return c, a, b
    out = Parallel(n_jobs=-1)(delayed(uno)(r) for r in detecciones.itertuples())
    det = detecciones.assign(costo_dtw=[o[0] for o in out], ini_real=[o[1] for o in out], fin_real=[o[2] for o in out])
    det["tipo"] = np.where(det.costo_dtw < UMBRAL_DTW, "emision_omitida", "negativo_dificil")
    return det
