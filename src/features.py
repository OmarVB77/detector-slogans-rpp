"""Extracción de atributos de un segmento de audio y (k segundos).
A) 20 atributos estadísticos de la señal en el tiempo.
B) 22 atributos del dominio de la frecuencia calculados con FFT (numpy.fft.rfft).
C) Atributos espectrales de LIBROSA (MFCC, contraste, croma) resumidos con media y desviación."""
import numpy as np
import librosa
from scipy import stats

BANDAS = [(0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000), (8000, 11025)]

def _estadisticos(y, sr):
    eps = 1e-12
    a = np.abs(y)
    rms = np.sqrt(np.mean(y**2))
    hist, _ = np.histogram(y, bins=64, density=True); p = hist / (hist.sum() + eps)
    nf = int(min(2048, 2 ** np.floor(np.log2(len(y)))))
    rms_fr = librosa.feature.rms(y=y, frame_length=nf, hop_length=nf // 4)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=nf, hop_length=nf // 4)[0]
    return {
        "t_media": np.mean(y), "t_desv": np.std(y), "t_var": np.var(y),
        "t_asimetria": stats.skew(y), "t_curtosis": stats.kurtosis(y),
        "t_max": np.max(y), "t_min": np.min(y), "t_rango": np.ptp(y),
        "t_rms": rms, "t_energia": np.sum(y**2) / len(y), "t_factor_cresta": np.max(a) / (rms + eps),
        "t_p10": np.percentile(y, 10), "t_p25": np.percentile(y, 25), "t_p75": np.percentile(y, 75),
        "t_p90": np.percentile(y, 90), "t_iqr": np.percentile(y, 75) - np.percentile(y, 25),
        "t_entropia": -np.sum(p * np.log2(p + eps)),
        "t_zcr_media": zcr.mean(), "t_zcr_desv": zcr.std(), "t_rms_desv": rms_fr.std(),
    }

def _fft(y, sr):
    eps = 1e-12
    X = np.abs(np.fft.rfft(y * np.hanning(len(y))))          # |X(f)|
    f = np.fft.rfftfreq(len(y), 1 / sr)
    P = X**2; Pn = P / (P.sum() + eps)
    c = np.sum(f * Pn)                                        # centroide
    sp = np.sqrt(np.sum(((f - c) ** 2) * Pn))                 # dispersión
    cum = np.cumsum(Pn)
    d = {
        "f_centroide": c, "f_dispersion": sp,
        "f_asimetria": np.sum(((f - c) ** 3) * Pn) / (sp**3 + eps),
        "f_curtosis": np.sum(((f - c) ** 4) * Pn) / (sp**4 + eps),
        "f_rolloff85": f[np.searchsorted(cum, 0.85)], "f_rolloff50": f[np.searchsorted(cum, 0.50)],
        "f_planitud": np.exp(np.mean(np.log(P + eps))) / (np.mean(P) + eps),
        "f_entropia": -np.sum(Pn * np.log2(Pn + eps)) / np.log2(len(Pn)),
        "f_dominante": f[np.argmax(X)], "f_mag_media": X.mean(), "f_mag_max": X.max(),
        "f_pendiente": np.polyfit(f, 20 * np.log10(X + eps), 1)[0],
    }
    for lo, hi in BANDAS:
        m = (f >= lo) & (f < hi)
        d[f"f_banda_{lo}_{hi}"] = Pn[m].sum()
    d["f_ratio_grave_agudo"] = Pn[f < 1000].sum() / (Pn[f >= 1000].sum() + eps)
    d["f_ratio_voz"] = Pn[(f >= 300) & (f < 3400)].sum()
    return d

def _librosa(y, sr):
    d = {}
    nf = int(min(2048, 2 ** np.floor(np.log2(len(y)))))          # n_fft adaptado a bloques cortos
    kw = dict(n_fft=nf, hop_length=nf // 4)
    mf = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, **kw)
    for i in range(20):
        d[f"mfcc{i+1:02d}_media"] = mf[i].mean(); d[f"mfcc{i+1:02d}_desv"] = mf[i].std()
    w = min(9, mf.shape[1] - (1 - mf.shape[1] % 2))
    dm = librosa.feature.delta(mf, width=max(3, w)) if mf.shape[1] >= 3 else np.zeros_like(mf)
    for i in range(13):
        d[f"dmfcc{i+1:02d}_desv"] = dm[i].std()
    con = librosa.feature.spectral_contrast(y=y, sr=sr, **kw)
    for i in range(con.shape[0]):
        d[f"contraste{i+1}"] = con[i].mean()
    ch = librosa.feature.chroma_stft(y=y, sr=sr, **kw)
    for i in range(12):
        d[f"croma{i+1:02d}"] = ch[i].mean()
    d["lr_centroide_desv"] = librosa.feature.spectral_centroid(y=y, sr=sr, **kw)[0].std()
    d["lr_onset_media"] = librosa.onset.onset_strength(y=y, sr=sr, **kw).mean()
    return d

def extraer(y, sr=22050):
    y = np.asarray(y, dtype=np.float32)
    d = {}
    d.update(_estadisticos(y, sr)); d.update(_fft(y, sr)); d.update(_librosa(y, sr))
    return {k: float(v) for k, v in d.items()}
