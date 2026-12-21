"""Paso 4: segmentación y elección de k.
(a) Figuras de un slogan cortado con k = 0.1, 0.5, 1, 2, 3, 4, 5 s: señal, espectrograma y texto.
(b) Distribución de la duración de los slogans etiquetados (k debe caber dentro del slogan).
(c) Experimento: exactitud de clasificación (bosque aleatorio, CV agrupada) en función de k."""
import time, numpy as np, pandas as pd, soundfile as sf, librosa, librosa.display
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from config import RAW, FIG, RES, SR, SEED
import features

KS = [0.1, 0.5, 1, 2, 3, 4, 5]

def leer(archivo, ini, dur):
    y, _ = sf.read(str(RAW / (archivo + ".wav")), start=int(max(0, ini) * SR), frames=int(dur * SR), dtype="float32")
    return y

def texto_en(palabras, a, b):
    return " ".join(w for s, e, w in palabras if e > a and s < b).strip()

def figura_ks(occ, palabras, nombre="seg_ejemplo_k.png"):
    """occ: fila de ocurrencias (archivo, ini, fin, clase). Corta desde el inicio del slogan."""
    fig, ax = plt.subplots(len(KS), 2, figsize=(13, 2.1 * len(KS)))
    filas = []
    for i, k in enumerate(KS):
        y = leer(occ.archivo, occ.ini, k)
        t = np.arange(len(y)) / SR
        ax[i, 0].plot(t, y, lw=.5, color="#1f4e79"); ax[i, 0].set_xlim(0, k); ax[i, 0].set_ylim(-1, 1)
        txt = texto_en(palabras, occ.ini, occ.ini + k)
        ax[i, 0].set_title(f"k = {k} s  |  texto: \"{txt}\"", fontsize=8, loc="left")
        n_fft = 512 if k < 0.5 else 2048
        S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=n_fft, hop_length=n_fft // 4)), ref=np.max)
        librosa.display.specshow(S, sr=SR, hop_length=n_fft // 4, x_axis="time", y_axis="hz", ax=ax[i, 1], cmap="magma")
        ax[i, 1].set_ylim(0, 8000); ax[i, 1].set_title(f"Espectrograma k = {k} s", fontsize=8, loc="left")
        for a in ax[i]: a.tick_params(labelsize=6); a.set_xlabel(""); a.set_ylabel("")
        filas.append({"k": k, "muestras": len(y), "texto": txt})
    fig.suptitle(f"Slogan {occ.clase} — {occ.archivo} @ {occ.ini:.2f} s", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG / nombre, dpi=110); plt.close(fig)
    return pd.DataFrame(filas)

def _feat(arch, ini, k):
    return features.extraer(leer(arch, ini, k), SR)

def experimento_k(occ, otros, ks=(0.5, 1, 2, 3, 4)):
    """Para cada k extrae una ventana por ocurrencia (inicio del slogan) + ventanas OTROS y mide la
    exactitud con validación cruzada agrupada. occ/otros: DataFrames con archivo, ini, clase, grupo."""
    res = []
    datos = pd.concat([occ, otros], ignore_index=True)
    for k in ks:
        t0 = time.time()
        F = Parallel(n_jobs=-1, batch_size=8)(delayed(_feat)(r.archivo, r.ini, k) for r in datos.itertuples())
        X = pd.DataFrame(F).fillna(0); y = datos.clase.values; g = datos.grupo.values
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
        acc = cross_val_score(RandomForestClassifier(300, random_state=SEED, n_jobs=-1), X, y, groups=g, cv=cv)
        f1 = cross_val_score(RandomForestClassifier(300, random_state=SEED, n_jobs=-1), X, y, groups=g, cv=cv, scoring="f1_macro")
        res.append({"k": k, "exactitud": acc.mean(), "exactitud_desv": acc.std(), "f1_macro": f1.mean(),
                    "seg_extraccion": time.time() - t0})
        print(f"  k={k}: acc={acc.mean():.3f} f1={f1.mean():.3f}", flush=True)
    df = pd.DataFrame(res); df.to_csv(RES / "seg_experimento_k.csv", index=False, encoding="utf-8-sig")
    plt.figure(figsize=(7, 3.6))
    plt.errorbar(df.k, df.exactitud, df.exactitud_desv, marker="o", capsize=3, label="Exactitud")
    plt.plot(df.k, df.f1_macro, marker="s", label="F1 macro")
    plt.xlabel("k (s)"); plt.ylabel("CV agrupada (5 pliegues)"); plt.grid(alpha=.3); plt.legend()
    plt.title("Desempeño en función de la longitud del bloque k"); plt.tight_layout()
    plt.savefig(FIG / "seg_experimento_k.png", dpi=120); plt.close()
    return df

def duraciones(occ):
    d = occ.fin - occ.ini
    plt.figure(figsize=(8, 3.5))
    occ.assign(dur=d).boxplot(column="dur", by="clase", rot=45, grid=False)
    plt.suptitle(""); plt.title("Duración de cada slogan (s)"); plt.ylabel("s"); plt.tight_layout()
    plt.savefig(FIG / "seg_duracion_slogans.png", dpi=120); plt.close("all")
    return occ.assign(dur=d).groupby("clase").dur.describe()
