"""Paso 5: etiquetado de señales.
Entrada: resultados/etiquetas_slogans.csv  (una fila por emisión validada manualmente:
         clase, archivo, ini, fin, texto, validado).
Salida:  carpeta segmentos_etiquetados/ con archivos  CLASE__archivoOrigen__ms.wav  (k s cada uno)
         y resultados/segmentos.csv (archivo, clase, grupo, origen, inicio)."""
import numpy as np, pandas as pd, soundfile as sf
from config import RAW, SEG, RES, SR, K, HOP, SEED

def ventanas_slogan(ini, fin, k=K, hop=HOP):
    """Ventanas de k s que cubren la emisión; si el slogan dura menos que k se centra y se desplaza
    ±0.5 s en pasos de hop (simula el desalineamiento de las ventanas en tiempo real)."""
    if fin - ini <= k:
        c = (ini + fin) / 2 - k / 2
        return [c + d for d in np.arange(-0.5, 0.5 + 1e-9, hop)]
    return list(np.arange(ini - .25, fin - k + .25 + 1e-9, hop))

def ventanas_otros(occ, n, k=K, margen=3.0, rng=None):
    rng = rng or np.random.default_rng(SEED)
    durs = {f.stem: sf.info(str(f)).duration for f in RAW.glob("rpp_*.wav")}
    prohibido = {a: g[["ini", "fin"]].values for a, g in occ.groupby("archivo")}
    out, intentos = [], 0
    archivos = [a for a, d in durs.items() if d > 60]
    while len(out) < n and intentos < n * 50:
        intentos += 1
        a = rng.choice(archivos); t = rng.uniform(0, durs[a] - k)
        iv = prohibido.get(a, np.zeros((0, 2)))
        if np.any((t < iv[:, 1] + margen) & (t + k > iv[:, 0] - margen)): continue
        out.append((a, round(t, 3)))
    return out

def etiquetar(n_otros=None, limpiar=True):
    todas = pd.read_csv(RES / "etiquetas_slogans.csv")
    occ = todas[todas.validado == 1].reset_index(drop=True)
    if limpiar:
        for f in SEG.glob("*.wav"): f.unlink()
    filas = []
    def guardar(clase, arch, t, grupo):
        y, _ = sf.read(str(RAW / (arch + ".wav")), start=int(max(0, t) * SR), frames=int(K * SR), dtype="float32")
        if len(y) < int(K * SR): return
        nombre = f"{clase}__{arch}__{int(round(t*1000)):08d}.wav"
        sf.write(str(SEG / nombre), y, SR, subtype="PCM_16")
        filas.append({"archivo": nombre, "clase": clase, "grupo": grupo, "origen": arch, "inicio": round(t, 3)})
    for i, r in occ.iterrows():
        for t in ventanas_slogan(r.ini, r.fin):
            guardar(r.clase, r.archivo, t, f"E{i:04d}")
    n_slog = len(filas)
    n_otros = n_otros or int(np.median(pd.DataFrame(filas).clase.value_counts()) * 3)
    for j, (a, t) in enumerate(ventanas_otros(todas, n_otros)):  # OTROS evita toda emisión propuesta
        guardar("OTROS", a, t, f"O{j:04d}")
    # Negativos difíciles del re-etiquetado (paso 5c): falsas alarmas verificadas por DTW
    neg = RES / "negativos_dificiles.csv"
    if neg.exists():
        for j, r in pd.read_csv(neg).iterrows():
            for t in np.arange(r.ini, max(r.ini, r.fin - K) + 1e-9, 1.0)[:3]:
                guardar("OTROS", r.archivo, round(t, 3), f"N{j:04d}")
    seg = pd.DataFrame(filas); seg.to_csv(RES / "segmentos.csv", index=False, encoding="utf-8-sig")
    print(f"{len(occ)} emisiones -> {n_slog} segmentos de slogans + {len(seg)-n_slog} OTROS")
    return seg
