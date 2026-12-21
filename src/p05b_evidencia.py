"""Paso 5b: evidencia del etiquetado.
(1) Cuadro slogan x 10 muestras: nombre de archivo, espectrograma y texto (figura por slogan).
(2) Página revision_etiquetas.html con un clip de audio por emisión propuesta para que el etiquetador
    escuche y confirme/rechace (la decisión se exporta a etiquetas_slogans.csv)."""
import json, numpy as np, pandas as pd, soundfile as sf, librosa, librosa.display, html
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from config import RAW, RES, FIG, SEG, TRANS, SR, K

def texto_ventana(arch, a, b, cache={}):
    if arch not in cache:
        cache[arch] = [(x, y, w) for s in json.loads((TRANS / (arch + ".json")).read_text(encoding="utf8")) for x, y, w in s["palabras"]]
    return " ".join(w.strip() for x, y, w in cache[arch] if y > a and x < b)

def cuadro_muestras(n=10):
    seg = pd.read_csv(RES / "segmentos.csv")
    filas = []
    for c in sorted(seg.clase.unique()):
        g = seg[seg.clase == c]
        # una muestra por emisión distinta (grupo) para que el cuadro sea representativo
        m = g.groupby("grupo").apply(lambda x: x.iloc[len(x) // 2], include_groups=False).head(n)
        fig, ax = plt.subplots(1, len(m), figsize=(2.1 * len(m), 2.3))
        for j, r in enumerate(m.itertuples()):
            y, _ = sf.read(str(SEG / r.archivo), dtype="float32")
            S = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024, hop_length=256)), ref=np.max)
            librosa.display.specshow(S, sr=SR, hop_length=256, ax=ax[j], cmap="magma", y_axis=None)
            ax[j].set_ylim(0, 8000); ax[j].set_xticks([]); ax[j].set_yticks([])
            txt = texto_ventana(r.origen, r.inicio, r.inicio + K)
            ax[j].set_title(f"M{j+1}: ...{r.archivo[-26:-4]}", fontsize=5.5)
            ax[j].set_xlabel(txt[:38] + ("…" if len(txt) > 38 else ""), fontsize=5.5)
            filas.append({"clase": c, "muestra": j + 1, "archivo": r.archivo, "texto": txt})
        fig.suptitle(c, fontsize=9, x=0.01, ha="left"); fig.tight_layout()
        fig.savefig(FIG / f"muestras_{c}.png", dpi=130); plt.close(fig)
    df = pd.DataFrame(filas); df.to_csv(RES / "cuadro_muestras.csv", index=False, encoding="utf-8-sig")
    return df

def pagina_revision():
    occ = pd.read_csv(RES / "etiquetas_slogans.csv")
    dst = RES / "revision"; (dst / "clips").mkdir(parents=True, exist_ok=True)
    filas = []
    for i, r in occ.iterrows():
        nombre = f"{i:03d}_{r.clase}.wav"
        y, _ = sf.read(str(RAW / (r.archivo + ".wav")), start=int(max(0, r.ini - 1) * SR), frames=int((r.fin - r.ini + 2) * SR), dtype="float32")
        sf.write(str(dst / "clips" / nombre), y, SR, subtype="PCM_16")
        chk = "checked" if r.validado == 1 else ""
        filas.append(f"<tr><td>{i}</td><td>{r.clase}</td><td>{r.archivo}</td><td>{r.ini:.2f}–{r.fin:.2f}</td>"
                     f"<td>{html.escape(str(r.texto))}</td><td>{r.vecinos_dtw}</td>"
                     f"<td><audio controls preload='none' src='clips/{nombre}'></audio></td>"
                     f"<td><input type='checkbox' data-i='{i}' {chk}></td></tr>")
    (dst / "revision_etiquetas.html").write_text(f"""<!DOCTYPE html><html lang=es><meta charset=utf-8>
<title>Revisión manual de etiquetas</title><style>body{{font:13px system-ui;margin:20px}}td,th{{border-bottom:1px solid #ddd;padding:4px}}
table{{border-collapse:collapse}}#reloj{{font-size:18px;font-weight:600}}</style>
<h2>Revisión manual de emisiones de slogans</h2><p>Hora actual: <span id=reloj></span> · Escuche cada clip y
marque si corresponde al slogan. Al terminar presione <button onclick=exportar()>Exportar CSV</button></p>
<table><tr><th>#</th><th>Clase</th><th>Archivo</th><th>Tramo (s)</th><th>Texto Whisper</th><th>Vecinos DTW</th><th>Audio</th><th>Válido</th></tr>
{''.join(filas)}</table>
<script>setInterval(()=>reloj.textContent=new Date().toLocaleString(),500);
function exportar(){{let s='indice,validado\\n';document.querySelectorAll('input[type=checkbox]').forEach(c=>s+=c.dataset.i+','+(c.checked?1:0)+'\\n');
let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([s]));a.download='validacion_manual.csv';a.click();}}</script></html>""", encoding="utf8")
    return dst / "revision_etiquetas.html"

def aplicar_validacion_manual(csv_manual):
    """Aplica el CSV exportado por la página de revisión a etiquetas_slogans.csv."""
    occ = pd.read_csv(RES / "etiquetas_slogans.csv"); v = pd.read_csv(csv_manual)
    occ.loc[v.indice, "validado"] = v.validado.values
    occ.to_csv(RES / "etiquetas_slogans.csv", index=False, encoding="utf-8-sig")
