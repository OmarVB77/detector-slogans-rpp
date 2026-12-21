"""Paso 2: transcripción automática (apoyo al etiquetado manual) con faster-whisper."""
import sys, json, time
from pathlib import Path
from faster_whisper import WhisperModel

from config import RAW, TRANS as OUT

def transcribir(model_size="small", limite_seg=None, archivos=None):
    model = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=int(__import__("os").environ.get("WT","5")))
    wavs = archivos or sorted(RAW.glob("rpp_*.wav"))
    for wav in wavs:
        dst = OUT / (Path(wav).stem + ".json")
        if dst.exists() and limite_seg is None:
            continue
        t0 = time.time()
        clip = None if limite_seg is None else [0, limite_seg]
        segs, info = model.transcribe(str(wav), language="es", beam_size=1,
                                      word_timestamps=True, vad_filter=False,
                                      clip_timestamps=clip or "0")
        data = []
        for s in segs:
            data.append({"ini": round(s.start, 3), "fin": round(s.end, 3), "texto": s.text.strip(),
                         "palabras": [[round(w.start, 3), round(w.end, 3), w.word] for w in (s.words or [])]})
        dst.write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf8")
        print(f"{Path(wav).name}: {len(data)} segmentos en {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    lim = float(sys.argv[2]) if len(sys.argv) > 2 else None
    transcribir(sys.argv[1] if len(sys.argv) > 1 else "small", lim)
