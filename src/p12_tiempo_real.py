"""Paso 12: operación en tiempo real + página web.
Un hilo lee el streaming de RPP con FFmpeg (PCM mono 22 050 Hz), corta bloques de K s con salto de 1 s,
extrae atributos (features.extraer), aplica el preproceso y la MLP entrenada y guarda la línea de tiempo.
La página web (web/index.html) reproduce la radio, dibuja la línea de tiempo y muestra estadísticas.
Uso:  python p12_tiempo_real.py            -> streaming en vivo
      python p12_tiempo_real.py --replay X.wav  -> reproduce un archivo grabado (demostración)"""
import sys, time, threading, subprocess, collections, datetime as dt, csv
import numpy as np, joblib, pandas as pd, imageio_ffmpeg, uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from config import STREAM_URL, SR, K, MOD, RES, BASE
import features

UMBRAL = 0.95          # probabilidad mínima para asignar un slogan (elegido en p11c, ver eventos_umbral.csv)
SALTO = 1.0            # s entre clasificaciones consecutivas
app = FastAPI(title="Detector de slogans RPP")
ESTADO = {"clases": [], "inicio": None, "segmentos": collections.deque(maxlen=20000), "fuente": STREAM_URL}
LOCK = threading.Lock()

class Clasificador:
    def __init__(self):
        p = joblib.load(MOD / "preproceso.joblib")
        self.sc, self.le, self.atr, self.lo, self.hi = p["scaler"], p["encoder"], p["atributos"], p["lo"], p["hi"]
        self.mlp = joblib.load(MOD / "mlp.joblib")
        self.i_otros = list(self.le.classes_).index("OTROS")

    def predecir(self, y):
        d = features.extraer(y, SR)
        x = pd.DataFrame([d])[self.atr].clip(self.lo, self.hi, axis=1)
        pr = self.mlp.predict_proba(self.sc.transform(x))[0]
        i = int(pr.argmax())
        if pr[i] < UMBRAL: i = self.i_otros
        return self.le.classes_[i], float(pr.max())

def lector(fuente, replay):
    clf = Clasificador(); ESTADO["clases"] = list(clf.le.classes_)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, "-loglevel", "error"] + (["-re"] if replay else ["-reconnect", "1", "-reconnect_streamed", "1"]) + \
          ["-i", fuente, "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    nK, nS = int(K * SR), int(SALTO * SR)
    buf = np.zeros(0, np.float32); t = 0.0
    ESTADO["inicio"] = dt.datetime.now()
    log = open(RES / f"tiempo_real_{dt.datetime.now():%Y%m%d_%H%M%S}.csv", "w", newline="", encoding="utf8")
    w = csv.writer(log); w.writerow(["hora", "t_ini", "t_fin", "clase", "prob", "ms_calculo"])
    while True:
        raw = proc.stdout.read(nS * 2)
        if not raw: break
        buf = np.concatenate([buf, np.frombuffer(raw, np.int16).astype(np.float32) / 32768])
        while len(buf) >= nK:
            t0 = time.perf_counter(); c, p = clf.predecir(buf[:nK]); ms = 1000 * (time.perf_counter() - t0)
            seg = {"hora": dt.datetime.now().strftime("%H:%M:%S"), "t_ini": round(t, 2), "t_fin": round(t + K, 2),
                   "clase": c, "prob": round(p, 3), "ms": round(ms, 1)}
            with LOCK: ESTADO["segmentos"].append(seg)
            w.writerow(seg.values()); log.flush()
            buf = buf[nS:]; t += SALTO

def estadisticas(segs):
    """Une ventanas consecutivas de la misma clase en 'emisiones' y cuenta veces y tiempo."""
    st = collections.defaultdict(lambda: {"veces": 0, "segundos": 0.0, "ultima": ""})
    prev, fin_prev = None, -1
    for s in segs:
        c = s["clase"]
        if c == "OTROS": prev = None; continue
        if c != prev or s["t_ini"] > fin_prev:
            st[c]["veces"] += 1; st[c]["segundos"] += K; st[c]["ultima"] = s["hora"]
        else:
            st[c]["segundos"] += s["t_fin"] - fin_prev
        prev, fin_prev = c, s["t_fin"]
    return st

@app.get("/")
def index(): return FileResponse(BASE / "src/web/index.html")

@app.get("/api/estado")
def api_estado(desde: float = -1):
    with LOCK: segs = list(ESTADO["segmentos"])
    return JSONResponse({"inicio": ESTADO["inicio"].isoformat() if ESTADO["inicio"] else None,
                         "stream": STREAM_URL, "k": K, "umbral": UMBRAL,
                         "clases": ESTADO["clases"],
                         "segmentos": [s for s in segs if s["t_ini"] > desde][-600:],
                         "estadisticas": estadisticas(segs), "n_segmentos": len(segs)})

def iniciar(replay=None, puerto=8000):
    threading.Thread(target=lector, args=(replay or STREAM_URL, bool(replay)), daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=puerto, log_level="warning")

if __name__ == "__main__":
    rp = sys.argv[sys.argv.index("--replay") + 1] if "--replay" in sys.argv else None
    iniciar(rp)
