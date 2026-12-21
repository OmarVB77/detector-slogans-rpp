"""Paso 1: adquisición del streaming de RPP en bloques horarios WAV (mono, 22 050 Hz, 16 bits).
Registra hora real de inicio de cada archivo (archivos.csv), estado (estado.json) y bitácora (sesion.log).
Uso: python p01_adquisicion.py 16   -> graba 16 horas."""
import sys, csv, json, time, subprocess, datetime as dt
from pathlib import Path
import imageio_ffmpeg
from config import STREAM_URL, SR, BASE

def log(ses, msg):
    linea = f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(linea, flush=True)
    with open(ses / "sesion.log", "a", encoding="utf8") as f:
        f.write(linea + "\n")

def grabar(horas_meta=16, dur_archivo=3600):
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    ses = BASE / "data/raw" / f"sesion_{dt.datetime.now():%Y%m%d_%H%M%S}"
    ses.mkdir(parents=True, exist_ok=True)
    log(ses, f"Inicio en {ses} (meta: {horas_meta} h)")
    total, t_ini = 0.0, time.time()
    with open(ses / "archivos.csv", "w", newline="", encoding="utf-8-sig") as fcsv:
        w = csv.writer(fcsv)
        w.writerow(["archivo", "hora_real_inicio", "inicio_seg", "fin_seg", "duracion_seg", "estado"])
        while total < horas_meta * 3600:
            ahora = dt.datetime.now()
            nombre = f"rpp_{ahora:%Y-%m-%d_%H-%M-%S}.wav"
            restante = min(dur_archivo, horas_meta * 3600 - total)
            cmd = [ff, "-y", "-loglevel", "error", "-reconnect", "1", "-reconnect_streamed", "1",
                   "-reconnect_delay_max", "30", "-i", STREAM_URL, "-t", str(restante),
                   "-ac", "1", "-ar", str(SR), "-sample_fmt", "s16", str(ses / nombre)]
            with open(ses / "ffmpeg.log", "a") as flog:
                rc = subprocess.call(cmd, stderr=flog)
            import soundfile as sf
            dur = sf.info(str(ses / nombre)).duration
            w.writerow([nombre, f"{ahora:%Y-%m-%d %H:%M:%S}", f"{total:.3f}", f"{total+dur:.3f}",
                        f"{dur:.3f}", "OK" if rc == 0 else f"RC{rc}"])
            fcsv.flush()
            total += dur
            (ses / "estado.json").write_text(json.dumps({"estado": "grabando", "actualizado":
                dt.datetime.now().isoformat(timespec="seconds"), "horas_meta": horas_meta,
                "horas_grabadas": round(total / 3600, 4)}, indent=4))
    (ses / "estado.json").write_text(json.dumps({"estado": "completada", "actualizado":
        dt.datetime.now().isoformat(timespec="seconds"), "horas_meta": horas_meta,
        "horas_grabadas": round(total / 3600, 4)}, indent=4))
    log(ses, f"Sesión completada: {total/3600:.2f} h válidas")
    return ses

if __name__ == "__main__":
    grabar(float(sys.argv[1]) if len(sys.argv) > 1 else 16)
