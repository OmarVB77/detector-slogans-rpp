"""Paso 1: graba el streaming de RPP en archivos WAV, una carpeta por sesión."""
import csv
import ctypes
import json
import logging
import shutil
import subprocess
import sys
import time
import wave
from datetime import datetime

import config

log = logging.getLogger("adquisicion")


def preparar_log(carpeta):
    """Muestra los mensajes en pantalla y los guarda en sesion.log."""
    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(carpeta / "sesion.log",
                                      encoding="utf-8")])


def evitar_suspension(activar):
    """Impide que Windows se suspenda solo mientras se graba."""
    if sys.platform == "win32":
        estado = 0x80000000 | (0x1 if activar else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(estado))


def horas_estimadas(carpeta):
    """Estima las horas por el peso. Solo sirve para ver el avance."""
    total = sum(a.stat().st_size for a in carpeta.glob("*.wav"))
    return total / config.BYTES_POR_SEGUNDO / 3600


def gb_libres(carpeta):
    return shutil.disk_usage(carpeta).free / 1e9


def guardar_estado(carpeta, estado, horas_meta, horas):
    """Escribe estado.json para que otros programas sepan cómo va."""
    datos = {
        "estado": estado,
        "actualizado": datetime.now().isoformat(timespec="seconds"),
        "horas_meta": horas_meta,
        "horas_grabadas": round(horas, 4),
    }
    temporal = carpeta / "estado.tmp"
    for _ in range(5):
        try:
            temporal.write_text(json.dumps(datos, indent=4), encoding="utf-8")
            temporal.replace(carpeta / "estado.json")
            return
        except OSError:        # otro programa lo está leyendo
            time.sleep(0.2)


def revisar_wav(ruta):
    """Abre el WAV y devuelve (segundos de audio reales, estado)."""
    try:
        with wave.open(str(ruta), "rb") as w:
            formato = (w.getnchannels(), w.getsampwidth(), w.getframerate())
            declarados = w.getnframes() / config.FRECUENCIA
    except (wave.Error, EOFError):
        return 0.0, "INVALIDO"
    if formato != (1, 2, config.FRECUENCIA):
        return 0.0, "INVALIDO"
    en_disco = ruta.stat().st_size / config.BYTES_POR_SEGUNDO
    if declarados > en_disco:
        return en_disco, "SIN CERRAR"
    return declarados, "OK"


def verificar_sesion(carpeta):
    """Revisa cada WAV y crea archivos.csv. Devuelve las horas válidas."""
    posicion = 0.0
    with open(carpeta / "archivos.csv", "w", newline="",
              encoding="utf-8-sig") as f:
        escritor = csv.writer(f)
        escritor.writerow(["archivo", "hora_real_inicio", "inicio_seg",
                           "fin_seg", "duracion_seg", "estado"])
        for ruta in sorted(carpeta.glob("*.wav")):
            duracion, estado = revisar_wav(ruta)
            inicio = datetime.strptime(ruta.stem, "rpp_%Y-%m-%d_%H-%M-%S")
            escritor.writerow([ruta.name, inicio, f"{posicion:.3f}",
                               f"{posicion + duracion:.3f}",
                               f"{duracion:.3f}", estado])
            posicion += duracion
    return posicion / 3600


def verificar_todo(carpeta_base):
    """Suma las horas válidas de todas las sesiones."""
    total = 0.0
    for carpeta in sorted(carpeta_base.glob("sesion_*")):
        horas = verificar_sesion(carpeta)
        total += horas
        print(f"{carpeta.name}: {horas:.2f} h válidas")
    print(f"TOTAL: {total:.2f} h válidas")


def buscar_ffmpeg():
    """Devuelve la ruta del FFmpeg portable. No usa nada instalado."""
    if config.FFMPEG_PORTABLE.exists():
        return str(config.FFMPEG_PORTABLE)
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        raise SystemExit("Falta FFmpeg. Instala requirements.txt en .venv "
                         "y ejecuta con .venv\\Scripts\\python")


def iniciar_ffmpeg(carpeta, minutos_por_archivo):
    """Abre FFmpeg, que descarga el audio y lo divide en archivos."""
    comando = [
        buscar_ffmpeg(), "-hide_banner", "-loglevel", "error",
        "-rw_timeout", "20000000", "-i", config.URL_STREAM,
        "-vn", "-ac", "1", "-ar", str(config.FRECUENCIA),
        "-c:a", "pcm_s16le",
        "-f", "segment", "-segment_time", str(minutos_por_archivo * 60),
        "-reset_timestamps", "1", "-strftime", "1",
        str(carpeta / "rpp_%Y-%m-%d_%H-%M-%S.wav"),
    ]
    with open(carpeta / "ffmpeg.log", "a", encoding="utf-8") as errores:
        return subprocess.Popen(
            comando, stdin=subprocess.PIPE, stderr=errores,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))


def detener_ffmpeg(proceso):
    """Cierra FFmpeg con 'q' para no dañar el último archivo."""
    if proceso.poll() is None:
        try:
            proceso.communicate(b"q", timeout=15)
        except (subprocess.TimeoutExpired, OSError):
            proceso.kill()
            proceso.wait()


def controlar_grabacion(carpeta, horas_meta, minutos_por_archivo):
    """Graba hasta la meta y devuelve el estado final de la sesión."""
    proceso = iniciar_ffmpeg(carpeta, minutos_por_archivo)
    horas = 0.0
    ultimo_audio = time.time()       # última vez que llegó audio
    ultimo_intento = time.time()     # última vez que se abrió FFmpeg
    estado = "grabando"
    try:
        while horas < horas_meta:
            guardar_estado(carpeta, estado, horas_meta, horas)
            time.sleep(2)

            horas_ahora = horas_estimadas(carpeta)
            if horas_ahora > horas:
                if estado == "reconectando":
                    log.info("Señal recuperada")
                horas = horas_ahora
                ultimo_audio = time.time()
                estado = "grabando"

            if gb_libres(carpeta) < config.GB_LIBRES_MINIMO:
                log.error("Queda poco espacio en disco, se detiene")
                return "error"

            sin_audio = time.time() - ultimo_audio
            if sin_audio > config.MINUTOS_MAX_SIN_AUDIO * 60:
                log.error("Demasiado tiempo sin señal, se detiene")
                return "error"

            espera = time.time() - max(ultimo_audio, ultimo_intento)
            if (proceso.poll() is not None
                    or espera > config.SEGUNDOS_SIN_AUDIO):
                log.warning("Sin señal, reconectando (ver ffmpeg.log)")
                estado = "reconectando"
                guardar_estado(carpeta, estado, horas_meta, horas)
                detener_ffmpeg(proceso)
                time.sleep(config.ESPERA_RECONEXION)
                proceso = iniciar_ffmpeg(carpeta, minutos_por_archivo)
                ultimo_intento = time.time()
        return "completada"
    except KeyboardInterrupt:
        return "interrumpida"
    finally:
        detener_ffmpeg(proceso)


def grabar(carpeta_base, horas_meta, minutos_por_archivo):
    """Crea una sesión nueva, graba y verifica el resultado."""
    ffmpeg = buscar_ffmpeg()
    carpeta = carpeta_base / f"sesion_{datetime.now():%Y%m%d_%H%M%S}"
    carpeta.mkdir(parents=True)
    gb_necesarios = (horas_meta * 3600 * config.BYTES_POR_SEGUNDO / 1e9
                     + config.GB_LIBRES_MINIMO)
    if gb_libres(carpeta) < gb_necesarios:
        raise SystemExit(f"Necesitas {gb_necesarios:.1f} GB libres.")

    preparar_log(carpeta)
    log.info("Inicio en %s (meta: %s h)", carpeta, horas_meta)
    log.info("FFmpeg: %s", ffmpeg)
    evitar_suspension(True)
    try:
        estado = controlar_grabacion(carpeta, horas_meta, minutos_por_archivo)
        horas = verificar_sesion(carpeta)
        guardar_estado(carpeta, estado, horas_meta, horas)
    finally:
        evitar_suspension(False)
    log.info("Sesión %s: %.2f h válidas", estado, horas)
