"""Registra la evidencia de la grabación. Solo lee la sesión: no la toca."""
import csv
import ctypes
import hashlib
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import config

PRUEBA = "--prueba" in sys.argv
CARPETA_BASE = config.DIR_AUDIO_PRUEBA if PRUEBA else config.DIR_AUDIO
SEG_REGISTRO = 10 if PRUEBA else 60
SEG_AVISO = 60 if PRUEBA else 2 * 3600
PAUSA = 2                      # segundos entre revisiones
REVISIONES_SIN_RESPUESTA = 60  # 2 minutos sin noticias del grabador
ACTIVOS = ("grabando", "reconectando")


def ahora():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def leer_estado(sesion):
    """Lee estado.json. Devuelve None si no existe o se está escribiendo."""
    try:
        return json.loads((sesion / "estado.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None


def esperar_sesion():
    """Espera hasta encontrar una sesión que esté grabando ahora."""
    print("Esperando a que empiece la grabación...", flush=True)
    while True:
        for sesion in sorted(CARPETA_BASE.glob("sesion_*"), reverse=True):
            estado = leer_estado(sesion)
            if estado and estado["estado"] in ACTIVOS:
                hora = datetime.fromisoformat(estado["actualizado"])
                reciente = (datetime.now() - hora).total_seconds() < 30
                if reciente and estado["horas_grabadas"] > 0:
                    return sesion
        time.sleep(PAUSA)


def agregar_fila(ruta, cabecera, fila):
    es_nuevo = not ruta.exists()
    with open(ruta, "a", newline="", encoding="utf-8-sig") as f:
        escritor = csv.writer(f)
        if es_nuevo:
            escritor.writerow(cabecera)
        escritor.writerow(fila)


def evento(salida, tipo, detalle=""):
    print(f"[{ahora()}] {tipo}: {detalle}", flush=True)
    agregar_fila(salida / "eventos.csv", ["fecha_hora", "evento", "detalle"],
                 [ahora(), tipo, detalle])


def medir(sesion):
    """Devuelve: archivo actual, su peso y el peso total en bytes."""
    archivos = sorted(sesion.glob("*.wav"))
    pesos = [a.stat().st_size for a in archivos]
    if not archivos:
        return "-", 0, 0
    return archivos[-1].name, pesos[-1], sum(pesos)


def avisar(sesion, salida, momento):
    """Muestra una ventana que recuerda tomar la captura."""
    archivo, peso, total = medir(sesion)
    horas = total / config.BYTES_POR_SEGUNDO / 3600
    evento(salida, "AVISO DE CAPTURA", momento)
    texto = (
        f"CAPTURA DE EVIDENCIA: {momento}\n"
        f"Fecha y hora: {datetime.now():%d/%m/%Y %H:%M:%S}\n\n"
        f"Sesión: {sesion.name}\n"
        f"Archivo actual: {archivo} ({peso / 1e6:.2f} MB)\n"
        f"Total grabado: {total / 1e6:.2f} MB ({horas:.2f} h)\n\n"
        "1. Deja visibles esta ventana, las consolas, la carpeta y el reloj.\n"
        "2. Presiona Windows + ImprPant (pantalla completa).\n"
        "3. Recién después presiona Aceptar."
    )
    if sys.platform == "win32":
        def ventana():
            ctypes.windll.user32.MessageBeep(0x40)
            ctypes.windll.user32.MessageBoxW(
                None, texto, "Evidencia RPP", 0x40 | 0x10000 | 0x40000)
        threading.Thread(target=ventana, daemon=True).start()
    else:
        print(texto, flush=True)


def registrar_tamano(sesion, salida, total_anterior):
    """Anota cuánto pesa la grabación y cuánto aumentó."""
    archivo, peso, total = medir(sesion)
    aumento = total - total_anterior
    horas = total / config.BYTES_POR_SEGUNDO / 3600
    agregar_fila(
        salida / "registro_tamano.csv",
        ["fecha_hora", "archivo", "bytes_archivo", "bytes_total",
         "aumento_bytes", "horas_audio"],
        [ahora(), archivo, peso, total, aumento, f"{horas:.4f}"])
    print(f"[{ahora()}] {archivo} | {peso / 1e6:.2f} MB | "
          f"+{aumento / 1e6:.2f} MB | total {total / 1e6:.2f} MB | "
          f"{horas:.2f} h", flush=True)
    return total


def vigilar(sesion, salida):
    """Sigue la sesión hasta que termina. Devuelve (motivo, bytes vistos)."""
    total = 0
    prox_registro = time.time()
    prox_aviso = time.time() + SEG_AVISO
    estado_anterior = "grabando"
    ultima_marca, sin_respuesta = None, 0

    while True:
        estado = leer_estado(sesion)
        if estado and estado["actualizado"] != ultima_marca:
            ultima_marca, sin_respuesta = estado["actualizado"], 0
        else:
            sin_respuesta += 1
        if sin_respuesta >= REVISIONES_SIN_RESPUESTA:
            return "el grabador dejó de responder", total

        if estado and estado["estado"] != estado_anterior:
            estado_anterior = estado["estado"]
            evento(salida, "ESTADO", estado_anterior)
            if estado_anterior not in ACTIVOS:
                return estado_anterior, total

        if time.time() >= prox_registro:
            total = registrar_tamano(sesion, salida, total)
            prox_registro = time.time() + SEG_REGISTRO
        if time.time() >= prox_aviso:
            avisar(sesion, salida, "EN PROCESO")
            prox_aviso = time.time() + SEG_AVISO
        time.sleep(PAUSA)


def guardar_huellas(sesion, salida):
    """Guarda el peso y la huella SHA-256 de cada archivo."""
    ruta = salida / "huellas_sha256.csv"
    ruta.unlink(missing_ok=True)
    for archivo in sorted(sesion.glob("*.wav")):
        with open(archivo, "rb") as f:
            huella = hashlib.file_digest(f, "sha256").hexdigest()
        agregar_fila(ruta, ["archivo", "bytes", "sha256"],
                     [archivo.name, archivo.stat().st_size, huella])


def main():
    try:
        sesion = esperar_sesion()
    except KeyboardInterrupt:
        return
    carpeta_salida = "salida_prueba" if PRUEBA else "salida"
    salida = Path(__file__).parent / carpeta_salida / sesion.name
    (salida / "capturas").mkdir(parents=True, exist_ok=True)

    avisar(sesion, salida, "INICIO")
    try:
        final, total = vigilar(sesion, salida)
    except KeyboardInterrupt:
        evento(salida, "MONITOR DETENIDO", "la grabación no se afecta")
        return
    registrar_tamano(sesion, salida, total)
    guardar_huellas(sesion, salida)
    avisar(sesion, salida, f"FIN ({final})")
    input("Toma la captura final y presiona Enter para cerrar...")


if __name__ == "__main__":
    main()
