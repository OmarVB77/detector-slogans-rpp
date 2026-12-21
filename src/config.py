"""Configuración común del proyecto Detector de Slogans RPP."""
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]                    # raíz del repositorio
SESION = "sesion_20261216_023459"
# Carpeta con los WAV de la sesión (descargar de Drive). Se puede cambiar con la variable de entorno RPP_AUDIOS.
RAW = Path(os.environ.get("RPP_AUDIOS", BASE / "data/raw" / SESION))
RES = BASE / "resultados"
TRANS = RES / "transcripciones"
SEG = RES / "segmentos_etiquetados"      # Carpeta con los segmentos renombrados por etiqueta
FIG = RES / "figuras"
MOD = RES / "modelo"
STREAM_URL = "https://mdstrm.com/audio/5fab3416b5f9ef165cfab6e9/icecast.audio"
DRIVE_URL = "https://drive.google.com/drive/folders/1bfzJbB7j5nVUEIvpzkuc_FPp9i4pwRL6"
SR = 22050          # frecuencia de muestreo (Hz)
K = 2.0             # duración del bloque de segmentación (s) -> justificado en p04
HOP = 0.25          # desplazamiento entre ventanas al etiquetar (s)
SEED = 42

for d in (RES, TRANS, SEG, FIG, MOD):
    d.mkdir(parents=True, exist_ok=True)
