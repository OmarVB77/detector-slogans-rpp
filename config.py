from pathlib import Path

# Carpetas
RAIZ = Path(__file__).resolve().parent
DIR_AUDIO = RAIZ / "data" / "raw"
DIR_AUDIO_PRUEBA = RAIZ / "data" / "prueba"

# Opcional: si este archivo existe, se usa en lugar del que trae el entorno
FFMPEG_PORTABLE = RAIZ / "herramientas" / "ffmpeg.exe"

# Grabación
URL_STREAM = "https://mdstrm.com/audio/5fab3416b5f9ef165cfab6e9/icecast.audio"
HORAS_GRABACION = 16
MINUTOS_POR_ARCHIVO = 15
HORAS_PRUEBA = 0.05            # 3 minutos
MINUTOS_POR_ARCHIVO_PRUEBA = 1

# Audio: WAV mono de 16 bits (2 bytes por muestra)
FRECUENCIA = 22050
BYTES_POR_SEGUNDO = FRECUENCIA * 2

# Control de fallas
SEGUNDOS_SIN_AUDIO = 60        # si no crece en este tiempo, se reconecta
ESPERA_RECONEXION = 5          # segundos entre intentos
MINUTOS_MAX_SIN_AUDIO = 60     # si supera este tiempo, se rinde
GB_LIBRES_MINIMO = 1
