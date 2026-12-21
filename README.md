# Detector de slogans en RPP

Detecta slogans publicitarios en el streaming de RPP Noticias. Usa características acústicas (librosa y FFT) y una red neuronal multicapa (MLP) que clasifica bloques de 2 segundos en 10 slogans más la clase `OTROS`.

Examen final de Analítica de Datos, Grupo 3. Universidad Nacional de Ingeniería, Lima, Perú.

**Autores:** Matias Calderon, Edwin Carrero, Gabriel Chavez, Max Palomino, Omar Vega

## Resultados

| Evaluación | Métrica | Valor |
|---|---|---|
| Por segmento (validación cruzada por grupos, 5 pliegues, 2273 segmentos) | Exactitud | 99.1 % |
| | F1 macro | 0.986 |
| Por emisión (4 h continuas, posteriores a las horas de entrenamiento) | Emisiones detectadas | 46 de 47 (97.9 %) |
| | Precisión | 93.9 % |
| | Falsas alarmas | 0.75 por hora |

Slogans: ASBANC 1820, BCP, Caja Ica, Cáritas, Inca Kola, Pluspetrol, RPP 89.7, RPP Alerta, RPP Confianza y Scotiabank.

## Estructura

```
grabacion/        Programa que grabó las 16 h del streaming, con su registro de evidencia
src/              Detector: main.py y un archivo por paso (p01 a p13)
src/web/          Página de la clasificación en tiempo real
resultados/       Dataset, transcripciones, métricas, figuras y modelo entrenado
web_resultados/   Página con los resultados (abrir index.html)
```

## Instalación

Probado con Python 3.11.

```
pip install -r requirements.txt
```

## Uso

Clasificación en vivo. Usa el modelo incluido y no necesita los audios:

```
python src/main.py vivo
```

Luego abrir http://localhost:8000

Repetir el entrenamiento completo. Necesita los audios:

```
python src/main.py offline
```

Grabar el streaming:

```
cd grabacion
pip install -r requirements.txt
python main.py grabar --horas 16
python -m evidencia.monitor        # en otra consola, registra la evidencia
```

## Datos

Los audios no están en el repositorio por su tamaño (unos 159 MB por hora). Las grabaciones están en [Google Drive](https://drive.google.com/drive/folders/1bfzJbB7j5nVUEIvpzkuc_FPp9i4pwRL6).

Copiar los WAV y `archivos.csv` en `data/raw/sesion_20261216_023459/`, o indicar otra carpeta con la variable de entorno `RPP_AUDIOS`. El análisis usó 13 de las 16 horas grabadas.

Los segmentos etiquetados, los clips de revisión y el barrido se generan al ejecutar `offline`.
