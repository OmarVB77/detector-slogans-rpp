import argparse

import config
from src import adquisicion


def etapa_grabar(args):
    if args.prueba:
        adquisicion.grabar(config.DIR_AUDIO_PRUEBA, config.HORAS_PRUEBA,
                           config.MINUTOS_POR_ARCHIVO_PRUEBA)
    else:
        adquisicion.grabar(config.DIR_AUDIO, args.horas,
                           config.MINUTOS_POR_ARCHIVO)


def etapa_verificar(args):
    carpeta = config.DIR_AUDIO_PRUEBA if args.prueba else config.DIR_AUDIO
    adquisicion.verificar_todo(carpeta)


# Cada paso nuevo de la metodología se agrega aquí
ETAPAS = {
    "grabar": etapa_grabar,
    "verificar": etapa_verificar,
}


def mainProcess():
    parser = argparse.ArgumentParser(description="Detector de slogans en RPP")
    parser.add_argument("etapa", choices=ETAPAS)
    parser.add_argument("--prueba", action="store_true",
                        help="usa la grabación corta de 3 minutos")
    parser.add_argument("--horas", type=float,
                        default=config.HORAS_GRABACION,
                        help="horas de audio a grabar")
    args = parser.parse_args()
    ETAPAS[args.etapa](args)


if __name__ == "__main__":
    mainProcess()
