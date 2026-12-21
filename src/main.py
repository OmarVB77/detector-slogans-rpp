"""Programa principal: mainProcess llama a los sub-procedimientos de cada paso de la metodología.
Uso:  python main.py offline   -> pasos 2 a 11 (fuera de línea: etiquetado, dataset, entrenamiento)
      python main.py grabar 16 -> paso 1 (adquisición en tiempo real)
      python main.py vivo      -> paso 12 (clasificación en tiempo real + página web)"""
import sys, json, time
import numpy as np, pandas as pd
from config import RES, K

def mainProcess(modo="offline"):
    t = {}
    if modo == "grabar":                                    # Paso 1: adquisición
        import p01_adquisicion; p01_adquisicion.grabar(float(sys.argv[2]) if len(sys.argv) > 2 else 16); return
    if modo == "vivo":                                      # Paso 12: tiempo real
        import p12_tiempo_real; p12_tiempo_real.iniciar(); return
    import p02_transcribir, p03_candidatos, p03b_ocurrencias, p04_segmentacion, p05_etiquetado, p05a_consistencia, \
        p05b_evidencia, p06_dataset, p07_eda, p08_preparacion, p09_pca, p10_entrenamiento, p11_evaluacion, \
        p11b_barrido, p11c_eventos
    from config import RAW, BASE
    t0 = time.time(); p02_transcribir.transcribir("base"); t["transcripcion"] = time.time() - t0          # Paso 2
    p03_candidatos.ngramas_repetidos(p03_candidatos.cargar()).to_csv(RES / "candidatos_frases.csv", index=False)  # Paso 3
    sl = json.loads((BASE / "src/slogans.json").read_text(encoding="utf8"))
    occ = p03b_ocurrencias.buscar(sl)                                                                      # Paso 3b
    occ, Dm = p05a_consistencia.consistencia(occ)                                                         # Paso 5a
    occ = p05a_consistencia.proponer_validacion(occ, Dm)
    occ.to_csv(RES / "etiquetas_slogans.csv", index=False, encoding="utf-8-sig")
    # (pausa) validación manual: abrir resultados/revision/revision_etiquetas.html, escuchar y exportar
    p05b_evidencia.pagina_revision()
    if (RES / "validacion_manual.csv").exists():
        p05b_evidencia.aplicar_validacion_manual(RES / "validacion_manual.csv")
    p05_etiquetado.etiquetar(n_otros=1000)                                                                # Paso 5
    p05b_evidencia.cuadro_muestras()
    v = pd.read_csv(RES / "etiquetas_slogans.csv"); v = v[v.validado == 1].assign(grupo=lambda d: "E" + d.index.astype(str))
    p04_segmentacion.duraciones(v)                                                                        # Paso 4
    ot = pd.DataFrame(p05_etiquetado.ventanas_otros(v, 200), columns=["archivo", "ini"]).assign(clase="OTROS")
    ot["grupo"] = "O" + ot.index.astype(str)
    p04_segmentacion.experimento_k(v[["archivo", "ini", "clase", "grupo"]], ot, ks=(0.1, 0.5, 1, 2, 3, 4))
    t0 = time.time(); df = p06_dataset.construir_dataset(); t["dataset"] = time.time() - t0               # Paso 6
    info, rk = p07_eda.eda(df)                                                                            # Paso 7
    p06_dataset.histogramas(df, rk.atributo.head(4).tolist())
    g = df.merge(pd.read_csv(RES / "segmentos.csv")[["archivo", "grupo"]], on="archivo").grupo
    Xn, y, le, dfp, rep = p08_preparacion.preparar(df, rk)                                                # Paso 8
    p09_pca.pca_visual(Xn, y, le)                                                                         # Paso 9
    folds = p10_entrenamiento.pliegues(Xn, y, g.loc[Xn.index].values)                                    # Paso 10
    t0 = time.time(); tab, n_opt = p10_entrenamiento.buscar_neuronas(Xn, y, folds); t["busqueda"] = time.time() - t0
    r, oof, proba = p10_entrenamiento.cv_modelo(Xn, y, folds, n_opt)
    res, _ = p11_evaluacion.evaluar(y, oof, proba, le)                                                    # Paso 11
    p10_entrenamiento.entrenar_final(Xn, y, n_opt)
    json.dump({"n_opt": n_opt, "cv": r, "eval": res, "tiempos": t}, open(RES / "resumen_modelo.json", "w"), default=float, indent=1)
    for w in sorted(RAW.glob("rpp_*.wav")):
        if w.stat().st_size > 1e6: p11b_barrido.barrer(w)                                                 # Paso 11b
    T, glob = p11c_eventos.evaluar_eventos()                                                              # Paso 11c
    print(T.to_string()); print(glob)

if __name__ == "__main__":
    mainProcess(sys.argv[1] if len(sys.argv) > 1 else "offline")
