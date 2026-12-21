"""Paso 3b: localiza cada emisión de los slogans definidos en slogans.json usando las marcas de tiempo
por palabra de Whisper. Genera resultados/etiquetas_propuestas.csv para validar manualmente."""
import json, re, pandas as pd
from config import TRANS, RES, BASE
from p03_candidatos import norm

def palabras_archivo(f):
    W = []
    for s in json.loads(f.read_text(encoding="utf8")):
        for a, b, w in s["palabras"]:
            for t in norm(w):
                W.append((a, b, t))
    return W

def buscar(slogans, margen_union=4.0):
    filas = []
    for f in sorted(TRANS.glob("rpp_*.json")):
        W = palabras_archivo(f)
        texto, pos = "", []
        for i, (_, _, t) in enumerate(W):
            pos.append(len(texto)); texto += t + " "
        idx = lambda c: max(0, next(i for i in range(len(pos) - 1, -1, -1) if pos[i] <= c))
        for s in slogans:
            for m in re.finditer(s["patron"], texto):
                i0, i1 = idx(m.start()), idx(max(m.start(), m.end() - 2))
                filas.append({"clase": s["id"], "archivo": f.stem, "ini": round(W[i0][0], 3),
                              "fin": round(W[i1][1], 3), "texto": m.group(0).strip()})
    df = pd.DataFrame(filas).sort_values(["clase", "archivo", "ini"])
    # une coincidencias muy cercanas de la misma clase (mismo spot)
    out = []
    for r in df.itertuples(index=False):
        if out and out[-1]["clase"] == r.clase and out[-1]["archivo"] == r.archivo and r.ini - out[-1]["fin"] < margen_union:
            out[-1]["fin"] = max(out[-1]["fin"], r.fin); out[-1]["texto"] += " | " + r.texto
        else:
            out.append(r._asdict())
    return pd.DataFrame(out)

if __name__ == "__main__":
    sl = json.loads((BASE / "src/slogans.json").read_text(encoding="utf8"))
    df = buscar(sl)
    df["validado"] = 0
    df.to_csv(RES / "etiquetas_propuestas.csv", index=False, encoding="utf-8-sig")
    print(df.groupby("clase").agg(n=("ini", "size"), archivos=("archivo", "nunique"),
                                  dur_media=("fin", lambda s: (s - df.loc[s.index, "ini"]).mean())).to_string())
