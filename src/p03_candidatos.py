"""Paso 3 (apoyo al etiquetado): busca frases que se repiten en las transcripciones
(los spots publicitarios se emiten muchas veces al día) para proponer slogans candidatos.
Salida: resultados/candidatos_frases.csv (frase, n_emisiones, archivos, primeras apariciones)."""
import json, re, unicodedata, collections
import pandas as pd
from config import TRANS, RES

def norm(t):
    t = unicodedata.normalize("NFKD", t.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9 ]+", " ", t).split()

def cargar():
    filas = []
    for f in sorted(TRANS.glob("rpp_*.json")):
        for s in json.loads(f.read_text(encoding="utf8")):
            filas.append((f.stem, s["ini"], s["fin"], s["texto"], norm(s["texto"])))
    return filas

def ngramas_repetidos(filas, n=5, min_rep=6):
    cnt, ubic = collections.Counter(), collections.defaultdict(list)
    for arch, ini, fin, txt, toks in filas:
        vistos = set()
        for i in range(len(toks) - n + 1):
            g = " ".join(toks[i:i+n])
            if g in vistos: continue
            vistos.add(g); cnt[g] += 1; ubic[g].append((arch, ini, txt))
    out = []
    for g, c in cnt.most_common():
        if c < min_rep: break
        out.append({"frase": g, "n": c, "archivos": len({a for a, _, _ in ubic[g]}),
                    "ejemplo": ubic[g][0][2], "apariciones": "; ".join(f"{a}@{i:.1f}" for a, i, _ in ubic[g][:8])})
    return pd.DataFrame(out)

if __name__ == "__main__":
    filas = cargar()
    df = ngramas_repetidos(filas)
    df.to_csv(RES / "candidatos_frases.csv", index=False, encoding="utf-8-sig")
    print(len(filas), "segmentos;", len(df), "n-gramas repetidos")
