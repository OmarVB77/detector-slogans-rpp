"""Paso 7: EDA. Tipo de problema (clasificación multiclase supervisada), balance de clases,
estadística descriptiva, correlación y ranking de atributos (ANOVA F, información mutua, Random Forest)."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, seaborn as sns
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from config import RES, FIG, SEED

def eda(df):
    X = df.drop(columns=["archivo", "clase"]); y = df["clase"]
    conteo = y.value_counts().sort_index()
    conteo.to_csv(RES / "eda_conteo_clases.csv", encoding="utf-8-sig")
    ax = conteo.plot.bar(color="#3b6ea5", figsize=(8, 3.5)); ax.set_ylabel("n segmentos")
    ax.set_title("Distribución de clases"); plt.tight_layout(); plt.savefig(FIG / "eda_clases.png", dpi=120); plt.close()
    X.describe().T.to_csv(RES / "eda_descriptiva.csv", encoding="utf-8-sig")
    nulos = X.isna().sum().sum()
    # Ranking de atributos
    Xf = X.fillna(X.median())
    F, pF = f_classif(Xf, y)
    MI = mutual_info_classif(Xf, y, random_state=SEED)
    rf = RandomForestClassifier(400, random_state=SEED, n_jobs=-1).fit(Xf, y)
    rk = pd.DataFrame({"atributo": X.columns, "F_anova": F, "p_valor": pF, "info_mutua": MI,
                       "importancia_rf": rf.feature_importances_})
    for c in ["F_anova", "info_mutua", "importancia_rf"]:
        rk["rank_" + c] = rk[c].rank(ascending=False)
    rk["rank_promedio"] = rk[[c for c in rk if c.startswith("rank_")]].mean(axis=1)
    rk = rk.sort_values("rank_promedio").reset_index(drop=True)
    rk.to_csv(RES / "eda_ranking_atributos.csv", index=False, encoding="utf-8-sig")
    top = rk.atributo.head(25).tolist()
    plt.figure(figsize=(11, 9)); sns.heatmap(Xf[top].corr(), cmap="RdBu_r", center=0, square=True,
                                             cbar_kws={"shrink": .6}); plt.title("Correlación (top-25 atributos)")
    plt.tight_layout(); plt.savefig(FIG / "eda_correlacion.png", dpi=110); plt.close()
    plt.figure(figsize=(8, 6)); r = rk.head(25)[::-1]
    plt.barh(r.atributo, r.info_mutua, color="#3b6ea5"); plt.xlabel("Información mutua con la clase")
    plt.title("Ranking de atributos (top 25)"); plt.tight_layout(); plt.savefig(FIG / "eda_ranking.png", dpi=120); plt.close()
    # Capacidad individual: exactitud de un árbol de 1 nivel por atributo (¿un atributo solo separa?)
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.model_selection import cross_val_score
    indiv = []
    for a in rk.atributo.head(15):
        s = cross_val_score(DecisionTreeClassifier(max_depth=4, random_state=SEED), Xf[[a]], y, cv=5).mean()
        indiv.append({"atributo": a, "exactitud_individual": s})
    pd.DataFrame(indiv).to_csv(RES / "eda_exactitud_individual.csv", index=False, encoding="utf-8-sig")
    return {"n": len(df), "n_atributos": X.shape[1], "n_clases": y.nunique(), "nulos": int(nulos),
            "ratio_desbalance": float(conteo.max() / conteo.min())}, rk
