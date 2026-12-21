"""Paso 9: visualización de patrones con PCA (2D y 3D), centroides por clase y matriz de distancias."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist
from config import RES, FIG, SEED
PAL = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#17becf', '#bcbd22', '#393b79', '#000000', '#e7ba52']
color = lambda clases, i: '#bbbbbb' if clases[i] == 'OTROS' else PAL[[c for c in clases if c != 'OTROS'].index(clases[i])]

def pca_visual(Xn, y, le):
    pca = PCA(n_components=10, random_state=SEED).fit(Xn)
    Z = pca.transform(Xn)[:, :3]
    clases = le.classes_
    fig = plt.figure(figsize=(13, 5.5))
    ax = fig.add_subplot(121)
    for i, c in enumerate(clases):
        m = y == i
        ax.scatter(Z[m, 0], Z[m, 1], s=6 if c == "OTROS" else 9, alpha=.25 if c == "OTROS" else .7,
                   color=color(clases, i), label=c)
    ax.set_xlabel("PC1 (%.1f%%)" % (100*pca.explained_variance_ratio_[0]))
    ax.set_ylabel("PC2 (%.1f%%)" % (100*pca.explained_variance_ratio_[1])); ax.legend(fontsize=6, markerscale=2)
    ax3 = fig.add_subplot(122, projection="3d")
    for i, c in enumerate(clases):
        m = y == i
        ax3.scatter(Z[m, 0], Z[m, 1], Z[m, 2], s=4, alpha=.2 if c == "OTROS" else .6,
                    color=color(clases, i))
    ax3.set_xlabel("PC1"); ax3.set_ylabel("PC2"); ax3.set_zlabel("PC3")
    plt.tight_layout(); plt.savefig(FIG / "pca_2d_3d.png", dpi=120); plt.close()
    cent = np.array([Z[y == i].mean(0) for i in range(len(clases))])
    D = cdist(cent, cent)
    dfc = pd.DataFrame(cent, index=clases, columns=["PC1", "PC2", "PC3"])
    dfd = pd.DataFrame(D, index=clases, columns=clases)
    dfc.to_csv(RES / "pca_centroides.csv", encoding="utf-8-sig"); dfd.to_csv(RES / "pca_distancias.csv", encoding="utf-8-sig")
    # Separabilidad: índice de silueta en el espacio PCA-3D y en el espacio completo
    from sklearn.metrics import silhouette_score
    sil3 = silhouette_score(Z, y, sample_size=min(4000, len(y)), random_state=SEED)
    silf = silhouette_score(Xn, y, sample_size=min(4000, len(y)), random_state=SEED)
    var = pca.explained_variance_ratio_
    return {"var_pc": var.tolist(), "var_3d": float(var[:3].sum()), "silueta_3d": float(sil3),
            "silueta_completo": float(silf)}, dfc, dfd
