"""plot_acp_confusion.py - Deux figures du rapport

  - results/acp_descripteurs.png : projection des 72 formes des 6 premieres
    classes sur les deux premiers axes de l'ACP, pour chaque descripteur.
    Normalisation adaptee, comme pour le k-NN (ART et GFD bruts, les autres
    en min-max).
  - results/cm_vote_18.png : matrice de confusion du vote sur 18 classes,
    lue dans results/cm_vote_18_adaptee.csv (produit par build/experiments --csv).

Usage (depuis la racine du projet) :
    python scripts/plot_acp_confusion.py [dossier_Signatures]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SIGNATURES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "=SharvitB2" / "=Signatures"

# Meme registre que knownDescriptors() en C++ : nom, dossier, extension, normalisation adaptee
DESCRIPTORS = [("ART", "=ART", ".art", None), ("GFD", "=GFD", ".gfd", None),
               ("SA", "=SA", ".sa", "minmax"), ("YNG", "=Yang", ".yng", "minmax"),
               ("ZRK", "=Zernike7", ".zrk.txt", "minmax")]
N_CLASSES, N_SAMPLES = 6, 12
EPS = 1e-4  # meme seuil que le Normalizer C++ : une composante constante est mise a 0

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
CLASS_NAMES = ["C1 oiseau", "C2 os", "C3", "C4 chameau", "C5 voiture", "C6"]
TEXT, TEXT_SECONDARY = "#191919", "#666666"

plt.rcParams.update({
    "savefig.dpi": 200, "font.size": 9, "text.color": TEXT,
    "axes.labelcolor": TEXT_SECONDARY, "axes.edgecolor": "#bbbbbb",
    "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
})


def find_file(folder, stem, ext):
    """Comme le chargeur C++ : nom attendu, sinon premier fichier 'stem.*'
    (quelques fichiers de l'archive sont mal nommes)."""
    path = folder / (stem + ext)
    if path.exists():
        return path
    for p in sorted(folder.iterdir()):
        if p.name.startswith(stem + "."):
            return p
    raise FileNotFoundError(path)


# Lit les 72 vecteurs (6 classes x 12) d'un descripteur, avec leur classe
def load(folder, ext):
    X, y = [], []
    for c in range(1, N_CLASSES + 1):
        for n in range(1, N_SAMPLES + 1):
            stem = f"s{c:02d}n{n:03d}"
            values = [float(v) for v in find_file(SIGNATURES / folder, stem, ext).read_text().split()]
            X.append(values)
            y.append(c - 1)
    return np.array(X), np.array(y)


# Ramene chaque composante entre 0 et 1, comme MinMaxNormalizer en C++
def minmax(X):
    lo, hi = X.min(axis=0), X.max(axis=0)
    span = hi - lo
    out = np.zeros_like(X)
    keep = span > EPS
    out[:, keep] = (X[:, keep] - lo[keep]) / span[keep]
    return out


def pca2(X):
    """Deux premieres composantes principales (SVD de la matrice centree)."""
    Xc = X - X.mean(axis=0)
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    variance = s ** 2 / np.sum(s ** 2)
    return Xc @ vt[:2].T, variance[:2]


# Figure ACP : un petit graphique par descripteur, une couleur par classe
def plot_acp():
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.0))
    for ax, (name, folder, ext, norm) in zip(axes, DESCRIPTORS):
        X, y = load(folder, ext)
        if norm == "minmax":
            X = minmax(X)
        P, var = pca2(X)
        for c in range(N_CLASSES):
            m = y == c
            ax.scatter(P[m, 0], P[m, 1], s=22, color=COLORS[c], marker=MARKERS[c],
                       edgecolor="white", linewidth=0.5, label=CLASS_NAMES[c])
        ax.set_title(f"{name} ({100 * var.sum():.0f} % de variance)")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("axe 1")
        ax.set_ylabel("axe 2")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = RESULTS / "acp_descripteurs.png"
    fig.savefig(out, bbox_inches="tight")
    print("ecrit :", out)


# Figure de la matrice de confusion du vote sur 18 classes
def plot_confusion():
    cm = pd.read_csv(RESULTS / "cm_vote_18_adaptee.csv", index_col=0)
    cm = cm.loc[[r for r in cm.index if r.startswith("C")], [c for c in cm.columns if c.startswith("C")]]
    M = cm.values.astype(int)
    n = len(M)
    fig, ax = plt.subplots(figsize=(4.6, 4.3))
    # Diagonale (bonnes reponses) en bleu, erreurs en orange : deux roles differents
    img = np.ones((n, n, 3))
    blue, orange = np.array([0x25, 0x7d, 0xe0]) / 255, np.array([0xf4, 0x72, 0x30]) / 255
    for i in range(n):
        for j in range(n):
            if M[i, j] == 0:
                continue
            base = blue if i == j else orange
            strength = 0.25 + 0.75 * min(M[i, j], 12) / 12 if i == j else 1.0
            img[i, j] = 1 - strength * (1 - base)
    ax.imshow(img, interpolation="nearest")
    for i in range(n):
        for j in range(n):
            if M[i, j]:
                ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=6.5,
                        color="white" if (i == j and M[i, j] > 6) or i != j else TEXT)
    labels = [c.replace("C", "") for c in cm.columns]
    ax.set_xticks(range(n), labels, fontsize=7)
    ax.set_yticks(range(n), labels, fontsize=7)
    ax.set_xlabel("classe prédite")
    ax.set_ylabel("vraie classe")
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="#eeeeee", linewidth=0.5)
    ax.tick_params(which="minor", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)
    errors = M.sum() - np.trace(M)
    ax.set_title(f"Vote, 18 classes (LOO) : {errors} erreurs sur {M.sum()}")
    fig.tight_layout()
    out = RESULTS / "cm_vote_18.png"
    fig.savefig(out, bbox_inches="tight")
    print("ecrit :", out)


if __name__ == "__main__":
    plot_acp()
    plot_confusion()
