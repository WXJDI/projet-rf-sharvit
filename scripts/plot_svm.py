"""plot_svm.py - Graphique de l'etape 2d (SVM)

Lit results/svm_grille_6.csv, produit par `build/svm_study --csv`, et ecrit
results/svm_etape_2d.png : taux du SVM RBF selon (C, gamma), descripteur CONCAT,
6 classes, LOO. (La comparaison SVM / 1-NN est un tableau dans le rapport.)

Usage (depuis la racine du projet) :
    build/svm_study --csv
    python scripts/plot_svm.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
TEXT, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "savefig.dpi": 200, "font.size": 10, "text.color": TEXT,
    "axes.labelcolor": TEXT_SECONDARY, "axes.edgecolor": "#bbbbbb",
    "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
})


# Ecrit 0.5 sous la forme 2^-1 pour les axes
def pow2_label(v):
    return f"$2^{{{int(round(np.log2(v)))}}}$"


# Grille (C, gamma) en couleur, avec le taux ecrit dans chaque case
def heatmap(ax, grid, name):
    g = grid[grid.descripteur == name].pivot(index="C", columns="gamma", values="t_reco") * 100
    im = ax.imshow(g.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(g.columns)), [pow2_label(v) for v in g.columns])
    ax.set_yticks(range(len(g.index)), [pow2_label(v) for v in g.index])
    ax.set_xlabel("gamma")
    ax.set_ylabel("C")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(g.values):
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                color="white" if v > 60 else TEXT)
    ax.set_title(f"SVM RBF, {name}, 6 classes (LOO)", fontsize=10)
    return im


# Lit la grille du SVM et ecrit l'image dans results/
def main():
    grid = pd.read_csv(RESULTS / "svm_grille_6.csv")
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    im = heatmap(ax, grid, "CONCAT")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="taux (%)")
    fig.tight_layout()
    out = RESULTS / "svm_etape_2d.png"
    fig.savefig(out, bbox_inches="tight")
    print("ecrit :", out)


if __name__ == "__main__":
    main()
