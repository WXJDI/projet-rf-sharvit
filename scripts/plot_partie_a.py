"""plot_partie_a.py - Graphiques de la partie A (k-NN, vote, protocoles)

Lit les CSV produits par `build/knn_study --csv` et ecrit dans results/ :
  - partie_a_effet_k.png            : taux de reconnaissance en fonction de k (2a)
  - partie_a_distances.png          : comparaison des distances L1, L2, L3 (2a)
  - partie_a_k_selon_protocole.png  : effet de k selon le protocole (4a)
  - partie_a_protocoles_18.png      : effet du protocole sur 18 classes (4a)

Usage (depuis la racine du projet) :
    build/knn_study --csv
    python scripts/plot_partie_a.py
Necessite pandas et matplotlib (pip install pandas matplotlib).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas de fenetre : on ecrit seulement les fichiers
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
DESCRIPTORS = ["ART", "GFD", "SA", "YNG", "ZRK"]

# Palette categorielle (ordre fixe, verifiee pour les daltoniens) ; la forme des
# points double la couleur pour que chaque serie reste lisible en noir et blanc
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "font.size": 10,
    "text.color": TEXT,
    "axes.labelcolor": TEXT_SECONDARY,
    "axes.edgecolor": "#bbbbbb",
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": TEXT_SECONDARY,
    "ytick.color": TEXT_SECONDARY,
    "legend.frameon": False,
})


# Affiche l'axe des y en pourcentage
def percent_axis(ax):
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=6, integer=True))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f} %"))


def best_configs(grid):
    """Meilleur reglage par descripteur : meme critere que knn_study
    (taux, puis F-mesure, puis plus petit k, puis L2)."""
    g = grid.copy()
    g["is_l2"] = (g["distance"] == "L2").astype(int)
    g = g.sort_values(["descripteur", "t_reco", "f1", "k", "is_l2"],
                      ascending=[True, False, False, True, False])
    return g.groupby("descripteur").head(1).set_index("descripteur")


# Taux en fonction de k, une courbe par descripteur (meilleure normalisation et distance)
def plot_effet_k(grid, best):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, name in enumerate(DESCRIPTORS):
        b = best.loc[name]
        rows = grid[(grid.descripteur == name) & (grid.normalisation == b.normalisation)
                    & (grid.distance == b.distance)].sort_values("k")
        # Les premieres series sont dessinees plus grosses : quand deux descripteurs ont
        # le meme taux, le marqueur du dessous reste visible autour de celui du dessus
        ax.plot(rows.k, rows.t_reco * 100, color=COLORS[i], marker=MARKERS[i],
                markersize=11 - 1.2 * i, markeredgecolor="white", markeredgewidth=1,
                linewidth=1.8, label=f"{name} ({b.distance}, {b.normalisation})")
    ax.set_xticks(sorted(grid.k.unique()))
    ax.set_xlabel("k (nombre de voisins)")
    ax.set_ylabel("Taux de reconnaissance")
    percent_axis(ax)
    ax.set_title("Effet de k sur le k-NN (6 classes, Leave-One-Out)", loc="left")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    ax.set_ylim(top=101.5)
    ax.legend(loc="lower left", fontsize=9)
    fig.text(0.01, 0.01, "Chaque descripteur garde la distance et la normalisation de son meilleur réglage.\n"
             "Les courbes d'ART, GFD et ZRK se superposent souvent.",
             color=TEXT_SECONDARY, fontsize=8)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(RESULTS / "partie_a_effet_k.png")
    plt.close(fig)


# Compare L1, L2 et L3 : meilleur taux et taux moyen pour chaque descripteur
def plot_distances(grid):
    distances = ["L1", "L2", "L3"]
    best = grid.groupby(["descripteur", "distance"]).t_reco.max().unstack() * 100
    mean = grid.groupby(["descripteur", "distance"]).t_reco.mean().unstack() * 100

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=False)
    panels = [(axes[0], best, "Meilleur taux\n(k et normalisation optimisés)"),
              (axes[1], mean, "Taux moyen\n(sur les 6 valeurs de k et 3 normalisations)")]
    offsets = [-0.2, 0.0, 0.2]
    for ax, table, title in panels:
        for j, d in enumerate(distances):
            x = [i + offsets[j] for i in range(len(DESCRIPTORS))]
            ax.plot(x, table.loc[DESCRIPTORS, d], linestyle="none", marker=MARKERS[j],
                    markersize=7, color=COLORS[j], label=d)
        ax.set_xticks(range(len(DESCRIPTORS)))
        ax.set_xticklabels(DESCRIPTORS)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=10)
        percent_axis(ax)
    axes[0].set_ylabel("Taux de reconnaissance")
    axes[0].legend(title="Distance", loc="lower left", fontsize=9)
    fig.suptitle("Comparaison des distances du k-NN (6 classes, Leave-One-Out)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(RESULTS / "partie_a_distances.png")
    plt.close(fig)


# Taux moyen des 5 descripteurs en fonction de k, une courbe par protocole
def plot_k_selon_protocole(kp):
    order = ["2-fold", "4-fold", "6-fold", "LOO"]
    sizes = {"2-fold": "6 app. / classe", "4-fold": "9 app. / classe",
             "6-fold": "10 app. / classe", "LOO": "11 app. / classe"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, proto in enumerate(order):
        rows = kp[kp.protocole == proto].sort_values("k")
        ax.plot(rows.k, rows.t_reco_moyen * 100, color=COLORS[i], marker=MARKERS[i], markersize=6,
                linewidth=1.8, label=f"{proto} ({sizes[proto]})")
    ax.set_xticks(sorted(kp.k.unique()))
    ax.set_xlabel("k (nombre de voisins)")
    ax.set_ylabel("Taux de reconnaissance moyen")
    percent_axis(ax)
    ax.set_title("Effet de k selon le protocole de test (6 classes)", loc="left")
    ax.legend(loc="lower left", fontsize=9)
    fig.text(0.01, 0.01, "Moyenne des 5 descripteurs, chacun avec la distance et la normalisation "
             "de son meilleur réglage.", color=TEXT_SECONDARY, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(RESULTS / "partie_a_k_selon_protocole.png")
    plt.close(fig)


# Effet du protocole sur 18 classes : taux final et ecart entre les plis
def plot_protocoles(proto, classes=18):
    order = ["2-fold", "4-fold", "6-fold", "LOO"]
    suffix = f"_{classes}"
    panels = [(d, proto[proto.methode == d + suffix]) for d in DESCRIPTORS]
    votes = proto[proto.methode == "VOTE" + suffix]
    for setting in votes.reglage.unique():
        panels.append((f"VOTE {setting}".replace("adaptee", "adapté").replace("optimise", "optimisé"), votes[votes.reglage == setting]))

    cols = 4
    rows_n = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(11, 3.1 * rows_n))
    axes = axes.flatten()
    for ax, (title, data) in zip(axes, panels):
        data = data.set_index("protocole").loc[order]
        x = range(len(order))
        rate = data.t_reco * 100
        # Intervalle min-max des taux pli par pli : seulement pour les k-fold
        # (en LOO un pli ne contient qu'une forme et vaut 0 ou 100 %)
        low = [(r - mn * 100) if p != "LOO" else 0 for p, r, mn in zip(order, rate, data.min_pli)]
        high = [(mx * 100 - r) if p != "LOO" else 0 for p, r, mx in zip(order, rate, data.max_pli)]
        ax.errorbar(x, rate, yerr=[low, high], fmt="o", color=COLORS[0], markersize=6,
                    ecolor="#9dc8f7", elinewidth=1.6, capsize=4)
        for xi, r in zip(x, rate):
            ax.annotate(f"{r:.1f}", (xi, r), textcoords="offset points", xytext=(8, -3),
                        fontsize=8, color=TEXT)
        ax.set_xticks(list(x))
        ax.set_xticklabels(order, fontsize=8)
        ax.set_xlim(-0.5, len(order) - 0.3)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, loc="left", fontsize=9)
        percent_axis(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(f"Effet du protocole de test ({classes} classes) : taux cumulé et dispersion entre plis",
                 x=0.01, ha="left", fontweight="bold")
    fig.text(0.01, 0.01, "Point = taux tous plis cumulés. Barre = du pli le moins bon au meilleur (k-fold seulement ; "
             "en LOO chaque pli vaut 0 % ou 100 %). Échelle propre à chaque méthode.",
             color=TEXT_SECONDARY, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(RESULTS / f"partie_a_protocoles_{classes}.png")
    plt.close(fig)


# Lit les CSV puis ecrit les quatre images dans results/
def main():
    grid = pd.read_csv(RESULTS / "knn_etude_k_distance_6.csv")
    best = best_configs(grid)
    plot_effet_k(grid, best)
    plot_distances(grid)
    plot_k_selon_protocole(pd.read_csv(RESULTS / "knn_k_selon_protocole_6.csv"))
    plot_protocoles(pd.read_csv(RESULTS / "protocoles_4a.csv"), 18)
    print("Graphiques ecrits dans", RESULTS)


if __name__ == "__main__":
    main()
