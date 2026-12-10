# Projet RF – Reconnaissance de formes sur SharvitB2

Projet de M1 (Reconnaissance des Formes) : comparer cinq descripteurs de formes
(ART, GFD, SA, YNG, ZRK) associés à des classifieurs (k-NN, k-means, vote
majoritaire) sur la base SharvitB2 (18 classes × 12 images).

## Compiler et lancer

Prérequis : `g++` (C++17) et `make`. Sous Windows, utiliser `mingw32-make`
(fourni avec MinGW/WinLibs), avec Git installé.

```bash
make          # compile les programmes de apps/ dans build/
make run      # compile puis lance les expériences
make test     # compile et lance les tests
make rapport  # compile le rapport LaTeX -> rapport/rapport.pdf (latexmk requis)
make clean    # supprime build/
```

Programmes :

| Programme | Rôle |
|---|---|
| `build/check_data [dossier] [nbClasses]` | Étape 1 : lecture des 5 descripteurs, vérification de la normalisation |
| `build/experiments [dossier] [--csv]` | Étapes 2 à 4 : k-means, protocoles, courbes précision/rappel, 6/12/18 classes. `--csv` écrit les résultats dans `results/` |
| `build/knn_study [dossier] [--csv]` | Partie A : choix de k et de la distance du k-NN (2a), vote avec les meilleurs réglages (2c), taux de reconnaissance et F-mesure (3b), effet du protocole sur 6 et 18 classes (4a). `--csv` écrit les résultats dans `results/` (sortie complète : `results/knn_study_sortie.txt`) |
| `build/svm_study [dossier] [--csv]` | Étape 2d (facultative) : SVM à noyau RBF (libsvm). Grille de C et gamma sur 6 classes en LOO, puis comparaison SVM / 1-NN / vote sur 6, 12 et 18 classes en 4-fold, avec C et gamma choisis par validation imbriquée. Environ 30 s. `--csv` écrit `results/svm_*.csv` (sortie complète : `results/svm_study_sortie.txt`) |

Graphiques de la partie A (Python, avec `pandas` et `matplotlib`) :

```bash
build/knn_study --csv            # produit les CSV dans results/
python scripts/plot_partie_a.py  # écrit results/partie_a_*.png
```

| Image | Contenu |
|---|---|
| `partie_a_effet_k.png` | Taux de reconnaissance du k-NN selon k (2a) |
| `partie_a_distances.png` | Comparaison des distances L1, L2, L3 (2a) |
| `partie_a_k_selon_protocole.png` | Effet de k selon le protocole de test (4a) |
| `partie_a_protocoles_18.png` | Effet du protocole sur 18 classes, avec la dispersion entre plis (4a) |

Graphique du SVM :

```bash
build/svm_study --csv            # produit results/svm_grille_6.csv et svm_vs_knn.csv
python scripts/plot_svm.py       # écrit results/svm_etape_2d.png (grille C x gamma)
```

Figures complémentaires du rapport (projection ACP des 5 descripteurs, matrice de
confusion du vote sur 18 classes) :

```bash
python scripts/plot_acp_confusion.py   # écrit results/acp_descripteurs.png et cm_vote_18.png
```

## Données

La base n'est pas versionnée. Télécharger les signatures depuis
http://helios2.mi.parisdescartes.fr/~lwendlin/RF2026/PROJET/ et les extraire
pour obtenir `data/=SharvitB2/=Signatures/` (sous-dossiers `=ART`, `=GFD`,
`=SA`, `=Yang`, `=Zernike7`).

## Organisation du dépôt

```
include/rf/            En-têtes (.h) : ce que chaque module propose
  core/                Sample, Dataset : structures de base, sans dépendance
  io/                  DescriptorLoader : lecture des fichiers de signatures
  preprocessing/       Normalizer : aucune, min-max, z-score
  distance/            DistanceMetric : L1, L2, Lp (Minkowski)
  protocol/            Splitter : Leave-One-Out, k-fold stratifié
  classification/      KnnClassifier (k-NN), MajorityVote (règle de vote),
                       SvmClassifier (SVM, enveloppe de libsvm)
  clustering/          KMeans (k-means, k-means++)
  evaluation/          ConfusionMatrix, ClusteringEvaluation, PrecisionRecall
  experiment/          Évaluations complètes : k-NN et vote selon un protocole,
                       résultats pli par pli (ProtocolStudy), SVM avec
                       validation imbriquée (SvmExperiment)
src/                   Implémentations (.cpp), même arborescence que include/rf/
apps/                  Programmes (un fichier = un exécutable)
tests/                 Tests (un fichier = un exécutable, lancés par `make test`)
scripts/               Scripts Python des graphiques
rapport/               Rapport LaTeX (main.tex, sections/, figures/) et rapport.pdf
results/               Résultats des expériences (CSV, graphiques)
third_party/libsvm/    libsvm 3.37 (C.-C. Chang et C.-J. Lin), licence BSD dans
                       COPYRIGHT ; code externe, non modifié
docs/                  Cours, énoncé, organisation (PDF non versionnés)
data/                  Base SharvitB2 (non versionnée)
build/                 Fichiers compilés (non versionnés)
```

Ajouter un fichier `.cpp` dans un sous-dossier de `src/`, dans `apps/` ou dans
`tests/` suffit : le Makefile le trouve tout seul.

## Principes de conception

- **Un module = une responsabilité.** Les dépendances vont dans un seul sens :
  `core` ← `io`, `preprocessing`, `distance` ← `protocol`, `classification`,
  `clustering`, `evaluation` ← `experiment` ← `apps`.
- **Strategy.** Ce qu'on compare dans les expériences est une interface avec
  plusieurs implémentations interchangeables : `Normalizer` (aucune, min-max,
  z-score), `DistanceMetric` (L1, L2, Lp) et `Splitter` (Leave-One-Out, k-fold).
  Le k-NN reçoit une distance, les évaluations reçoivent un protocole : ajouter
  une variante revient à écrire une classe, sans modifier le code qui l'utilise
  (principe ouvert/fermé).
- **Factory.** `makeNormalizer(type)` et `makeDistance(p)` créent la bonne
  implémentation à partir d'un paramètre.
- **Registre.** Les descripteurs sont déclarés en un seul endroit
  (`knownDescriptors()`).
- **Pas de fuite d'information.** Une normalisation s'apprend (`fit`) sur
  l'ensemble d'apprentissage seulement, puis s'applique (`transform`) à
  l'apprentissage et au test (`prepareFold`).
- **Code externe isolé.** libsvm n'est inclus que par `SvmClassifier.cpp`
  (idiome pimpl) : le reste du projet ne voit qu'un classifieur avec `fit` et
  `predict`, comme le k-NN.
- Noms de code en anglais, commentaires en français. Tout est dans l'espace de
  noms `rf`.

## Limite connue : reproductibilité du k-means

Le k-means tire ses centres de départ au hasard, avec une graine fixe (42). Mais
`std::uniform_int_distribution` et `std::uniform_real_distribution` ne sont pas
calculées de la même façon par toutes les bibliothèques C++ (libstdc++ sous
Linux/MinGW, libc++ sous macOS) : avec la même graine, les résultats du k-means
peuvent différer d'une machine à l'autre. Les k-NN et le vote, eux, sont
déterministes.
