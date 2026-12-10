# Projet RF : reconnaissance de formes sur SharvitB2

Projet de M1 VMI (Reconnaissance des Formes). Le but est de comparer cinq
descripteurs de formes (ART, GFD, SA, YNG, ZRK) avec plusieurs méthodes de
classification (k-NN, k-means, vote majoritaire et SVM) sur la base SharvitB2,
qui contient 18 classes de 12 images chacune.

## Compiler et lancer

Il faut `g++` (C++17) et `make`. Sous Windows, on utilise `mingw32-make`, qui
est fourni avec MinGW ou WinLibs.

```bash
make          # compile les programmes de apps/ dans build/
make run      # compile puis lance les expériences
make test     # compile et lance les tests
make rapport  # compile le rapport LaTeX dans rapport/rapport.pdf (il faut latexmk)
make clean    # supprime build/
```

Les programmes :

| Programme | Rôle |
|---|---|
| `build/check_data [dossier] [nbClasses]` | Étape 1 : lit les 5 descripteurs et vérifie la normalisation |
| `build/experiments [dossier] [--csv]` | Étapes 2 à 4 : k-means, protocoles, courbes précision/rappel, passage à 6, 12 et 18 classes. Avec `--csv`, les résultats sont aussi écrits dans `results/` |
| `build/knn_study [dossier] [--csv]` | Partie A : choix de k et de la distance du k-NN (2a), vote avec les meilleurs réglages (2c), taux de reconnaissance et F-mesure (3b), effet du protocole sur 6 et 18 classes (4a). Avec `--csv`, les résultats sont aussi écrits dans `results/`. La sortie complète est dans `results/knn_study_sortie.txt` |
| `build/svm_study [dossier] [--csv]` | Étape 2d (facultative) : SVM à noyau RBF avec libsvm. On cherche C et gamma sur une grille (6 classes, LOO), puis on compare le SVM au 1-NN et au vote sur 6, 12 et 18 classes en 4-fold, avec C et gamma choisis par validation imbriquée. Le programme met environ 30 s. Avec `--csv`, il écrit `results/svm_*.csv`. La sortie complète est dans `results/svm_study_sortie.txt` |

Les graphiques sont faits en Python, avec `pandas` et `matplotlib`. Pour la partie A :

```bash
build/knn_study --csv            # produit les CSV dans results/
python scripts/plot_partie_a.py  # écrit results/partie_a_*.png
```

| Image | Contenu |
|---|---|
| `partie_a_effet_k.png` | Taux de reconnaissance du k-NN selon k (2a) |
| `partie_a_distances.png` | Comparaison des distances L1, L2 et L3 (2a) |
| `partie_a_k_selon_protocole.png` | Effet de k selon le protocole de test (4a) |
| `partie_a_protocoles_18.png` | Effet du protocole sur 18 classes, avec l'écart entre les plis (4a) |

Pour le SVM :

```bash
build/svm_study --csv            # produit results/svm_grille_6.csv et svm_vs_knn.csv
python scripts/plot_svm.py       # écrit results/svm_etape_2d.png (grille de C et gamma)
```

Pour les deux autres figures du rapport (projection ACP des 5 descripteurs et
matrice de confusion du vote sur 18 classes) :

```bash
python scripts/plot_acp_confusion.py   # écrit results/acp_descripteurs.png et cm_vote_18.png
```

## Données

La base n'est pas dans le dépôt. Il faut télécharger les signatures sur
http://helios2.mi.parisdescartes.fr/~lwendlin/RF2026/PROJET/ puis les extraire
pour avoir `data/=SharvitB2/=Signatures/` (sous-dossiers `=ART`, `=GFD`,
`=SA`, `=Yang`, `=Zernike7`).

## Organisation du dépôt

```
include/rf/            En-têtes (.h) : ce que propose chaque module
  core/                Sample, Dataset : les structures de base
  io/                  DescriptorLoader : lecture des fichiers de signatures
  preprocessing/       Normalizer : aucune, min-max, z-score
  distance/            DistanceMetric : L1, L2, Lp (Minkowski)
  protocol/            Splitter : Leave-One-Out, k-fold stratifié
  classification/      KnnClassifier (k-NN), MajorityVote (règle de vote),
                       SvmClassifier (SVM, qui utilise libsvm)
  clustering/          KMeans (k-means, k-means++)
  evaluation/          ConfusionMatrix, ClusteringEvaluation, PrecisionRecall
  experiment/          Évaluations : k-NN et vote selon un protocole,
                       résultats pli par pli (ProtocolStudy), SVM avec
                       validation imbriquée (SvmExperiment)
src/                   Implémentations (.cpp), même arborescence que include/rf/
apps/                  Programmes (un fichier par exécutable)
tests/                 Tests (un fichier par exécutable, lancés par `make test`)
scripts/               Scripts Python des graphiques
rapport/               Rapport LaTeX (main.tex, sections/, figures/) et rapport.pdf
results/               Résultats des expériences (CSV, graphiques)
third_party/libsvm/    libsvm 3.37 de C.-C. Chang et C.-J. Lin (licence BSD dans
                       COPYRIGHT). Code externe, non modifié
docs/                  Cours, énoncé, organisation (PDF, pas dans le dépôt)
data/                  Base SharvitB2 (pas dans le dépôt)
build/                 Fichiers compilés (pas dans le dépôt)
```

Pour ajouter un fichier `.cpp` dans `src/`, `apps/` ou `tests/`, il suffit de
le créer : le Makefile le trouve tout seul.

## Choix de conception

- **Chaque module a un seul rôle.** Les modules de base (`core`, puis `io`,
  `preprocessing` et `distance`) ne dépendent de rien d'autre. Les classifieurs
  et l'évaluation s'appuient sur eux, `experiment` assemble le tout, et les
  programmes de `apps/` utilisent `experiment`.
- **Des objets interchangeables.** Ce qu'on compare dans les expériences a une
  interface commune avec plusieurs versions : `Normalizer` (aucune, min-max,
  z-score), `DistanceMetric` (L1, L2, Lp) et `Splitter` (Leave-One-Out, k-fold).
  Par exemple, le k-NN reçoit une distance sans savoir laquelle. Pour ajouter
  une variante, on écrit une nouvelle classe sans toucher au code qui l'utilise
  (c'est le patron Stratégie).
- **Des fonctions de création.** `makeNormalizer(type)` et `makeDistance(p)`
  créent le bon objet à partir d'un paramètre.
- **Une seule liste de descripteurs**, dans `knownDescriptors()`.
- **Pas de fuite d'information.** Une normalisation est apprise (`fit`) sur
  l'apprentissage seulement, puis appliquée (`transform`) à l'apprentissage et
  au test. C'est le rôle de `prepareFold`.
- **libsvm est isolée.** Elle n'est incluse que dans `SvmClassifier.cpp`. Le
  reste du projet voit seulement un classifieur avec `fit` et `predict`, comme
  le k-NN.
- Les noms dans le code sont en anglais et les commentaires en français. Tout
  est dans l'espace de noms `rf`.

## Limite connue : reproductibilité du k-means

Le k-means tire ses centres de départ au hasard, avec une graine fixe (42).
Mais `std::uniform_int_distribution` et `std::uniform_real_distribution` ne
donnent pas les mêmes tirages selon la bibliothèque C++ utilisée (libstdc++
sous Linux et MinGW, libc++ sous macOS). Avec la même graine, les résultats du
k-means peuvent donc changer un peu d'une machine à l'autre. Le k-NN, le vote
et le SVM, eux, donnent toujours le même résultat.
