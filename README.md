# Projet RF – Reconnaissance de formes sur SharvitB2

Projet de M1 (Reconnaissance des Formes) : comparer cinq descripteurs de formes
(ART, GFD, SA, YNG, ZRK) associés à des classifieurs (k-NN, k-means, vote
majoritaire) sur la base SharvitB2 (18 classes × 12 images).

## Compiler et lancer

Prérequis : `g++` (C++17) et `make`. Sous Windows, utiliser `mingw32-make`
(fourni avec MinGW/WinLibs), avec Git installé.

```bash
make          # compile -> build/rf
make run      # compile puis lance sur les 6 premières classes
make test     # compile et lance les tests
make clean    # supprime build/
```

Options du programme : `build/rf [dossier_Signatures] [nbClasses]`, par exemple
`build/rf data/=SharvitB2/=Signatures 18`.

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
  preprocessing/       Normalizer : min-max, z-score
  distance/            DistanceMetric : L1, L2, Lp (Minkowski)
  classification/      (à venir) k-NN, vote majoritaire          — partie A
  clustering/          (à venir) k-means                          — partie B
  evaluation/          (à venir) matrice de confusion, métriques, précision/rappel
  protocol/            (à venir) découpages apprentissage/test
src/                   Implémentations (.cpp), même arborescence que include/rf/
apps/main.cpp          Programme principal (expériences)
tests/                 Tests (un exécutable par fichier, lancés par `make test`)
docs/                  Cours, énoncé, organisation (PDF non versionnés)
data/                  Base SharvitB2 (non versionnée)
build/                 Fichiers compilés (non versionnés)
```

Ajouter un fichier `.cpp` dans un sous-dossier de `src/` ou dans `tests/` suffit :
le Makefile le trouve tout seul.

## Principes de conception

- **Un module = une responsabilité.** Lire les fichiers, normaliser, mesurer
  une distance, classer, évaluer sont séparés. Les dépendances vont dans un seul
  sens : `core` ← `io`, `preprocessing`, `distance` ← classifieurs ← `apps`.
- **Strategy.** Les éléments à comparer dans les expériences sont des
  interfaces avec plusieurs implémentations interchangeables : `Normalizer`
  (aucune, min-max, z-score) et `DistanceMetric` (L1, L2, Lp). Viendront ensuite
  `Classifier` et le découpage apprentissage/test. Ajouter une variante revient
  à écrire une classe, sans modifier le code qui l'utilise (principe ouvert/fermé).
- **Factory.** `makeNormalizer(type)` et `makeDistance(p)` créent la bonne
  implémentation à partir d'un paramètre, utile pour boucler sur les
  configurations d'une expérience.
- **Registre.** Les descripteurs sont déclarés en un seul endroit
  (`knownDescriptors()`).
- **Pas de fuite d'information.** Une normalisation s'apprend (`fit`) sur
  l'ensemble d'apprentissage seulement, puis s'applique (`transform`) à
  l'apprentissage et au test.
- Noms de code en anglais, commentaires en français. Tout est dans l'espace de
  noms `rf`.
