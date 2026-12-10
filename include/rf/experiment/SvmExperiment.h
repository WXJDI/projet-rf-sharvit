// SvmExperiment.h - Evaluation du SVM selon un protocole de test (etape 2d)
//
// Deux facons d'evaluer :
//   - evaluateSvm : reglage (C, gamma) fixe, comme pour le k-NN ;
//   - evaluateSvmNested : validation imbriquee. Pour chaque pli "externe", le
//     reglage est choisi par une validation croisee "interne" sur les donnees
//     d'apprentissage seulement, puis le SVM est entraine et teste. Les formes de
//     test n'ont jamais servi a choisir le reglage : l'estimation n'est pas biaisee.
#ifndef RF_EXPERIMENT_SVM_EXPERIMENT_H
#define RF_EXPERIMENT_SVM_EXPERIMENT_H

#include "rf/classification/SvmClassifier.h"
#include "rf/core/Sample.h"
#include "rf/evaluation/ConfusionMatrix.h"
#include "rf/preprocessing/Normalizer.h"
#include "rf/protocol/Splitter.h"

#include <vector>

namespace rf {

struct SvmConfig {
    SvmParams params;
    NormalizationType normalization = NormalizationType::MinMax;  // le SVM RBF a besoin d'echelles comparables
};

// Grille de recherche du noyau RBF (puissances de 2, comme le conseille le guide de libsvm)
struct SvmGrid {
    std::vector<double> C;
    std::vector<double> gamma;
};
SvmGrid defaultSvmGrid();  // C = 2^-1 ... 2^11, gamma = 2^-9 ... 2^3 (pas de 2^2)

ConfusionMatrix evaluateSvm(const Dataset& dataset, int classCount, const SvmConfig& config,
                            const Splitter& splitter);

// Choisit (C, gamma) par validation croisee stratifiee en innerFolds plis sur
// `training`. A taux egal, garde le plus petit C puis le plus petit gamma
// (le modele le plus "lisse").
SvmParams selectSvmParams(const std::vector<Sample>& training, int classCount,
                          NormalizationType normalization, const SvmGrid& grid, int innerFolds);

struct NestedSvmResult {
    ConfusionMatrix confusion;
    std::vector<SvmParams> chosen;  // reglage retenu pour chaque pli externe
};

NestedSvmResult evaluateSvmNested(const Dataset& dataset, int classCount,
                                  NormalizationType normalization, const SvmGrid& grid,
                                  const Splitter& outer, int innerFolds = 3);

}  // namespace rf

#endif
