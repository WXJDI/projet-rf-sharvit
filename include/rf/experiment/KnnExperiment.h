// KnnExperiment.h - Evaluation du k-NN selon un protocole de test (etapes 3, 4)
//
// Assemble les briques : protocole (Splitter) -> normalisation apprise sur
// l'apprentissage -> classifieur k-NN -> matrice de confusion.
#ifndef RF_EXPERIMENT_KNN_EXPERIMENT_H
#define RF_EXPERIMENT_KNN_EXPERIMENT_H

#include "rf/core/Sample.h"
#include "rf/evaluation/ConfusionMatrix.h"
#include "rf/evaluation/PrecisionRecall.h"
#include "rf/preprocessing/Normalizer.h"
#include "rf/protocol/Splitter.h"

namespace rf {

// Les reglages d'un k-NN
struct KnnConfig {
    int k = 1;                                              // nombre de voisins
    double p = 2;                                           // distance Lp (1 = L1, 2 = L2)
    NormalizationType normalization = NormalizationType::None;
};

// Classe chaque echantillon de test de chaque pli et cumule une matrice de confusion
ConfusionMatrix evaluateKnn(const Dataset& dataset, int classCount, const KnnConfig& config,
                            const Splitter& splitter);

// Courbe precision/rappel en mode requete, en Leave-One-Out : chaque echantillon
// interroge les autres, on regarde les K premiers voisins. config.k n'est pas utilise.
PrecisionRecallResult evaluateKnnPrecisionRecall(const Dataset& dataset, const KnnConfig& config,
                                                 int K = 12, int samplesPerClass = 12);

}  // namespace rf

#endif
