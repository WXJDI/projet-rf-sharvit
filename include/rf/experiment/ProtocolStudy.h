// ProtocolStudy.h - Effet du protocole de test, pli par pli (etape 4a)
//
// evaluateKnn / evaluateVote cumulent tous les plis dans une seule matrice
// de confusion. Pour analyser un protocole, on veut aussi savoir comment le taux
// varie d'un pli a l'autre (stabilite de l'estimation). Ce module evalue chaque
// pli separement, en reutilisant les memes fonctions grace a un Splitter qui
// renvoie un seul pli (FixedFolds).
#ifndef RF_EXPERIMENT_PROTOCOL_STUDY_H
#define RF_EXPERIMENT_PROTOCOL_STUDY_H

#include "rf/core/Sample.h"
#include "rf/evaluation/ConfusionMatrix.h"
#include "rf/experiment/KnnExperiment.h"
#include "rf/experiment/VoteExperiment.h"
#include "rf/protocol/Splitter.h"

#include <string>
#include <vector>

namespace rf {

// Splitter qui renvoie des plis deja calcules (adaptateur : permet d'evaluer un seul pli)
class FixedFolds : public Splitter {
public:
    FixedFolds(std::vector<Fold> folds, std::string name);
    std::vector<Fold> split(const std::vector<Sample>& samples) const override;
    std::string name() const override { return name_; }

private:
    std::vector<Fold> folds_;
    std::string name_;
};

// Resultat d'un protocole : matrice cumulee + taux de chaque pli
struct ProtocolResult {
    std::string protocol;              // "LOO", "4-fold"...
    ConfusionMatrix confusion;         // tous les plis cumules
    std::vector<double> foldRates;     // taux de reconnaissance de chaque pli
    std::size_t trainSize = 0;         // taille de l'apprentissage (1er pli)
    std::size_t testSize = 0;          // taille du test (1er pli)

    double meanFoldRate() const;       // moyenne des taux par pli
    double stdFoldRate() const;        // ecart-type des taux par pli (0 si un seul pli)
    double minFoldRate() const;
    double maxFoldRate() const;
};

ProtocolResult knnProtocolResult(const Dataset& dataset, int classCount, const KnnConfig& config,
                                 const Splitter& splitter);

ProtocolResult voteProtocolResult(const std::vector<Dataset>& datasets, int classCount,
                                  const VoteConfig& config, const Splitter& splitter);

}  // namespace rf

#endif
