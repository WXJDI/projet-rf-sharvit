// ProtocolStudy.cpp - Effet du protocole de test, pli par pli
#include "rf/experiment/ProtocolStudy.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace rf {

FixedFolds::FixedFolds(std::vector<Fold> folds, std::string name)
    : folds_(std::move(folds)), name_(std::move(name)) {}

std::vector<Fold> FixedFolds::split(const std::vector<Sample>&) const { return folds_; }

double ProtocolResult::meanFoldRate() const {
    if (foldRates.empty()) return 0.0;
    return std::accumulate(foldRates.begin(), foldRates.end(), 0.0) / foldRates.size();
}

double ProtocolResult::stdFoldRate() const {
    if (foldRates.size() < 2) return 0.0;
    const double mean = meanFoldRate();
    double sum = 0.0;
    for (double r : foldRates) sum += (r - mean) * (r - mean);
    return std::sqrt(sum / foldRates.size());  // ecart-type de la population des plis
}

double ProtocolResult::minFoldRate() const {
    return foldRates.empty() ? 0.0 : *std::min_element(foldRates.begin(), foldRates.end());
}

double ProtocolResult::maxFoldRate() const {
    return foldRates.empty() ? 0.0 : *std::max_element(foldRates.begin(), foldRates.end());
}

// Evalue les plis un par un pour garder le taux de chacun, puis additionne
// toutes les matrices pour avoir le resultat global du protocole.
template <typename EvaluateOneFold>
static ProtocolResult runPerFold(const std::vector<Sample>& reference, int classCount,
                                 const Splitter& splitter, EvaluateOneFold evaluate) {
    ProtocolResult result{splitter.name(), ConfusionMatrix(classCount), {}, 0, 0};
    const std::vector<Fold> folds = splitter.split(reference);
    // Tailles d'apprentissage et de test du premier pli (pour l'affichage)
    if (!folds.empty()) {
        result.trainSize = folds.front().train.size();
        result.testSize = folds.front().test.size();
    }
    for (const Fold& fold : folds) {
        // FixedFolds ne contient que ce pli, donc evaluate ne travaille que sur lui
        const ConfusionMatrix foldMatrix = evaluate(FixedFolds({fold}, splitter.name()));
        result.foldRates.push_back(foldMatrix.recognitionRate());
        // On ajoute la matrice du pli a la matrice cumulee
        for (int a = 1; a <= classCount; ++a)
            for (int p = 1; p <= classCount; ++p)
                for (int n = 0; n < foldMatrix.at(a, p); ++n) result.confusion.add(a, p);
    }
    return result;
}

ProtocolResult knnProtocolResult(const Dataset& dataset, int classCount, const KnnConfig& config,
                                 const Splitter& splitter) {
    return runPerFold(dataset.samples, classCount, splitter, [&](const Splitter& one) {
        return evaluateKnn(dataset, classCount, config, one);
    });
}

ProtocolResult voteProtocolResult(const std::vector<Dataset>& datasets, int classCount,
                                  const VoteConfig& config, const Splitter& splitter) {
    return runPerFold(datasets.at(0).samples, classCount, splitter, [&](const Splitter& one) {
        return evaluateVote(datasets, classCount, config, one).confusion;
    });
}

}  // namespace rf
