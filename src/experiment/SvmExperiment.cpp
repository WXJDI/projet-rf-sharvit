// SvmExperiment.cpp - Evaluation du SVM (reglage fixe ou validation imbriquee)
#include "rf/experiment/SvmExperiment.h"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace rf {

// C va de 2^-1 a 2^11 et gamma de 2^-9 a 2^3, en multipliant par 4 a chaque pas
// (7 valeurs pour chacun, donc 49 reglages)
SvmGrid defaultSvmGrid() {
    SvmGrid grid;
    for (int e = -1; e <= 11; e += 2) grid.C.push_back(std::ldexp(1.0, e));
    for (int e = -9; e <= 3; e += 2) grid.gamma.push_back(std::ldexp(1.0, e));
    return grid;
}

// Meme principe que evaluateKnn, avec un SVM entraine sur chaque pli
ConfusionMatrix evaluateSvm(const Dataset& dataset, int classCount, const SvmConfig& config,
                            const Splitter& splitter) {
    ConfusionMatrix confusion(classCount);
    for (const Fold& fold : splitter.split(dataset.samples)) {
        const FoldData data = prepareFold(dataset.samples, fold, config.normalization);
        SvmClassifier svm(config.params);
        svm.fit(data.train);
        for (const Sample& query : data.test) confusion.add(query.label, svm.predict(query.features));
    }
    return confusion;
}

SvmParams selectSvmParams(const std::vector<Sample>& training, int classCount,
                          NormalizationType normalization, const SvmGrid& grid, int innerFolds) {
    if (grid.C.empty() || grid.gamma.empty())
        throw std::invalid_argument("selectSvmParams : grille vide");
    const Dataset inner{"apprentissage", 0, training};
    const StratifiedKFold splitter(innerFolds);

    SvmParams best;
    double bestRate = -1.0;
    // On essaie toute la grille et on garde le meilleur taux en validation croisee
    for (double C : grid.C) {
        for (double gamma : grid.gamma) {
            const SvmConfig config{SvmParams{SvmKernel::Rbf, C, gamma}, normalization};
            const double rate = evaluateSvm(inner, classCount, config, splitter).recognitionRate();
            if (rate > bestRate + 1e-12) {  // strictement meilleur : a egalite on garde le plus petit
                bestRate = rate;
                best = config.params;
            }
        }
    }
    return best;
}

NestedSvmResult evaluateSvmNested(const Dataset& dataset, int classCount,
                                  NormalizationType normalization, const SvmGrid& grid,
                                  const Splitter& outer, int innerFolds) {
    NestedSvmResult result{ConfusionMatrix(classCount), {}};
    for (const Fold& fold : outer.split(dataset.samples)) {
        // 1. Choix du reglage sur l'apprentissage brut (chaque pli interne refait sa normalisation)
        const FoldData raw = prepareFold(dataset.samples, fold, NormalizationType::None);
        const SvmParams params = selectSvmParams(raw.train, classCount, normalization, grid, innerFolds);
        result.chosen.push_back(params);

        // 2. Apprentissage sur tout l'apprentissage du pli, test sur les formes mises de cote
        const FoldData data = prepareFold(dataset.samples, fold, normalization);
        SvmClassifier svm(params);
        svm.fit(data.train);
        for (const Sample& query : data.test) result.confusion.add(query.label, svm.predict(query.features));
    }
    return result;
}

}  // namespace rf
