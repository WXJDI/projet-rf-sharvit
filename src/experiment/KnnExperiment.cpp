// KnnExperiment.cpp - Evaluation du k-NN selon un protocole de test
#include "rf/experiment/KnnExperiment.h"

#include "rf/classification/KnnClassifier.h"

#include <memory>

namespace rf {

// Pour chaque pli : on normalise, on donne l'apprentissage au k-NN, puis on
// classe chaque forme de test et on note le resultat dans la matrice.
ConfusionMatrix evaluateKnn(const Dataset& dataset, int classCount, const KnnConfig& config,
                            const Splitter& splitter) {
    ConfusionMatrix confusion(classCount);
    KnnClassifier knn(config.k, makeDistance(config.p));

    for (const Fold& fold : splitter.split(dataset.samples)) {
        FoldData data = prepareFold(dataset.samples, fold, config.normalization);
        knn.fit(std::move(data.train), classCount);
        for (const Sample& query : data.test)
            confusion.add(query.label, knn.predict(query.features).label);
    }
    return confusion;
}

PrecisionRecallResult evaluateKnnPrecisionRecall(const Dataset& dataset, const KnnConfig& config,
                                                 int K, int samplesPerClass) {
    const size_t N = dataset.samples.size();
    std::vector<int> queryLabels;
    std::vector<std::vector<int>> candidates;
    std::vector<int> relevantCounts;
    queryLabels.reserve(N);
    candidates.reserve(N);
    relevantCounts.reserve(N);

    // Ici seul le classement des voisins sert : k = 1 est sans effet
    KnnClassifier knn(1, makeDistance(config.p));
    // predict() n'est pas appele ici, le nombre de classes n'a donc pas d'importance
    const int classCountUnused = 1;

    for (const Fold& fold : LeaveOneOut().split(dataset.samples)) {
        FoldData data = prepareFold(dataset.samples, fold, config.normalization);
        knn.fit(std::move(data.train), classCountUnused);
        const Sample& query = data.test.front();

        const std::vector<Neighbor> neighbors = knn.rankNeighbors(query.features);
        // On garde la classe des K premiers voisins
        std::vector<int> topK;
        topK.reserve(K);
        for (int r = 0; r < K; ++r) topK.push_back(neighbors[r].label);

        queryLabels.push_back(query.label);
        candidates.push_back(std::move(topK));
        // En LOO, les autres echantillons pertinents sont samplesPerClass - 1 (11 sur SharvitB2)
        relevantCounts.push_back(samplesPerClass - 1);
    }
    return computePrecisionRecall(queryLabels, candidates, relevantCounts, K);
}

}  // namespace rf
