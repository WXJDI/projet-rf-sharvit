// VoteExperiment.cpp - Evaluation du vote majoritaire multi-descripteurs
#include "rf/experiment/VoteExperiment.h"

#include "rf/classification/KnnClassifier.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace rf {

VoteConfig uniformVoteConfig(int k, double p, NormalizationType normalization) {
    return VoteConfig{std::vector<KnnConfig>(5, KnnConfig{k, p, normalization}),
                      TieBreak::ConfidenceScore};
}

// ART et GFD restent bruts, les trois autres passent en min-max (voir le .h)
VoteConfig adaptedVoteConfig(int k, double p) {
    using N = NormalizationType;
    return VoteConfig{{{k, p, N::None},     // ART
                       {k, p, N::None},     // GFD
                       {k, p, N::MinMax},   // SA
                       {k, p, N::MinMax},   // YNG
                       {k, p, N::MinMax}},  // ZRK
                      TieBreak::ConfidenceScore};
}

// Les descripteurs doivent decrire les memes formes, dans le meme ordre
static void checkAligned(const std::vector<Dataset>& datasets, const VoteConfig& config) {
    if (datasets.empty()) throw std::invalid_argument("Vote : aucun descripteur");
    if (config.members.size() != datasets.size())
        throw std::invalid_argument("VoteConfig doit contenir un reglage par descripteur");
    const size_t N = datasets[0].samples.size();
    for (const auto& ds : datasets) {
        if (ds.samples.size() != N)
            throw std::invalid_argument("Vote : les datasets n'ont pas le meme nombre d'echantillons");
        for (size_t i = 0; i < N; ++i)
            if (ds.samples[i].label != datasets[0].samples[i].label ||
                ds.samples[i].index != datasets[0].samples[i].index)
                throw std::invalid_argument("Vote : echantillons desalignes entre descripteurs");
    }
}

VoteEvaluation evaluateVote(const std::vector<Dataset>& datasets, int classCount,
                            const VoteConfig& config, const Splitter& splitter) {
    checkAligned(datasets, config);
    const size_t M = datasets.size();
    const std::vector<Sample>& reference = datasets[0].samples;
    VoteEvaluation result{ConfusionMatrix(classCount), 0, 0};

    for (const Fold& fold : splitter.split(reference)) {
        // predictions[t][m] : prediction du descripteur m pour le t-ieme echantillon de test
        std::vector<std::vector<KnnPrediction>> predictions(fold.test.size(),
                                                            std::vector<KnnPrediction>(M));
        // Chaque descripteur a son propre k-NN, avec sa propre normalisation
        for (size_t m = 0; m < M; ++m) {
            const KnnConfig& member = config.members[m];
            FoldData data = prepareFold(datasets[m].samples, fold, member.normalization);
            KnnClassifier knn(member.k, makeDistance(member.p));
            knn.fit(std::move(data.train), classCount);
            for (size_t t = 0; t < data.test.size(); ++t)
                predictions[t][m] = knn.predict(data.test[t].features);
        }

        // Pour chaque forme de test, on fait voter les descripteurs
        for (size_t t = 0; t < fold.test.size(); ++t) {
            const VoteDecision decision = majorityVote(predictions[t], classCount, config.tieBreak);
            if (decision.tie) result.ties++;
            if (decision.unanimous) result.unanimous++;
            result.confusion.add(reference[fold.test[t]].label, decision.label);
        }
    }
    return result;
}

PrecisionRecallResult evaluateVotePrecisionRecall(const std::vector<Dataset>& datasets,
                                                  const VoteConfig& config, RankFusion fusion,
                                                  int K, int samplesPerClass) {
    checkAligned(datasets, config);
    const std::vector<Sample>& reference = datasets[0].samples;
    const int N = static_cast<int>(reference.size());
    const int candidateCount = N - 1;
    if (candidateCount < K)
        throw std::invalid_argument("evaluateVotePrecisionRecall : pas assez de candidats pour K");

    std::vector<int> queryLabels;
    std::vector<std::vector<int>> candidates;
    std::vector<int> relevantCounts;

    for (const Fold& fold : LeaveOneOut().split(reference)) {
        // Pour chaque candidat (position c dans l'apprentissage), on cumule sur les descripteurs :
        // nombre de top-K, somme des rangs, somme des distances normalisees
        std::vector<int> topKVotes(candidateCount, 0);
        std::vector<int> rankSum(candidateCount, 0);
        std::vector<double> normDistSum(candidateCount, 0.0);
        std::vector<int> candidateLabel(candidateCount, 0);
        for (int c = 0; c < candidateCount; ++c) candidateLabel[c] = reference[fold.train[c]].label;

        for (size_t m = 0; m < datasets.size(); ++m) {
            const KnnConfig& member = config.members[m];
            FoldData data = prepareFold(datasets[m].samples, fold, member.normalization);
            KnnClassifier knn(1, makeDistance(member.p));
            const FeatureVector query = data.test.front().features;
            knn.fit(std::move(data.train), 1);

            const std::vector<Neighbor> neighbors = knn.rankNeighbors(query);
            // Distances ramenees entre 0 et 1, pour pouvoir les additionner
            // d'un descripteur a l'autre (fusion CombSUM)
            const double dMin = neighbors.front().distance;
            const double dMax = neighbors.back().distance;
            const double span = (dMax - dMin > 1e-12) ? (dMax - dMin) : 1.0;

            for (int r = 0; r < candidateCount; ++r) {
                const int c = neighbors[r].position;
                if (r < K) topKVotes[c]++;
                rankSum[c] += r;
                normDistSum[c] += (neighbors[r].distance - dMin) / span;
            }
        }

        // On trie les candidats selon la regle de fusion choisie
        std::vector<int> order(candidateCount);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (fusion == RankFusion::VoteTopK) {
                if (topKVotes[a] != topKVotes[b]) return topKVotes[a] > topKVotes[b];
                if (rankSum[a] != rankSum[b]) return rankSum[a] < rankSum[b];
                return normDistSum[a] < normDistSum[b];
            }
            if (fusion == RankFusion::Borda) {
                if (rankSum[a] != rankSum[b]) return rankSum[a] < rankSum[b];
                return normDistSum[a] < normDistSum[b];
            }
            return normDistSum[a] < normDistSum[b];
        });

        // Classes des K premiers candidats apres la fusion
        std::vector<int> topK;
        topK.reserve(K);
        for (int r = 0; r < K; ++r) topK.push_back(candidateLabel[order[r]]);

        queryLabels.push_back(reference[fold.test.front()].label);
        candidates.push_back(std::move(topK));
        relevantCounts.push_back(samplesPerClass - 1);
    }
    return computePrecisionRecall(queryLabels, candidates, relevantCounts, K);
}

}  // namespace rf
