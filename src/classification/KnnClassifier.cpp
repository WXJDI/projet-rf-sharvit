// KnnClassifier.cpp - Classifieur des k plus proches voisins
#include "rf/classification/KnnClassifier.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace rf {

KnnClassifier::KnnClassifier(int k, std::shared_ptr<const DistanceMetric> distance)
    : k_(k), distance_(std::move(distance)) {
    if (k_ <= 0) throw std::invalid_argument("KnnClassifier : k doit etre >= 1");
    if (!distance_) throw std::invalid_argument("KnnClassifier : distance manquante");
}

// Le k-NN n'a rien a calculer pendant l'apprentissage : il garde juste les exemples
void KnnClassifier::fit(std::vector<Sample> training, int classCount) {
    if (classCount <= 0) throw std::invalid_argument("KnnClassifier::fit : classCount <= 0");
    training_ = std::move(training);
    classCount_ = classCount;
}

std::vector<Neighbor> KnnClassifier::rankNeighbors(const FeatureVector& query) const {
    // Distance entre la requete et chaque exemple d'apprentissage
    std::vector<Neighbor> neighbors;
    neighbors.reserve(training_.size());
    for (size_t i = 0; i < training_.size(); ++i)
        neighbors.push_back({distance_->compute(query, training_[i].features),
                             training_[i].label, static_cast<int>(i)});
    // stable_sort : a distance egale, l'ordre d'origine est garde (resultats reproductibles)
    std::stable_sort(neighbors.begin(), neighbors.end(),
                     [](const Neighbor& a, const Neighbor& b) { return a.distance < b.distance; });
    return neighbors;
}

KnnPrediction KnnClassifier::predict(const FeatureVector& query) const {
    if (training_.empty()) throw std::invalid_argument("KnnClassifier::predict : base d'apprentissage vide");
    if (k_ > static_cast<int>(training_.size()))
        throw std::invalid_argument("KnnClassifier::predict : k superieur au nombre d'exemples");

    const std::vector<Neighbor> neighbors = rankNeighbors(query);

    // Votes des k plus proches voisins (classes numerotees de 1 a classCount)
    std::vector<int> votes(classCount_ + 1, 0);
    std::vector<double> sumDist(classCount_ + 1, 0.0);
    std::vector<double> minDist(classCount_ + 1, std::numeric_limits<double>::infinity());
    for (int i = 0; i < k_; ++i) {
        const int c = neighbors[i].label;
        if (c < 1 || c > classCount_)
            throw std::out_of_range("KnnClassifier::predict : classe de voisin hors bornes");
        votes[c]++;
        sumDist[c] += neighbors[i].distance;
        minDist[c] = std::min(minDist[c], neighbors[i].distance);
    }

    // On garde la classe qui a le plus de voix
    int best = 1;
    for (int c = 2; c <= classCount_; ++c) {
        if (votes[c] > votes[best]) {
            best = c;
        } else if (votes[c] == votes[best] && votes[c] > 0) {
            // Egalite de voix : la classe dont les voisins sont les plus proches
            // (plus petite somme des distances) l'emporte
            if (sumDist[c] < sumDist[best]) best = c;
        }
    }

    // La confiance est la part des k voisins qui ont vote pour la classe gagnante
    KnnPrediction prediction;
    prediction.label = best;
    prediction.confidence = static_cast<double>(votes[best]) / static_cast<double>(k_);
    prediction.minDistance = minDist[best];
    return prediction;
}

}  // namespace rf
