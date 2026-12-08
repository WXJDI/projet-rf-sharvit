// knn.cpp - Implementation du classifieur k-NN et de ses protocoles d'evaluation
#include "knn.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

const char* nomDistanceKNN(DistanceKNN d) {
    switch (d) {
        case DistanceKNN::Euclidienne: return "L2";
        case DistanceKNN::Manhattan:   return "L1";
        default:                       return "L3";
    }
}

double distanceKNN(const std::vector<double>& a, const std::vector<double>& b, DistanceKNN d) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("distanceKNN : dimensions incompatibles");
    }
    double s = 0.0;
    if (d == DistanceKNN::Euclidienne) {
        for (size_t j = 0; j < a.size(); ++j) {
            double diff = a[j] - b[j];
            s += diff * diff;
        }
        return std::sqrt(s);
    }
    if (d == DistanceKNN::Manhattan) {
        for (size_t j = 0; j < a.size(); ++j) {
            s += std::abs(a[j] - b[j]);
        }
        return s;
    }
    // Minkowski p=3
    for (size_t j = 0; j < a.size(); ++j) {
        double diff = std::abs(a[j] - b[j]);
        s += diff * diff * diff;
    }
    return std::cbrt(s);
}

std::vector<Voisin> trierVoisins(const std::vector<double>& query,
                                 const std::vector<Sample>& base,
                                 DistanceKNN dist) {
    std::vector<Voisin> voisins;
    voisins.reserve(base.size());
    for (size_t i = 0; i < base.size(); ++i) {
        voisins.push_back({distanceKNN(query, base[i].x, dist), base[i].classe, static_cast<int>(i)});
    }
    std::stable_sort(voisins.begin(), voisins.end(),
                     [](const Voisin& u, const Voisin& v) { return u.dist < v.dist; });
    return voisins;
}

PredictionKNN predireKNN(const std::vector<double>& query,
                         const std::vector<Sample>& base,
                         int k,
                         int nbClasses,
                         DistanceKNN dist) {
    if (base.empty()) throw std::invalid_argument("predireKNN : base d'apprentissage vide");
    if (k <= 0 || k > static_cast<int>(base.size())) {
        throw std::invalid_argument("predireKNN : k hors bornes");
    }
    if (nbClasses <= 0) throw std::invalid_argument("predireKNN : nbClasses <= 0");

    std::vector<Voisin> voisins = trierVoisins(query, base, dist);

    std::vector<int> votes(nbClasses + 1, 0);
    std::vector<double> sumDist(nbClasses + 1, 0.0);
    std::vector<double> minDistCls(nbClasses + 1, std::numeric_limits<double>::infinity());

    for (int i = 0; i < k; ++i) {
        int c = voisins[i].classe;
        if (c < 1 || c > nbClasses) {
            throw std::out_of_range("predireKNN : classe de voisin hors bornes");
        }
        votes[c]++;
        sumDist[c] += voisins[i].dist;
        minDistCls[c] = std::min(minDistCls[c], voisins[i].dist);
    }

    int bestC = 1;
    for (int c = 2; c <= nbClasses; ++c) {
        if (votes[c] > votes[bestC]) {
            bestC = c;
        } else if (votes[c] == votes[bestC] && votes[c] > 0) {
            // En cas d'egalite de voix : on privilegie la classe la plus proche en moyenne
            if (sumDist[c] < sumDist[bestC]) bestC = c;
        }
    }

    PredictionKNN pred;
    pred.classe = bestC;
    pred.confiance = static_cast<double>(votes[bestC]) / static_cast<double>(k);
    pred.distMin = minDistCls[bestC];
    return pred;
}

MatriceConfusion evaluerKNN_LOO(const Dataset& ds,
                                int nbClasses,
                                int k,
                                DistanceKNN dist,
                                TypeNorm normType) {
    const size_t N = ds.samples.size();
    MatriceConfusion mc(nbClasses);

    std::vector<Sample> train;
    train.reserve(N > 0 ? N - 1 : 0);

    for (size_t i = 0; i < N; ++i) {
        train.clear();
        for (size_t j = 0; j < N; ++j) {
            if (j != i) train.push_back(ds.samples[j]);
        }
        Sample query = ds.samples[i];

        if (normType != TypeNorm::Aucune) {
            Normaliseur norm(normType);
            norm.fit(train);
            norm.apply(train);
            norm.apply(query);
        }

        PredictionKNN p = predireKNN(query.x, train, k, nbClasses, dist);
        mc.ajouter(query.classe, p.classe);
    }
    return mc;
}

MatriceConfusion evaluerKNN_KFold(const Dataset& ds,
                                  int nbClasses,
                                  int k,
                                  DistanceKNN dist,
                                  TypeNorm normType,
                                  int nbFolds) {
    if (nbFolds <= 1) throw std::invalid_argument("evaluerKNN_KFold : nbFolds doit etre >= 2");
    MatriceConfusion mc(nbClasses);

    for (int f = 0; f < nbFolds; ++f) {
        std::vector<Sample> train, test;
        for (const auto& s : ds.samples) {
            if ((s.numero - 1) % nbFolds == f) test.push_back(s);
            else train.push_back(s);
        }

        if (normType != TypeNorm::Aucune) {
            Normaliseur norm(normType);
            norm.fit(train);
            norm.apply(train);
            norm.apply(test);
        }

        for (const auto& q : test) {
            PredictionKNN p = predireKNN(q.x, train, k, nbClasses, dist);
            mc.ajouter(q.classe, p.classe);
        }
    }
    return mc;
}

ResultatPR evaluerPR_KNN_LOO(const Dataset& ds,
                             int nbClasses,
                             DistanceKNN dist,
                             TypeNorm normType,
                             int K,
                             int nbParClasse) {
    (void)nbClasses;
    const size_t N = ds.samples.size();
    std::vector<int> qClasses;
    std::vector<std::vector<int>> cands;
    std::vector<int> nRel;
    qClasses.reserve(N);
    cands.reserve(N);
    nRel.reserve(N);

    std::vector<Sample> train;
    train.reserve(N > 0 ? N - 1 : 0);

    for (size_t i = 0; i < N; ++i) {
        train.clear();
        for (size_t j = 0; j < N; ++j) {
            if (j != i) train.push_back(ds.samples[j]);
        }
        Sample query = ds.samples[i];

        if (normType != TypeNorm::Aucune) {
            Normaliseur norm(normType);
            norm.fit(train);
            norm.apply(train);
            norm.apply(query);
        }

        std::vector<Voisin> voisins = trierVoisins(query.x, train, dist);
        std::vector<int> topK;
        topK.reserve(K);
        for (int r = 0; r < K; ++r) topK.push_back(voisins[r].classe);

        qClasses.push_back(query.classe);
        cands.push_back(std::move(topK));
        // En LOO, les autres echantillons pertinents sont nbParClasse - 1 (11 sur SharvitB2)
        nRel.push_back(nbParClasse - 1);
    }
    return calculerCourbePR(qClasses, cands, nRel, K);
}
