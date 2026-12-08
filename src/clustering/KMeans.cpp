// KMeans.cpp - Nuees dynamiques (k-means)
#include "rf/clustering/KMeans.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace rf {

const char* kmeansInitName(KMeansInit init) {
    return (init == KMeansInit::Random) ? "aleatoire" : "k-means++";
}

const char* kmeansDistanceName(KMeansDistance dist) {
    return (dist == KMeansDistance::Euclidean) ? "L2" : "L1";
}

// L2 au carre : c'est elle que la SSE additionne (pas de racine)
static double squaredEuclidean(const FeatureVector& a, const FeatureVector& b) {
    if (a.size() != b.size())
        throw std::invalid_argument("k-means : dimensions incompatibles (L2^2)");
    double s = 0.0;
    for (size_t j = 0; j < a.size(); ++j) {
        const double d = a[j] - b[j];
        s += d * d;
    }
    return s;
}

static double manhattan(const FeatureVector& a, const FeatureVector& b) {
    if (a.size() != b.size())
        throw std::invalid_argument("k-means : dimensions incompatibles (L1)");
    double s = 0.0;
    for (size_t j = 0; j < a.size(); ++j) s += std::abs(a[j] - b[j]);
    return s;
}

// Distance utilisee pour l'affectation (L2 au carre : meme plus proche centre que L2)
static double assignmentDistance(const FeatureVector& a, const FeatureVector& b,
                                 KMeansDistance dist) {
    return (dist == KMeansDistance::Euclidean) ? squaredEuclidean(a, b) : manhattan(a, b);
}

// Initialisation Forgy : k echantillons distincts tires au hasard, sans remise
static std::vector<FeatureVector> initRandom(const std::vector<Sample>& samples, int k,
                                             std::mt19937& rng) {
    std::vector<int> idx(samples.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), rng);
    std::vector<FeatureVector> centers;
    centers.reserve(k);
    for (int i = 0; i < k; ++i) centers.push_back(samples[idx[i]].features);
    return centers;
}

// Initialisation k-means++ : un point a d'autant plus de chances d'etre choisi
// comme nouveau centre qu'il est loin des centres deja choisis
static std::vector<FeatureVector> initKMeansPlusPlus(const std::vector<Sample>& samples, int k,
                                                     KMeansDistance dist, std::mt19937& rng) {
    const int N = static_cast<int>(samples.size());
    std::vector<FeatureVector> centers;
    centers.reserve(k);

    std::uniform_int_distribution<int> uniformIndex(0, N - 1);
    centers.push_back(samples[uniformIndex(rng)].features);

    std::vector<double> minD(N, std::numeric_limits<double>::infinity());
    for (int c = 1; c < k; ++c) {
        double totalWeight = 0.0;
        for (int i = 0; i < N; ++i) {
            const double d = assignmentDistance(samples[i].features, centers.back(), dist);
            // Pour L1 on eleve aussi au carre pour garder une ponderation en D^2
            const double weight = (dist == KMeansDistance::Euclidean) ? d : (d * d);
            if (weight < minD[i]) minD[i] = weight;
            totalWeight += minD[i];
        }

        if (totalWeight <= 0.0) {
            centers.push_back(samples[uniformIndex(rng)].features);
            continue;
        }
        std::uniform_real_distribution<double> uniformReal(0.0, totalWeight);
        const double target = uniformReal(rng);
        double cumul = 0.0;
        int chosen = N - 1;
        for (int i = 0; i < N; ++i) {
            cumul += minD[i];
            if (cumul >= target) {
                chosen = i;
                break;
            }
        }
        centers.push_back(samples[chosen].features);
    }
    return centers;
}

// Un essai de k-means a partir d'une graine donnee
static KMeansResult runOnce(const std::vector<Sample>& samples, const KMeansParams& params,
                            unsigned int seed) {
    const int N = static_cast<int>(samples.size());
    const int dim = static_cast<int>(samples[0].features.size());
    const int k = params.k;

    std::mt19937 rng(seed);
    std::vector<FeatureVector> centroids =
        (params.init == KMeansInit::Random) ? initRandom(samples, k, rng)
                                            : initKMeansPlusPlus(samples, k, params.distance, rng);

    std::vector<int> assign(N, -1);
    double prevSSE = std::numeric_limits<double>::infinity();
    bool converged = false;
    int iter = 0;

    for (iter = 1; iter <= params.maxIterations; ++iter) {
        bool changed = false;
        std::vector<int> counts(k, 0);
        std::vector<double> pointErr(N, 0.0);

        // Etape 2 : affecter chaque forme au centre le plus proche
        for (int i = 0; i < N; ++i) {
            int bestC = 0;
            double bestD = assignmentDistance(samples[i].features, centroids[0], params.distance);
            for (int c = 1; c < k; ++c) {
                const double d = assignmentDistance(samples[i].features, centroids[c], params.distance);
                if (d < bestD) {
                    bestD = d;
                    bestC = c;
                }
            }
            if (assign[i] != bestC) changed = true;
            assign[i] = bestC;
            counts[bestC]++;
            pointErr[i] = bestD;
        }

        // Cluster vide : on lui donne le point le plus mal represente
        for (int c = 0; c < k; ++c) {
            if (counts[c] != 0) continue;
            int worstIdx = -1;
            double maxErr = -1.0;
            for (int i = 0; i < N; ++i)
                if (counts[assign[i]] > 1 && pointErr[i] > maxErr) {
                    maxErr = pointErr[i];
                    worstIdx = i;
                }
            if (worstIdx >= 0) {
                counts[assign[worstIdx]]--;
                assign[worstIdx] = c;
                counts[c] = 1;
                pointErr[worstIdx] = 0.0;
                changed = true;
            }
        }

        // Etape 3 : recalculer les centres (moyenne des points de chaque cluster)
        for (int c = 0; c < k; ++c) std::fill(centroids[c].begin(), centroids[c].end(), 0.0);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < dim; ++j) centroids[assign[i]][j] += samples[i].features[j];
        for (int c = 0; c < k; ++c)
            if (counts[c] > 0)
                for (int j = 0; j < dim; ++j) centroids[c][j] /= counts[c];

        // Etape 4 : SSE (inertie intra-classe) et test de convergence
        double sse = 0.0;
        for (int i = 0; i < N; ++i) sse += squaredEuclidean(samples[i].features, centroids[assign[i]]);

        if (!changed || std::abs(prevSSE - sse) <= params.tolerance) {
            converged = true;
            prevSSE = sse;
            break;
        }
        prevSSE = sse;
    }

    // Barycentre global, inertie totale et inertie inter-classes (Huygens : totale = intra + inter)
    FeatureVector globalMean(dim, 0.0);
    for (const auto& s : samples)
        for (int j = 0; j < dim; ++j) globalMean[j] += s.features[j];
    for (int j = 0; j < dim; ++j) globalMean[j] /= N;

    double totalInertia = 0.0;
    for (const auto& s : samples) totalInertia += squaredEuclidean(s.features, globalMean);

    std::vector<int> counts(k, 0);
    for (int c : assign) counts[c]++;
    double betweenInertia = 0.0;
    for (int c = 0; c < k; ++c)
        if (counts[c] > 0) betweenInertia += counts[c] * squaredEuclidean(centroids[c], globalMean);

    KMeansResult res;
    res.k = k;
    res.assignments = std::move(assign);
    res.centroids = std::move(centroids);
    res.sse = prevSSE;
    res.betweenInertia = betweenInertia;
    res.totalInertia = totalInertia;
    res.iterations = iter;
    res.converged = converged;
    return res;
}

KMeansResult runKMeans(const std::vector<Sample>& samples, const KMeansParams& params) {
    if (samples.empty()) throw std::invalid_argument("runKMeans : ensemble d'echantillons vide");
    if (params.k <= 0 || params.k > static_cast<int>(samples.size()))
        throw std::invalid_argument("runKMeans : k doit etre dans [1, N]");
    if (params.restarts <= 0 || params.maxIterations <= 0)
        throw std::invalid_argument("runKMeans : restarts et maxIterations doivent etre > 0");
    const size_t dim = samples[0].features.size();
    if (dim == 0) throw std::invalid_argument("runKMeans : vecteurs de dimension nulle");
    for (const auto& s : samples)
        if (s.features.size() != dim) throw std::invalid_argument("runKMeans : dimensions incoherentes");

    KMeansResult best = runOnce(samples, params, params.seed);
    for (int r = 1; r < params.restarts; ++r) {
        KMeansResult candidate = runOnce(samples, params, params.seed + static_cast<unsigned int>(r));
        if (candidate.sse < best.sse) best = std::move(candidate);
    }
    return best;
}

int predictCluster(const FeatureVector& x, const std::vector<FeatureVector>& centroids,
                   KMeansDistance distance) {
    if (centroids.empty()) throw std::invalid_argument("predictCluster : aucun centre");
    int bestC = 0;
    double bestD = assignmentDistance(x, centroids[0], distance);
    for (size_t c = 1; c < centroids.size(); ++c) {
        const double d = assignmentDistance(x, centroids[c], distance);
        if (d < bestD) {
            bestD = d;
            bestC = static_cast<int>(c);
        }
    }
    return bestC;
}

std::vector<int> predictClusters(const std::vector<Sample>& samples,
                                 const std::vector<FeatureVector>& centroids,
                                 KMeansDistance distance) {
    std::vector<int> out;
    out.reserve(samples.size());
    for (const auto& s : samples) out.push_back(predictCluster(s.features, centroids, distance));
    return out;
}

std::vector<int> mapClustersByMajority(const std::vector<int>& trainClusters,
                                       const std::vector<int>& trainLabels, int k,
                                       int classCount) {
    if (trainClusters.size() != trainLabels.size())
        throw std::invalid_argument("mapClustersByMajority : tailles incompatibles");
    std::vector<std::vector<int>> counts(k, std::vector<int>(classCount, 0));
    for (size_t i = 0; i < trainClusters.size(); ++i) {
        const int cl = trainClusters[i];
        const int c = trainLabels[i] - 1;
        if (cl < 0 || cl >= k || c < 0 || c >= classCount)
            throw std::out_of_range("mapClustersByMajority : indice hors bornes");
        counts[cl][c]++;
    }
    std::vector<int> mapping(k, 1);
    for (int cl = 0; cl < k; ++cl) {
        int best = 0;
        for (int c = 1; c < classCount; ++c)
            if (counts[cl][c] > counts[cl][best]) best = c;
        mapping[cl] = best + 1;
    }
    return mapping;
}

}  // namespace rf
