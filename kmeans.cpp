// kmeans.cpp - Implementation de l'algorithme des nuees dynamiques (k-means)
#include "kmeans.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

const char* nomInitKMeans(InitKMeans init) {
    return (init == InitKMeans::Aleatoire) ? "aleatoire" : "k-means++";
}

const char* nomDistanceKMeans(DistanceKMeans d) {
    return (d == DistanceKMeans::Euclidienne) ? "L2" : "L1";
}

double distanceL2Carree(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Dimensions incompatibles pour distanceL2Carree");
    }
    double s = 0.0;
    for (size_t j = 0; j < a.size(); ++j) {
        double d = a[j] - b[j];
        s += d * d;
    }
    return s;
}

double distanceL1(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Dimensions incompatibles pour distanceL1");
    }
    double s = 0.0;
    for (size_t j = 0; j < a.size(); ++j) {
        s += std::abs(a[j] - b[j]);
    }
    return s;
}

static double calculerDistance(const std::vector<double>& a,
                               const std::vector<double>& b,
                               DistanceKMeans dist) {
    return (dist == DistanceKMeans::Euclidienne) ? distanceL2Carree(a, b) : distanceL1(a, b);
}

// Initialisation Forgy : k echantillons distincts tires aleatoirement sans remise
static std::vector<std::vector<double>> initAleatoire(const std::vector<Sample>& samples,
                                                      int k,
                                                      std::mt19937& rng) {
    std::vector<int> idx(samples.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::shuffle(idx.begin(), idx.end(), rng);
    std::vector<std::vector<double>> centers;
    centers.reserve(k);
    for (int i = 0; i < k; ++i) {
        centers.push_back(samples[idx[i]].x);
    }
    return centers;
}

// Initialisation k-means++ : privilegie des centres eloignes les uns des autres
static std::vector<std::vector<double>> initKMeansPlusPlus(const std::vector<Sample>& samples,
                                                           int k,
                                                           DistanceKMeans dist,
                                                           std::mt19937& rng) {
    const int N = static_cast<int>(samples.size());
    std::vector<std::vector<double>> centers;
    centers.reserve(k);

    std::uniform_int_distribution<int> unifIdx(0, N - 1);
    centers.push_back(samples[unifIdx(rng)].x);

    std::vector<double> minD(N, std::numeric_limits<double>::infinity());
    for (int c = 1; c < k; ++c) {
        double sommePoids = 0.0;
        for (int i = 0; i < N; ++i) {
            double d = calculerDistance(samples[i].x, centers.back(), dist);
            // Pour L1 on eleve aussi au carre pour garder une ponderation D^2 analogue
            double poids = (dist == DistanceKMeans::Euclidienne) ? d : (d * d);
            if (poids < minD[i]) minD[i] = poids;
            sommePoids += minD[i];
        }

        if (sommePoids <= 0.0) {
            centers.push_back(samples[unifIdx(rng)].x);
            continue;
        }
        std::uniform_real_distribution<double> unifReal(0.0, sommePoids);
        double cible = unifReal(rng);
        double cumul = 0.0;
        int choisi = N - 1;
        for (int i = 0; i < N; ++i) {
            cumul += minD[i];
            if (cumul >= cible) {
                choisi = i;
                break;
            }
        }
        centers.push_back(samples[choisi].x);
    }
    return centers;
}

// Execute une unique relance de k-means
static KMeansResult executerUneRelance(const std::vector<Sample>& samples,
                                       const KMeansParams& params,
                                       unsigned int seed) {
    const int N = static_cast<int>(samples.size());
    const int dim = static_cast<int>(samples[0].x.size());
    const int k = params.k;

    std::mt19937 rng(seed);
    std::vector<std::vector<double>> centroids =
        (params.init == InitKMeans::Aleatoire)
            ? initAleatoire(samples, k, rng)
            : initKMeansPlusPlus(samples, k, params.distance, rng);

    std::vector<int> assign(N, -1);
    double prevSSE = std::numeric_limits<double>::infinity();
    bool converged = false;
    int iter = 0;

    for (iter = 1; iter <= params.maxIter; ++iter) {
        bool changed = false;
        std::vector<int> counts(k, 0);
        std::vector<double> pointErr(N, 0.0);

        // Etape 2 : affecter chaque forme au centroide le plus proche
        for (int i = 0; i < N; ++i) {
            int bestC = 0;
            double bestD = calculerDistance(samples[i].x, centroids[0], params.distance);
            for (int c = 1; c < k; ++c) {
                double d = calculerDistance(samples[i].x, centroids[c], params.distance);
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

        // Gestion des clusters vides : on reaffecte le point le plus mal represente
        for (int c = 0; c < k; ++c) {
            if (counts[c] == 0) {
                int worstIdx = -1;
                double maxErr = -1.0;
                for (int i = 0; i < N; ++i) {
                    if (counts[assign[i]] > 1 && pointErr[i] > maxErr) {
                        maxErr = pointErr[i];
                        worstIdx = i;
                    }
                }
                if (worstIdx >= 0) {
                    counts[assign[worstIdx]]--;
                    assign[worstIdx] = c;
                    counts[c] = 1;
                    pointErr[worstIdx] = 0.0;
                    changed = true;
                }
            }
        }

        // Etape 3 : recalculer les centroides (moyenne des points du cluster)
        for (int c = 0; c < k; ++c) std::fill(centroids[c].begin(), centroids[c].end(), 0.0);
        for (int i = 0; i < N; ++i) {
            int c = assign[i];
            for (int j = 0; j < dim; ++j) centroids[c][j] += samples[i].x[j];
        }
        for (int c = 0; c < k; ++c) {
            if (counts[c] > 0) {
                for (int j = 0; j < dim; ++j) centroids[c][j] /= counts[c];
            }
        }

        // Etape 4 : calcul de la SSE (inertie intra-classe) et test de convergence
        double sse = 0.0;
        for (int i = 0; i < N; ++i) {
            sse += distanceL2Carree(samples[i].x, centroids[assign[i]]);
        }

        if (!changed || std::abs(prevSSE - sse) <= params.tol) {
            converged = true;
            prevSSE = sse;
            break;
        }
        prevSSE = sse;
    }

    // Calcul du barycentre global et des inerties totale / inter-classes
    std::vector<double> meanGlobal(dim, 0.0);
    for (const auto& s : samples) {
        for (int j = 0; j < dim; ++j) meanGlobal[j] += s.x[j];
    }
    for (int j = 0; j < dim; ++j) meanGlobal[j] /= N;

    double inertieTot = 0.0;
    for (const auto& s : samples) inertieTot += distanceL2Carree(s.x, meanGlobal);

    std::vector<int> counts(k, 0);
    for (int c : assign) counts[c]++;
    double inertieInter = 0.0;
    for (int c = 0; c < k; ++c) {
        if (counts[c] > 0) {
            inertieInter += counts[c] * distanceL2Carree(centroids[c], meanGlobal);
        }
    }

    KMeansResult res;
    res.k = k;
    res.assignments = std::move(assign);
    res.centroids = std::move(centroids);
    res.sse = prevSSE;
    res.inertieInter = inertieInter;
    res.inertieTotale = inertieTot;
    res.iterations = iter;
    res.converged = converged;
    return res;
}

KMeansResult executerKMeans(const std::vector<Sample>& samples, const KMeansParams& params) {
    if (samples.empty()) {
        throw std::invalid_argument("executerKMeans : ensemble d'echantillons vide");
    }
    if (params.k <= 0 || params.k > static_cast<int>(samples.size())) {
        throw std::invalid_argument("executerKMeans : k doit etre dans [1, N]");
    }
    if (params.nbRestarts <= 0 || params.maxIter <= 0) {
        throw std::invalid_argument("executerKMeans : nbRestarts et maxIter doivent etre > 0");
    }
    const size_t dim = samples[0].x.size();
    if (dim == 0) {
        throw std::invalid_argument("executerKMeans : vecteurs de dimension nulle");
    }
    for (const auto& s : samples) {
        if (s.x.size() != dim) {
            throw std::invalid_argument("executerKMeans : dimensions incoherentes");
        }
    }

    KMeansResult best = executerUneRelance(samples, params, params.seed);
    for (int r = 1; r < params.nbRestarts; ++r) {
        KMeansResult cand = executerUneRelance(samples, params, params.seed + static_cast<unsigned int>(r));
        if (cand.sse < best.sse) {
            best = std::move(cand);
        }
    }
    return best;
}

int predireCluster(const std::vector<double>& x,
                   const std::vector<std::vector<double>>& centroids,
                   DistanceKMeans dist) {
    if (centroids.empty()) {
        throw std::invalid_argument("predireCluster : liste de centroides vide");
    }
    int bestC = 0;
    double bestD = calculerDistance(x, centroids[0], dist);
    for (size_t c = 1; c < centroids.size(); ++c) {
        double d = calculerDistance(x, centroids[c], dist);
        if (d < bestD) {
            bestD = d;
            bestC = static_cast<int>(c);
        }
    }
    return bestC;
}

std::vector<int> predireClusters(const std::vector<Sample>& samples,
                                 const std::vector<std::vector<double>>& centroids,
                                 DistanceKMeans dist) {
    std::vector<int> out;
    out.reserve(samples.size());
    for (const auto& s : samples) {
        out.push_back(predireCluster(s.x, centroids, dist));
    }
    return out;
}

std::vector<int> associerClustersTrainMajoritaire(const std::vector<int>& clustersTrain,
                                                  const std::vector<int>& classesTrain,
                                                  int k,
                                                  int nbClasses) {
    if (clustersTrain.size() != classesTrain.size()) {
        throw std::invalid_argument("associerClustersTrainMajoritaire : tailles incompatibles");
    }
    std::vector<std::vector<int>> counts(k, std::vector<int>(nbClasses, 0));
    for (size_t i = 0; i < clustersTrain.size(); ++i) {
        int cl = clustersTrain[i];
        int c = classesTrain[i] - 1;
        if (cl < 0 || cl >= k || c < 0 || c >= nbClasses) {
            throw std::out_of_range("associerClustersTrainMajoritaire : indice hors bornes");
        }
        counts[cl][c]++;
    }
    std::vector<int> mapping(k, 1);
    for (int cl = 0; cl < k; ++cl) {
        int bestC = 0;
        for (int c = 1; c < nbClasses; ++c) {
            if (counts[cl][c] > counts[cl][bestC]) bestC = c;
        }
        mapping[cl] = bestC + 1;
    }
    return mapping;
}
