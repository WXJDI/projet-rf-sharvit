// KMeans.h - Nuees dynamiques (k-means) : approche non supervisee (etape 2b, partie B)
//
// Principe : on choisit k centres, on affecte chaque forme au centre le plus
// proche, on recalcule chaque centre comme la moyenne de ses formes, et on
// recommence jusqu'a stabilisation. On minimise ainsi la SSE (somme des carres
// des distances aux centres). Le resultat depend des centres de depart : on
// relance plusieurs fois et on garde la meilleure SSE.
#ifndef RF_CLUSTERING_KMEANS_H
#define RF_CLUSTERING_KMEANS_H

#include "rf/core/Sample.h"

#include <vector>

namespace rf {

enum class KMeansInit {
    Random,         // k echantillons distincts tires uniformement (Forgy)
    KMeansPlusPlus  // tirage proportionnel a D^2 : centres eloignes (methode d'Arthur et Vassilvitskii)
};

enum class KMeansDistance {
    Euclidean,  // L2 (la moyenne minimise exactement la SSE)
    Manhattan   // L1, proposee dans l'annexe du sujet
};

const char* kmeansInitName(KMeansInit init);          // "aleatoire", "k-means++"
const char* kmeansDistanceName(KMeansDistance dist);  // "L2", "L1"

struct KMeansParams {
    int k = 6;                    // nombre de clusters
    int maxIterations = 100;      // nombre maximal d'iterations par essai
    double tolerance = 1e-9;      // arret si la SSE varie de moins que ce seuil
    int restarts = 30;            // nombre d'essais independants (meilleure SSE gardee)
    unsigned int seed = 42;       // graine : resultats reproductibles
    KMeansInit init = KMeansInit::KMeansPlusPlus;
    KMeansDistance distance = KMeansDistance::Euclidean;
};

struct KMeansResult {
    int k = 0;
    std::vector<int> assignments;               // cluster [0..k-1] de chaque echantillon
    std::vector<FeatureVector> centroids;       // k centres
    double sse = 0.0;                           // inertie intra-classe
    double betweenInertia = 0.0;                // inertie inter-classes ponderee
    double totalInertia = 0.0;                  // inertie totale autour du barycentre global
    int iterations = 0;                         // iterations du meilleur essai
    bool converged = false;                     // true si arret avant maxIterations
};

// Execute k-means (params.restarts essais) et renvoie la partition de plus petite SSE
KMeansResult runKMeans(const std::vector<Sample>& samples, const KMeansParams& params);

// Cluster du centre le plus proche (utile pour evaluer sur un ensemble de test)
int predictCluster(const FeatureVector& x, const std::vector<FeatureVector>& centroids,
                   KMeansDistance distance = KMeansDistance::Euclidean);

std::vector<int> predictClusters(const std::vector<Sample>& samples,
                                 const std::vector<FeatureVector>& centroids,
                                 KMeansDistance distance = KMeansDistance::Euclidean);

// Associe chaque cluster (0..k-1) a une classe (1..classCount) par vote majoritaire,
// en n'utilisant que les etiquettes de l'ensemble d'apprentissage.
std::vector<int> mapClustersByMajority(const std::vector<int>& trainClusters,
                                       const std::vector<int>& trainLabels, int k,
                                       int classCount);

}  // namespace rf

#endif
