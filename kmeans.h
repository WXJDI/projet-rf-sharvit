// kmeans.h - Algorithme des nuees dynamiques (k-means) - approche non supervisee
// Projet RF M1 - Etapes 2b et 3b (Binome B)
#ifndef KMEANS_H
#define KMEANS_H

#include "data.h"

#include <vector>

enum class InitKMeans {
    Aleatoire,       // Selection uniforme de k echantillons distincts (Forgy)
    KMeansPlusPlus   // Initialisation probabiliste proportionnelle a D^2 (Arthur & Vassilvitskii)
};

enum class DistanceKMeans {
    Euclidienne,     // Distance L2 (minimisation exacte de la SSE par moyenne)
    Manhattan        // Distance L1 (norme L1, cf. Annexe du sujet)
};

struct KMeansParams {
    int k = 6;                                      // nombre de clusters
    int maxIter = 100;                              // nombre maximal d'iterations
    double tol = 1e-9;                              // seuil d'arret sur la variation de SSE
    int nbRestarts = 30;                            // nombre de relances independantes (meilleure SSE)
    unsigned int seed = 42;                         // graine pour reproductibilite
    InitKMeans init = InitKMeans::KMeansPlusPlus;
    DistanceKMeans distance = DistanceKMeans::Euclidienne;
};

struct KMeansResult {
    int k = 0;
    std::vector<int> assignments;                   // indice de cluster [0..k-1] par echantillon
    std::vector<std::vector<double>> centroids;     // k centroides dans R^d
    double sse = 0.0;                               // inertie intra-classe (somme des erreurs quadratiques)
    double inertieInter = 0.0;                      // inertie inter-classes ponderee
    double inertieTotale = 0.0;                     // inertie totale autour du barycentre global
    int iterations = 0;                             // iterations du meilleur essai
    bool converged = false;                         // true si arret avant maxIter
};

const char* nomInitKMeans(InitKMeans init);
const char* nomDistanceKMeans(DistanceKMeans d);

// Distances vectorielles (L2 et L1, cf. Annexe du sujet)
double distanceL2Carree(const std::vector<double>& a, const std::vector<double>& b);
double distanceL1(const std::vector<double>& a, const std::vector<double>& b);

// Execute k-means (nbRestarts essais) et retourne la partition minimisant la SSE
KMeansResult executerKMeans(const std::vector<Sample>& samples, const KMeansParams& params);

// Associe un echantillon a son centroide le plus proche (utile pour l'evaluation Train/Test)
int predireCluster(const std::vector<double>& x,
                   const std::vector<std::vector<double>>& centroids,
                   DistanceKMeans dist = DistanceKMeans::Euclidienne);

std::vector<int> predireClusters(const std::vector<Sample>& samples,
                                 const std::vector<std::vector<double>>& centroids,
                                 DistanceKMeans dist = DistanceKMeans::Euclidienne);

// Associe chaque cluster (0..k-1) a une classe (1..nbClasses) en utilisant
// uniquement les etiquettes de l'ensemble d'apprentissage (vote majoritaire par cluster).
std::vector<int> associerClustersTrainMajoritaire(const std::vector<int>& clustersTrain,
                                                  const std::vector<int>& classesTrain,
                                                  int k,
                                                  int nbClasses);

#endif
