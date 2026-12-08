// knn.h - Classifieur des k-plus-proches voisins (k-NN) et evaluation par LOO / K-Fold
// Projet RF M1 - Etapes 2a, 3a, 3c, 4a, 4b
#ifndef KNN_H
#define KNN_H

#include "data.h"
#include "evaluation.h"

#include <vector>

enum class DistanceKNN {
    Euclidienne,   // Norme L2
    Manhattan,     // Norme L1
    Minkowski3     // Norme L3 (cf. Annexe du sujet)
};

const char* nomDistanceKNN(DistanceKNN d);

double distanceKNN(const std::vector<double>& a, const std::vector<double>& b, DistanceKNN d);

struct Voisin {
    double dist = 0.0;
    int classe = 0;
    int index = -1;
};

// Retourne tous les voisins tries par distance croissante
std::vector<Voisin> trierVoisins(const std::vector<double>& query,
                                 const std::vector<Sample>& base,
                                 DistanceKNN dist);

struct PredictionKNN {
    int classe = 0;         // classe predite (1..nbClasses)
    double confiance = 0.0; // proportion de votes pour la classe predite dans le top-k
    double distMin = 0.0;   // plus petite distance parmi les voisins de la classe predite
};

// Classifie une observation par k-NN avec departage par plus petite somme de distances
PredictionKNN predireKNN(const std::vector<double>& query,
                         const std::vector<Sample>& base,
                         int k,
                         int nbClasses,
                         DistanceKNN dist);

// Evaluation Leave-One-Out (N-1 train / 1 test, Normaliseur appris sur train seul)
MatriceConfusion evaluerKNN_LOO(const Dataset& ds,
                                int nbClasses,
                                int k,
                                DistanceKNN dist,
                                TypeNorm norm);

// Evaluation par validation croisee stratifiee en nbFolds plis
// (ex: nbFolds=2 -> 50/50 ; nbFolds=4 -> 75/25 ; nbFolds=12 -> LOO)
MatriceConfusion evaluerKNN_KFold(const Dataset& ds,
                                  int nbClasses,
                                  int k,
                                  DistanceKNN dist,
                                  TypeNorm norm,
                                  int nbFolds);

// Courbe Precision/Rappel et AUC en mode requete (top-K candidats en LOO, K=12)
ResultatPR evaluerPR_KNN_LOO(const Dataset& ds,
                             int nbClasses,
                             DistanceKNN dist,
                             TypeNorm norm,
                             int K = 12,
                             int nbParClasse = 12);

#endif
