// ClusteringEvaluation.h - Evaluation d'un clustering non supervise (k-means)
//
// Un clustering produit des groupes numerotes 0..k-1 sans nom de classe. Pour
// le comparer a la verite terrain, on mesure la purete, l'indice de Rand (RI,
// ARI) et l'information mutuelle normalisee (NMI), puis on associe chaque
// cluster a une classe (algorithme hongrois) pour obtenir une matrice de confusion.
#ifndef RF_EVALUATION_CLUSTERING_EVALUATION_H
#define RF_EVALUATION_CLUSTERING_EVALUATION_H

#include "rf/evaluation/ConfusionMatrix.h"

#include <iosfwd>
#include <string>
#include <vector>

namespace rf {

struct ClusteringEvaluation {
    int clusterCount = 0;
    int classCount = 0;
    double purity = 0.0;             // fraction bien classee par vote majoritaire par cluster
    double randIndex = 0.0;          // indice de Rand (RI)
    double adjustedRandIndex = 0.0;  // indice de Rand ajuste (ARI)
    double nmi = 0.0;                // information mutuelle normalisee

    // Classe (1..classCount) associee a chaque cluster, trouvee par l'algorithme hongrois.
    // Si clusterCount > classCount, les clusters en trop prennent leur classe majoritaire.
    std::vector<int> clusterToClass;

    // Table de contingence (lignes = clusters 0..k-1, colonnes = classes 1..C)
    std::vector<std::vector<int>> contingency;

    // Matrice de confusion C x C apres application de clusterToClass
    ConfusionMatrix confusion;
};

// Evalue une partition (clusters 0..clusterCount-1) face a la verite terrain (1..classCount)
ClusteringEvaluation evaluateClustering(int clusterCount, int classCount,
                                        const std::vector<int>& clusters,
                                        const std::vector<int>& groundTruth);

void printClusteringEvaluation(std::ostream& out, const ClusteringEvaluation& eval,
                               const std::string& title = "");

}  // namespace rf

#endif
