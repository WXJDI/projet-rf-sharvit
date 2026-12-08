// KnnClassifier.h - Classifieur des k plus proches voisins (k-NN, etape 2a)
//
// Principe : pour classer une forme inconnue, on cherche les k formes
// d'apprentissage les plus proches (selon une distance) et on fait voter leurs
// classes. La distance est un objet DistanceMetric (pattern Strategy) : le
// classifieur fonctionne avec L1, L2, Lp... sans changer de code.
#ifndef RF_CLASSIFICATION_KNN_CLASSIFIER_H
#define RF_CLASSIFICATION_KNN_CLASSIFIER_H

#include "rf/core/Sample.h"
#include "rf/distance/DistanceMetric.h"

#include <memory>
#include <vector>

namespace rf {

// Un voisin d'une requete
struct Neighbor {
    double distance = 0.0;
    int label = 0;      // classe du voisin
    int position = -1;  // position du voisin dans l'ensemble d'apprentissage
};

// Resultat d'une classification
struct KnnPrediction {
    int label = 0;             // classe predite (1..classCount)
    double confidence = 0.0;   // part des k votes obtenue par la classe predite
    double minDistance = 0.0;  // plus petite distance parmi les voisins de cette classe
};

class KnnClassifier {
public:
    // k >= 1 ; distance : la mesure de ressemblance a utiliser
    KnnClassifier(int k, std::shared_ptr<const DistanceMetric> distance);

    // "Apprentissage" du k-NN : il memorise simplement les exemples etiquetes
    void fit(std::vector<Sample> training, int classCount);

    // Tous les exemples d'apprentissage, du plus proche au plus loin
    // (a distance egale, l'ordre d'apprentissage est conserve)
    std::vector<Neighbor> rankNeighbors(const FeatureVector& query) const;

    // Vote des k plus proches voisins. En cas d'egalite de voix, la classe
    // dont les voisins sont les plus proches au total l'emporte.
    KnnPrediction predict(const FeatureVector& query) const;

    int k() const { return k_; }
    const DistanceMetric& distance() const { return *distance_; }

private:
    int k_;
    std::shared_ptr<const DistanceMetric> distance_;
    std::vector<Sample> training_;
    int classCount_ = 0;
};

}  // namespace rf

#endif
