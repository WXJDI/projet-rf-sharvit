// DistanceMetric.h - Distances entre vecteurs caracteristiques
//
// Le k-NN a besoin d'une distance, mais il ne doit pas dependre d'une distance
// en particulier. Il recoit donc un objet DistanceMetric et appelle compute().
// On peut ainsi comparer L1, L2 et Lp sans modifier le code du classifieur
// (c'est le patron de conception Strategie).
//
// Plus la distance est petite, plus les deux formes se ressemblent.
#ifndef RF_DISTANCE_DISTANCE_METRIC_H
#define RF_DISTANCE_DISTANCE_METRIC_H

#include "rf/core/Sample.h"

#include <memory>
#include <string>

namespace rf {

// Interface commune
class DistanceMetric {
public:
    virtual ~DistanceMetric() = default;
    // x et y doivent avoir la meme dimension (sinon exception)
    virtual double compute(const FeatureVector& x, const FeatureVector& y) const = 0;
    virtual std::string name() const = 0;
};

// L1 (Manhattan) : somme des |x_i - y_i|
class ManhattanDistance : public DistanceMetric {
public:
    double compute(const FeatureVector& x, const FeatureVector& y) const override;
    std::string name() const override { return "L1"; }
};

// L2 (euclidienne) : racine de la somme des (x_i - y_i)^2
class EuclideanDistance : public DistanceMetric {
public:
    double compute(const FeatureVector& x, const FeatureVector& y) const override;
    std::string name() const override { return "L2"; }
};

// Lp (Minkowski) : ( somme |x_i - y_i|^p )^(1/p) avec p >= 1.
// Avec p = 1 on retrouve L1, et avec p = 2 on retrouve L2.
class MinkowskiDistance : public DistanceMetric {
public:
    explicit MinkowskiDistance(double p);  // leve une exception si p < 1
    double compute(const FeatureVector& x, const FeatureVector& y) const override;
    std::string name() const override;

private:
    double p_;
};

// Cree la distance qui correspond a p : L1 si p = 1, L2 si p = 2, Minkowski sinon
std::unique_ptr<DistanceMetric> makeDistance(double p);

}  // namespace rf

#endif
