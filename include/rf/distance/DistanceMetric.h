// DistanceMetric.h - Distances entre vecteurs caracteristiques (pattern Strategy)
//
// Le k-NN a besoin d'une distance, mais ne doit pas dependre d'UNE distance
// precise : il recoit un objet DistanceMetric et appelle compute(). On peut
// ainsi comparer L1, L2, Lp... sans modifier le code du classifieur.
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

// Lp (Minkowski) : ( somme |x_i - y_i|^p )^(1/p), p >= 1. p=1 -> L1, p=2 -> L2
class MinkowskiDistance : public DistanceMetric {
public:
    explicit MinkowskiDistance(double p);  // leve une exception si p < 1
    double compute(const FeatureVector& x, const FeatureVector& y) const override;
    std::string name() const override;

private:
    double p_;
};

// Fabrique (pattern Factory) : 1 -> L1, 2 -> L2, autre p -> Minkowski
std::unique_ptr<DistanceMetric> makeDistance(double p);

}  // namespace rf

#endif
