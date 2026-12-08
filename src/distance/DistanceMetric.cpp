// DistanceMetric.cpp - Distances entre vecteurs caracteristiques
#include "rf/distance/DistanceMetric.h"

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace rf {

// Verifie que les deux vecteurs sont comparables (meme descripteur)
static void checkSameDimension(const FeatureVector& x, const FeatureVector& y) {
    if (x.size() != y.size())
        throw std::invalid_argument("distance : vecteurs de dimensions differentes");
}

double ManhattanDistance::compute(const FeatureVector& x, const FeatureVector& y) const {
    checkSameDimension(x, y);
    double sum = 0;
    for (size_t i = 0; i < x.size(); ++i) sum += std::fabs(x[i] - y[i]);
    return sum;
}

double EuclideanDistance::compute(const FeatureVector& x, const FeatureVector& y) const {
    checkSameDimension(x, y);
    double sum = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double d = x[i] - y[i];
        sum += d * d;  // plus rapide et plus precis que pow(d, 2)
    }
    return std::sqrt(sum);
}

MinkowskiDistance::MinkowskiDistance(double p) : p_(p) {
    if (p < 1) throw std::invalid_argument("distance Lp : p doit etre >= 1");
}

double MinkowskiDistance::compute(const FeatureVector& x, const FeatureVector& y) const {
    checkSameDimension(x, y);
    double sum = 0;
    for (size_t i = 0; i < x.size(); ++i) sum += std::pow(std::fabs(x[i] - y[i]), p_);
    return std::pow(sum, 1.0 / p_);
}

std::string MinkowskiDistance::name() const {
    std::ostringstream out;
    out << "L" << p_;
    return out.str();
}

std::unique_ptr<DistanceMetric> makeDistance(double p) {
    // Les cas p=1 et p=2 utilisent les versions specialisees, plus rapides
    if (p == 1) return std::make_unique<ManhattanDistance>();
    if (p == 2) return std::make_unique<EuclideanDistance>();
    return std::make_unique<MinkowskiDistance>(p);
}

}  // namespace rf
