// knn.cpp - Approche des k plus proches voisins (k-NN)
#include "knn.h"

#include <cmath>
#include <stdexcept>

// Verifie que les deux vecteurs sont comparables (meme descripteur)
static void verifierDimensions(const std::vector<double>& x, const std::vector<double>& y) {
    if (x.size() != y.size())
        throw std::invalid_argument("distance : vecteurs de dimensions differentes");
}

double distanceL1(const std::vector<double>& x, const std::vector<double>& y) {
    verifierDimensions(x, y);
    double somme = 0;
    for (size_t i = 0; i < x.size(); ++i)
        somme += std::fabs(x[i] - y[i]);
    return somme;
}

double distanceL2(const std::vector<double>& x, const std::vector<double>& y) {
    verifierDimensions(x, y);
    double somme = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        double ecart = x[i] - y[i];
        somme += ecart * ecart;  // plus rapide et plus precis que pow(ecart, 2)
    }
    return std::sqrt(somme);
}

double distanceLp(const std::vector<double>& x, const std::vector<double>& y, double p) {
    if (p < 1) throw std::invalid_argument("distance Lp : p doit etre >= 1");
    // Cas particuliers : on reutilise les versions specialisees, plus rapides
    if (p == 1) return distanceL1(x, y);
    if (p == 2) return distanceL2(x, y);

    verifierDimensions(x, y);
    double somme = 0;
    for (size_t i = 0; i < x.size(); ++i)
        somme += std::pow(std::fabs(x[i] - y[i]), p);
    return std::pow(somme, 1.0 / p);
}
