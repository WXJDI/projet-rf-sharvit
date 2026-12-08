// knn.h - Approche des k plus proches voisins (k-NN)
// Projet RF M1 - Etape 2.a (partie A)
#ifndef KNN_H
#define KNN_H

#include <vector>

// ---------------------------------------------------------------------------
// Distances entre deux vecteurs caracteristiques de meme dimension.
// Plus la distance est petite, plus les deux formes se ressemblent.
// ---------------------------------------------------------------------------

// L1 (Manhattan) : somme des ecarts absolus |x_i - y_i|
double distanceL1(const std::vector<double>& x, const std::vector<double>& y);

// L2 (euclidienne) : racine de la somme des ecarts au carre
double distanceL2(const std::vector<double>& x, const std::vector<double>& y);

// Lp (Minkowski) : ( somme |x_i - y_i|^p )^(1/p), avec p >= 1.
// p = 1 donne L1, p = 2 donne L2.
double distanceLp(const std::vector<double>& x, const std::vector<double>& y, double p);

#endif
