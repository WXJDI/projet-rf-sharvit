// test_distances.cpp - Petit test des fonctions de distance (knn.cpp)
// Compilation : g++ -std=c++17 -Wall -static test_distances.cpp knn.cpp -o test_distances
// Execution   : ./test_distances
#include "knn.h"

#include <cmath>
#include <cstdio>

int main() {
    // Exemple calculable a la main : les points (0,0) et (3,4)
    std::vector<double> a = {0, 0}, b = {3, 4};

    std::printf("a = (0,0)   b = (3,4)\n\n");
    std::printf("L1      = %g   (attendu : 3 + 4 = 7)\n", distanceL1(a, b));
    std::printf("L2      = %g   (attendu : racine(9 + 16) = 5)\n", distanceL2(a, b));
    std::printf("Lp(p=3) = %g   (attendu : racine cubique(27 + 64) = %g)\n",
                distanceLp(a, b, 3), std::cbrt(27.0 + 64.0));
    std::printf("Lp(p=1) = %g   (doit etre egal a L1)\n", distanceLp(a, b, 1));
    std::printf("Lp(p=2) = %g   (doit etre egal a L2)\n", distanceLp(a, b, 2));
    std::printf("L2(a,a) = %g   (distance d'un point a lui-meme : 0)\n", distanceL2(a, a));
    return 0;
}
