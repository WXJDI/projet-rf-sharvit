// test_distances.cpp - Tests des distances (src/distance)
//
// Chaque test compare un resultat calcule a la valeur attendue (calculee a
// la main). Le programme renvoie 1 si un test echoue : `make test` le signale.
#include "rf/distance/DistanceMetric.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>

using namespace rf;

static int failures = 0;

static void expectNear(const char* what, double actual, double expected) {
    const bool ok = std::fabs(actual - expected) < 1e-9;
    std::printf("[%s] %-28s = %-10g (attendu %g)\n", ok ? " OK " : "FAIL", what, actual, expected);
    if (!ok) ++failures;
}

static void expectThrows(const char* what, void (*action)()) {
    bool thrown = false;
    try { action(); } catch (const std::invalid_argument&) { thrown = true; }
    std::printf("[%s] %s\n", thrown ? " OK " : "FAIL", what);
    if (!thrown) ++failures;
}

int main() {
    // Exemple calculable a la main : les points (0,0) et (3,4)
    const FeatureVector a = {0, 0}, b = {3, 4};

    expectNear("L1((0,0),(3,4))", ManhattanDistance().compute(a, b), 7);               // 3 + 4
    expectNear("L2((0,0),(3,4))", EuclideanDistance().compute(a, b), 5);               // racine(9 + 16)
    expectNear("L3((0,0),(3,4))", MinkowskiDistance(3).compute(a, b), std::cbrt(91.0)); // 27 + 64
    expectNear("L2(a,a)", EuclideanDistance().compute(a, a), 0);
    expectNear("makeDistance(1) == L1", makeDistance(1)->compute(a, b), 7);
    expectNear("makeDistance(2) == L2", makeDistance(2)->compute(a, b), 5);

    expectThrows("Lp refuse p < 1", [] { MinkowskiDistance(0.5); });
    expectThrows("dimensions differentes refusees",
                 [] { EuclideanDistance().compute({1, 2}, {1, 2, 3}); });

    std::printf("\n%s\n", failures == 0 ? "Tous les tests passent." : "DES TESTS ECHOUENT.");
    return failures == 0 ? 0 : 1;
}
