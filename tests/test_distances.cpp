// test_distances.cpp - Tests des distances (src/distance)
// Valeurs attendues calculees a la main sur les points (0,0) et (3,4).
#include "check.h"
#include "rf/distance/DistanceMetric.h"

using namespace rf;

int main() {
    const FeatureVector a = {0, 0}, b = {3, 4};

    TEST("distances L1, L2, Lp");
    CHECK_NEAR(ManhattanDistance().compute(a, b), 7, 1e-9);                // 3 + 4
    CHECK_NEAR(EuclideanDistance().compute(a, b), 5, 1e-9);                // racine(9 + 16)
    CHECK_NEAR(MinkowskiDistance(3).compute(a, b), std::cbrt(91.0), 1e-9); // racine cubique(27 + 64)
    CHECK_NEAR(EuclideanDistance().compute(a, a), 0, 1e-12);               // distance a soi-meme

    TEST("fabrique makeDistance");
    CHECK_NEAR(makeDistance(1)->compute(a, b), 7, 1e-9);
    CHECK_NEAR(makeDistance(2)->compute(a, b), 5, 1e-9);
    CHECK(makeDistance(1)->name() == "L1");
    CHECK(makeDistance(3)->name() == "L3");

    TEST("entrees invalides");
    CHECK_THROWS(MinkowskiDistance(0.5));
    CHECK_THROWS(EuclideanDistance().compute({1, 2}, {1, 2, 3}));

    return testSummary();
}
