// test_clustering.cpp - Tests du k-means et de l'evaluation d'un clustering
#include "check.h"
#include "rf/clustering/KMeans.h"
#include "rf/evaluation/ClusteringEvaluation.h"

using namespace rf;

int main() {
    // 3 groupes de points bien separes : k-means doit les retrouver parfaitement
    const std::vector<Sample> points = {
        {1, 1, {0.0, 0.0}},   {1, 2, {0.1, -0.1}},  {1, 3, {-0.1, 0.1}},
        {2, 1, {10.0, 0.0}},  {2, 2, {10.1, 0.1}},  {2, 3, {9.9, -0.1}},
        {3, 1, {0.0, 10.0}},  {3, 2, {0.1, 10.1}},  {3, 3, {-0.1, 9.9}},
    };

    TEST("k-means sur 3 groupes separes");
    KMeansParams params;
    params.k = 3;
    params.restarts = 5;
    const KMeansResult km = runKMeans(points, params);
    CHECK(km.converged);
    // Theoreme de Huygens : inertie totale = intra (SSE) + inter
    CHECK_NEAR(km.sse + km.betweenInertia, km.totalInertia, 1e-7);

    TEST("evaluation du clustering (purete, ARI, NMI, appariement hongrois)");
    std::vector<int> truth;
    for (const auto& s : points) truth.push_back(s.label);
    const ClusteringEvaluation ev = evaluateClustering(3, 3, km.assignments, truth);
    CHECK_NEAR(ev.purity, 1.0, 1e-6);
    CHECK_NEAR(ev.adjustedRandIndex, 1.0, 1e-6);
    CHECK_NEAR(ev.nmi, 1.0, 1e-6);
    CHECK_NEAR(ev.confusion.recognitionRate(), 1.0, 1e-6);

    TEST("entrees invalides");
    KMeansParams tooMany = params;
    tooMany.k = 10;  // plus de clusters que de points
    CHECK_THROWS(runKMeans(points, tooMany));

    return testSummary();
}
