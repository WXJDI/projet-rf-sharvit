// test_evaluation.cpp - Tests de la matrice de confusion et de la courbe precision/rappel
// Les valeurs viennent des exercices du cours (CoursRF2-Poly-1S.pdf).
#include "check.h"
#include "rf/evaluation/ConfusionMatrix.h"
#include "rf/evaluation/PrecisionRecall.h"

using namespace rf;

int main() {
    TEST("matrice de confusion (exercice du cours, slide 11)");
    ConfusionMatrix mc(3);
    for (int i = 0; i < 60; ++i) mc.add(1, 1);
    for (int i = 0; i < 15; ++i) mc.add(1, 2);
    for (int i = 0; i < 25; ++i) mc.add(1, 3);
    for (int i = 0; i < 70; ++i) mc.add(2, 2);
    for (int i = 0; i < 30; ++i) mc.add(2, 3);
    for (int i = 0; i < 40; ++i) mc.add(3, 2);
    for (int i = 0; i < 60; ++i) mc.add(3, 3);

    CHECK(mc.total() == 300);
    CHECK_NEAR(mc.recognitionRate(), 190.0 / 300.0, 1e-6);
    CHECK_NEAR(mc.confusionRate(), 110.0 / 300.0, 1e-6);

    const ClassMetrics m1 = mc.classMetrics(1);
    CHECK(m1.truePositives == 60 && m1.falsePositives == 0 && m1.falseNegatives == 40);
    CHECK_NEAR(m1.precision, 1.0, 1e-6);
    CHECK_NEAR(m1.recall, 0.6, 1e-6);
    CHECK_NEAR(m1.f1, 0.75, 1e-6);
    CHECK_NEAR(mc.classMetrics(2).precision, 70.0 / 125.0, 1e-6);
    CHECK_NEAR(mc.classMetrics(2).recall, 0.7, 1e-6);
    CHECK_NEAR(mc.classMetrics(3).precision, 60.0 / 115.0, 1e-6);
    CHECK_NEAR(mc.classMetrics(3).recall, 0.6, 1e-6);
    CHECK_THROWS(mc.add(4, 1));  // classe hors bornes

    TEST("courbe precision/rappel (exercice du cours, slide 14)");
    const PrecisionRecallResult pr =
        computePrecisionRecall({1}, {{1, 1, 2, 1, 2, 1, 1, 1, 2, 2}}, {10}, 10);
    CHECK(pr.curve.size() == 10);
    CHECK_NEAR(pr.curve[0].precision, 1.0, 1e-6);
    CHECK_NEAR(pr.curve[0].recall, 0.1, 1e-6);
    CHECK_NEAR(pr.curve[2].precision, 2.0 / 3.0, 1e-6);
    CHECK_NEAR(pr.curve[2].recall, 0.2, 1e-6);
    CHECK_NEAR(pr.finalPrecision, 0.6, 1e-6);
    CHECK_NEAR(pr.finalRecall, 0.6, 1e-6);
    CHECK_NEAR(pr.finalF1, 0.6, 1e-6);

    TEST("courbe precision/rappel parfaite (K=12, 11 pertinents)");
    const PrecisionRecallResult perfect =
        computePrecisionRecall({1}, {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2}}, {11}, 12);
    CHECK_NEAR(perfect.finalRecall, 1.0, 1e-6);
    CHECK_NEAR(perfect.finalPrecision, 11.0 / 12.0, 1e-6);
    CHECK_NEAR(perfect.aucTrapezoid, 1.0, 1e-6);
    CHECK_NEAR(perfect.map, 1.0, 1e-6);

    return testSummary();
}
