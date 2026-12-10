// test_svm.cpp - Tests du SVM (etape 2d) et de la concatenation de descripteurs
#include "check.h"

#include "rf/classification/SvmClassifier.h"
#include "rf/experiment/SvmExperiment.h"
#include "rf/io/DescriptorLoader.h"

#include <cmath>

using namespace rf;

// 3 classes x 6 echantillons, groupes autour de (0,0), (5,0) et (0,5)
static Dataset threeBlobs() {
    Dataset ds{"BLOBS", 2, {}};
    const double cx[3] = {0, 5, 0}, cy[3] = {0, 0, 5};
    for (int c = 1; c <= 3; ++c)
        for (int i = 1; i <= 6; ++i) {
            const double a = i * 1.047;  // points repartis sur un petit cercle
            ds.samples.push_back(Sample{c, i, {cx[c - 1] + 0.4 * std::cos(a), cy[c - 1] + 0.4 * std::sin(a)}});
        }
    return ds;
}

int main() {
    TEST("SVM RBF sur trois groupes separes");
    {
        const Dataset ds = threeBlobs();
        SvmClassifier svm(SvmParams{SvmKernel::Rbf, 10.0, 0.5});
        svm.fit(ds.samples);
        CHECK(svm.predict({0.1, -0.1}) == 1);
        CHECK(svm.predict({5.2, 0.3}) == 2);
        CHECK(svm.predict({-0.2, 4.8}) == 3);
        CHECK(svm.supportVectorCount() > 0);
        CHECK(svm.supportVectorCount() <= static_cast<int>(ds.samples.size()));
    }

    TEST("SVM lineaire et gamma par defaut (1/d)");
    {
        const Dataset ds = threeBlobs();
        SvmClassifier linear(SvmParams{SvmKernel::Linear, 1.0, 0.0});
        linear.fit(ds.samples);
        CHECK(linear.predict({5.0, 0.0}) == 2);
        SvmClassifier rbfDefault;  // RBF, C = 1, gamma = 1/d
        rbfDefault.fit(ds.samples);
        CHECK(rbfDefault.predict({0.0, 5.0}) == 3);
    }

    TEST("entrees invalides");
    {
        CHECK_THROWS(SvmClassifier(SvmParams{SvmKernel::Rbf, 0.0, 1.0}));
        CHECK_THROWS(SvmClassifier(SvmParams{SvmKernel::Rbf, 1.0, -1.0}));
        SvmClassifier svm;
        CHECK_THROWS(svm.predict({1.0, 2.0}));  // pas encore entraine
        CHECK_THROWS(svm.fit({}));
        svm.fit(threeBlobs().samples);
        CHECK_THROWS(svm.predict({1.0, 2.0, 3.0}));  // mauvaise dimension
    }

    TEST("evaluation en Leave-One-Out et validation imbriquee");
    {
        const Dataset ds = threeBlobs();
        const ConfusionMatrix cm =
            evaluateSvm(ds, 3, SvmConfig{SvmParams{SvmKernel::Rbf, 10.0, 0.5}, NormalizationType::MinMax},
                        LeaveOneOut());
        CHECK(cm.total() == 18);
        CHECK_NEAR(cm.recognitionRate(), 1.0, 1e-12);

        const SvmGrid grid = defaultSvmGrid();
        CHECK(grid.C.size() == 7 && grid.gamma.size() == 7);
        CHECK_NEAR(grid.C.front(), 0.5, 1e-12);
        CHECK_NEAR(grid.gamma.back(), 8.0, 1e-12);

        const NestedSvmResult nested =
            evaluateSvmNested(ds, 3, NormalizationType::MinMax, grid, StratifiedKFold(2), 3);
        CHECK(nested.chosen.size() == 2);
        CHECK(nested.confusion.total() == 18);
        CHECK_NEAR(nested.confusion.recognitionRate(), 1.0, 1e-12);
    }

    TEST("concatenation de descripteurs");
    {
        Dataset a{"A", 2, {Sample{1, 1, {1, 2}}, Sample{2, 1, {3, 4}}}};
        Dataset b{"B", 1, {Sample{1, 1, {9}}, Sample{2, 1, {8}}}};
        const Dataset ab = concatenate({a, b});
        CHECK(ab.dimension == 3);
        CHECK(ab.samples.size() == 2);
        CHECK(ab.samples[1].features == FeatureVector({3, 4, 8}));
        Dataset misaligned{"C", 1, {Sample{2, 1, {0}}, Sample{1, 1, {0}}}};
        CHECK_THROWS(concatenate({a, misaligned}));
    }

    return testSummary();
}
