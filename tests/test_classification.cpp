// test_classification.cpp - Tests du k-NN, du vote majoritaire et des protocoles
#include "check.h"
#include "rf/classification/KnnClassifier.h"
#include "rf/classification/MajorityVote.h"
#include "rf/experiment/VoteExperiment.h"
#include "rf/protocol/Splitter.h"

using namespace rf;

int main() {
    // Deux classes bien separees : autour de (0,0) et autour de (5,5)
    const Dataset base{"D", 2, {{1, 1, {0.0, 0.0}}, {1, 2, {0.2, 0.1}},
                                {2, 1, {5.0, 5.0}}, {2, 2, {5.2, 4.9}}}};

    TEST("k-NN sur deux classes separees");
    KnnClassifier knn1(1, makeDistance(2));
    knn1.fit(base.samples, 2);
    CHECK(knn1.predict({0.1, 0.05}).label == 1);
    KnnClassifier knn2(2, makeDistance(1));
    knn2.fit(base.samples, 2);
    CHECK(knn2.predict({4.9, 5.1}).label == 2);
    CHECK_NEAR(knn2.predict({4.9, 5.1}).confidence, 1.0, 1e-12);  // 2 voisins sur 2 sont de classe 2

    TEST("classement des voisins");
    const std::vector<Neighbor> ranked = knn1.rankNeighbors({0.0, 0.0});
    CHECK(ranked.size() == 4);
    CHECK(ranked[0].position == 0 && ranked[0].distance == 0.0);
    CHECK(ranked[0].distance <= ranked[1].distance && ranked[2].distance <= ranked[3].distance);

    TEST("regle du vote majoritaire");
    const VoteDecision d = majorityVote({{1, 1.0, 0.1}, {1, 1.0, 0.2}, {2, 1.0, 0.0}}, 2,
                                        TieBreak::ConfidenceScore);
    CHECK(d.label == 1 && !d.tie && !d.unanimous);
    const VoteDecision tie = majorityVote({{1, 1.0, 0.5}, {2, 1.0, 0.1}}, 2, TieBreak::NearestDistance);
    CHECK(tie.tie && tie.label == 2);  // egalite : la distance la plus petite l'emporte

    TEST("protocoles de test");
    CHECK(LeaveOneOut().split(base.samples).size() == 4);
    const std::vector<Fold> folds = StratifiedKFold(2).split(base.samples);
    CHECK(folds.size() == 2 && folds[0].test.size() == 2 && folds[0].train.size() == 2);
    CHECK_THROWS(StratifiedKFold(1));

    TEST("vote de 5 descripteurs (3 justes, 2 bruites) en Leave-One-Out");
    // Les 2 descripteurs "bruites" inversent les classes : le vote 3 contre 2 corrige
    const Dataset noisy{"B", 2, {{1, 1, {10.0, 10.0}}, {1, 2, {10.2, 10.1}},
                                 {2, 1, {0.0, 0.0}},   {2, 2, {0.2, 0.1}}}};
    const std::vector<Dataset> five = {base, base, base, noisy, noisy};
    const VoteEvaluation ev =
        evaluateVote(five, 2, uniformVoteConfig(1, 2, NormalizationType::None), LeaveOneOut());
    CHECK_NEAR(ev.confusion.recognitionRate(), 1.0, 1e-12);

    return testSummary();
}
