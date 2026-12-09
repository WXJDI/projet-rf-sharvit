// test_protocol.cpp - Tests de l'etude des protocoles, pli par pli (etape 4a)
#include "check.h"

#include "rf/experiment/ProtocolStudy.h"

using namespace rf;

// 2 classes x 4 echantillons, bien separees : le 1-NN ne se trompe jamais
static Dataset separatedDataset() {
    Dataset ds{"TEST", 2, {}};
    for (int c = 1; c <= 2; ++c)
        for (int i = 1; i <= 4; ++i)
            ds.samples.push_back(Sample{c, i, {c * 10.0 + i * 0.1, c * 10.0 - i * 0.1}});
    return ds;
}

int main() {
    TEST("FixedFolds renvoie exactement les plis donnes");
    {
        const FixedFolds splitter({Fold{{0, 1}, {2}}, Fold{{2}, {0, 1}}}, "fixe");
        const std::vector<Fold> folds = splitter.split({});
        CHECK(folds.size() == 2);
        CHECK(folds[0].test.size() == 1 && folds[1].test.size() == 2);
        CHECK(splitter.name() == "fixe");
    }

    TEST("Moyenne, ecart-type, min et max des taux par pli");
    {
        ProtocolResult r{"test", ConfusionMatrix(2), {0.5, 1.0, 1.0, 0.5}, 0, 0};
        CHECK_NEAR(r.meanFoldRate(), 0.75, 1e-12);
        CHECK_NEAR(r.stdFoldRate(), 0.25, 1e-12);  // ecart-type de {0.5, 1, 1, 0.5}
        CHECK_NEAR(r.minFoldRate(), 0.5, 1e-12);
        CHECK_NEAR(r.maxFoldRate(), 1.0, 1e-12);
        ProtocolResult single{"test", ConfusionMatrix(2), {0.8}, 0, 0};
        CHECK_NEAR(single.stdFoldRate(), 0.0, 1e-12);
    }

    TEST("k-NN pli par pli : meme matrice cumulee qu'evaluateKnn");
    {
        const Dataset ds = separatedDataset();
        const KnnConfig cfg{1, 2, NormalizationType::None};
        const StratifiedKFold twoFold(2);
        const ProtocolResult r = knnProtocolResult(ds, 2, cfg, twoFold);
        const ConfusionMatrix cumulated = evaluateKnn(ds, 2, cfg, twoFold);
        CHECK(r.protocol == "2-fold");
        CHECK(r.foldRates.size() == 2);
        CHECK(r.trainSize == 4 && r.testSize == 4);
        CHECK(r.confusion.total() == 8);
        for (int a = 1; a <= 2; ++a)
            for (int p = 1; p <= 2; ++p) CHECK(r.confusion.at(a, p) == cumulated.at(a, p));
        CHECK_NEAR(r.meanFoldRate(), 1.0, 1e-12);

        const ProtocolResult rl = knnProtocolResult(ds, 2, cfg, LeaveOneOut());
        CHECK(rl.foldRates.size() == 8);
        CHECK(rl.trainSize == 7 && rl.testSize == 1);
    }

    TEST("Vote pli par pli : 5 descripteurs identiques, aucune erreur");
    {
        const std::vector<Dataset> datasets(5, separatedDataset());
        const ProtocolResult r =
            voteProtocolResult(datasets, 2, uniformVoteConfig(1, 2, NormalizationType::None), StratifiedKFold(4));
        CHECK(r.foldRates.size() == 4);
        CHECK(r.confusion.total() == 8);
        CHECK_NEAR(r.confusion.recognitionRate(), 1.0, 1e-12);
    }

    return testSummary();
}
