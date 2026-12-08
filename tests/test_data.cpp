// test_data.cpp - Tests de la lecture des donnees et de la normalisation
//
// Lit la vraie base (data/=SharvitB2/=Signatures). Si elle n'est pas presente,
// la partie lecture est ignoree (SKIP) au lieu d'echouer.
#include "check.h"
#include "rf/io/DescriptorLoader.h"
#include "rf/preprocessing/Normalizer.h"

#include <filesystem>
#include <string>
#include <utility>

using namespace rf;

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "data/=SharvitB2/=Signatures";

    TEST("normalisation : transform sans fit() est refuse");
    ZScoreNormalizer notFitted;
    Sample s{1, 1, {1.0, 2.0}};
    CHECK_THROWS(notFitted.transform(s));

    if (!std::filesystem::exists(root)) {
        std::printf("[SKIP] base absente (%s) : tests de lecture ignores\n", root.c_str());
        return testSummary();
    }

    TEST("lecture des 1080 fichiers (5 descripteurs x 18 classes x 12)");
    const std::vector<Dataset> all = DescriptorLoader(root).loadAll(18);
    CHECK(all.size() == 5);
    const int expectedDims[5] = {36, 100, 20, 29, 18};  // ART, GFD, SA, YNG, ZRK
    for (int i = 0; i < 5; ++i) {
        CHECK(all[i].samples.size() == 216);
        CHECK(all[i].dimension == expectedDims[i]);
    }

    TEST("composantes quasi constantes mises a 0 (SA col 0, ART col 35)");
    for (auto type : {NormalizationType::MinMax, NormalizationType::ZScore}) {
        for (auto [descriptor, column] : {std::pair{2, 0}, std::pair{0, 35}}) {
            Dataset ds = all[descriptor];
            auto normalizer = makeNormalizer(type);
            normalizer->fit(ds.samples);
            normalizer->transform(ds.samples);
            bool allZero = true;
            for (const auto& sample : ds.samples)
                if (std::fabs(sample.features[column]) > 1e-12) allZero = false;
            CHECK(allZero);
        }
    }

    return testSummary();
}
