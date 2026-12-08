// main.cpp - Programme principal du projet RF (base SharvitB2)
//
// Pour l'instant : lecture des 5 descripteurs et verification de la
// normalisation. Les experiences (k-NN, vote, k-means) seront ajoutees ici.
//
// Compilation : make          Execution : make run
//   ou directement : build/rf [dossier_Signatures] [nbClasses]
#include "rf/io/DescriptorLoader.h"
#include "rf/preprocessing/Normalizer.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

using namespace rf;

// Affiche le min et le max de toutes les composantes d'un jeu de donnees
static void printRange(const std::string& title, const Dataset& dataset) {
    double lo = 1e300, hi = -1e300;
    for (const auto& s : dataset.samples)
        for (double v : s.features) {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
    std::printf("  %-10s min=%-12.4g max=%-12.4g\n", title.c_str(), lo, hi);
}

int main(int argc, char** argv) {
    const std::string root = argc > 1 ? argv[1] : "data/=SharvitB2/=Signatures";
    const int classCount = argc > 2 ? std::atoi(argv[2]) : 6;  // 6 premieres classes par defaut

    try {
        const DescriptorLoader loader(root);
        const std::vector<Dataset> datasets = loader.loadAll(classCount);
        std::printf("Lecture de %d classes x 12 echantillons\n\n", classCount);

        for (const auto& dataset : datasets) {
            std::printf("%s : %zu echantillons, dimension %d\n", dataset.name.c_str(),
                        dataset.samples.size(), dataset.dimension);
            printRange("brut", dataset);

            // Ici on normalise toute la base pour verifier ;
            // dans les experiences, fit() se fera sur l'apprentissage seul.
            for (auto type : {NormalizationType::MinMax, NormalizationType::ZScore}) {
                Dataset copy = dataset;
                auto normalizer = makeNormalizer(type);
                normalizer->fit(copy.samples);
                normalizer->transform(copy.samples);
                printRange(normalizer->name(), copy);
            }
            std::printf("\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Erreur : %s\n", e.what());
        return 1;
    }
    return 0;
}
