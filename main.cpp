// main.cpp - Etape 1 : lecture et normalisation des donnees SharvitB2
// Compilation : g++ -std=c++17 -O2 -Wall -static main.cpp data.cpp knn.cpp -o rf
//   (-static : evite l'erreur de DLL libstdc++ au lancement sous Windows/MinGW)
// Execution   : ./rf [dossier_Signatures] [nbClasses]
#include "data.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>

// Affiche le min et le max de toutes les composantes du descripteur
static void resume(const char* titre, const Dataset& ds) {
    double mn = 1e300, mx = -1e300;
    for (const auto& s : ds.samples)
        for (double v : s.x) { mn = std::min(mn, v); mx = std::max(mx, v); }
    std::printf("  %-10s min=%-12.4g max=%-12.4g\n", titre, mn, mx);
}

int main(int argc, char** argv) {
    std::string racine = argc > 1 ? argv[1] : "data/=SharvitB2/=Signatures";
    int nbClasses = argc > 2 ? std::atoi(argv[2]) : 6;  // 6 premieres classes par defaut

    try {
        std::vector<Dataset> tous = chargerTous(racine, nbClasses);
        std::printf("Lecture de %d classes x 12 echantillons\n\n", nbClasses);

        for (auto& ds : tous) {
            std::printf("%s : %zu echantillons, dimension %d\n",
                        ds.nom.c_str(), ds.samples.size(), ds.dim);
            resume("brut", ds);

            // Ici on normalise sur toute la base pour verifier ;
            // dans les experiences, fit() se fera sur l'apprentissage seul.
            for (TypeNorm t : {TypeNorm::MinMax, TypeNorm::ZScore}) {
                Dataset copie = ds;
                Normaliseur norm(t);
                norm.fit(copie.samples);
                norm.apply(copie.samples);
                resume(nomNorm(t), copie);
            }
            std::printf("\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Erreur : %s\n", e.what());
        return 1;
    }
    return 0;
}
