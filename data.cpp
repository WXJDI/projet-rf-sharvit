// data.cpp - Lecture des signatures SharvitB2 et normalisation
#include "data.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;

const std::vector<DescripteurInfo>& descripteurs() {
    // Noms des sous-dossiers et extensions tels que fournis dans l'archive
    static const std::vector<DescripteurInfo> d = {
        {"ART", "=ART",      ".art"},
        {"GFD", "=GFD",      ".gfd"},
        {"SA",  "=SA",       ".sa"},
        {"YNG", "=Yang",     ".yng"},
        {"ZRK", "=Zernike7", ".zrk.txt"},
    };
    return d;
}

// Lit tous les nombres d'un fichier (un par ligne, lignes vides ignorees)
static std::vector<double> lireFichier(const std::string& chemin) {
    std::ifstream f(chemin);
    if (!f) throw std::runtime_error("Impossible d'ouvrir " + chemin);
    std::vector<double> v;
    double val;
    while (f >> val) v.push_back(val);
    if (!f.eof()) throw std::runtime_error("Valeur non numerique dans " + chemin);
    return v;
}

Dataset chargerDescripteur(const std::string& racine, const DescripteurInfo& d,
                           int nbClasses, int nbParClasse) {
    Dataset ds;
    ds.nom = d.nom;
    char nomFichier[32];
    for (int c = 1; c <= nbClasses; ++c) {
        for (int n = 1; n <= nbParClasse; ++n) {
            // Nom de fichier : s01n001.art, s12n010.gfd, ...
            std::snprintf(nomFichier, sizeof nomFichier, "s%02dn%03d", c, n);
            std::string dossier = racine + "/" + d.dossier;
            std::string chemin = dossier + "/" + nomFichier + d.extension;
            if (!fs::exists(chemin)) {
                // L'archive contient des noms mal formes (ex. s05n011.zrkt.txt) :
                // on cherche alors un fichier commencant par "sXXnYYY."
                std::string prefixe = std::string(nomFichier) + ".";
                for (const auto& e : fs::directory_iterator(dossier))
                    if (e.path().filename().string().rfind(prefixe, 0) == 0) {
                        chemin = e.path().string();
                        break;
                    }
            }

            Sample s{c, n, lireFichier(chemin)};
            if (s.x.empty()) throw std::runtime_error("Fichier vide : " + chemin);
            if (ds.dim == 0) ds.dim = (int)s.x.size();
            else if ((int)s.x.size() != ds.dim)
                throw std::runtime_error("Dimension incoherente dans " + chemin);
            ds.samples.push_back(std::move(s));
        }
    }
    return ds;
}

std::vector<Dataset> chargerTous(const std::string& racine, int nbClasses) {
    std::vector<Dataset> tous;
    for (const auto& d : descripteurs()) tous.push_back(chargerDescripteur(racine, d, nbClasses));
    return tous;
}

// ---------------------------------------------------------------------------
// Normalisation
// ---------------------------------------------------------------------------
void Normaliseur::fit(const std::vector<Sample>& app) {
    a.clear(); b.clear();
    if (app.empty() || type == TypeNorm::Aucune) return;
    const size_t dim = app[0].x.size();
    const double N = (double)app.size();
    a.assign(dim, 0.0);
    b.assign(dim, 0.0);

    for (size_t j = 0; j < dim; ++j) {
        if (type == TypeNorm::MinMax) {
            double mn = app[0].x[j], mx = app[0].x[j];
            for (const auto& s : app) { mn = std::min(mn, s.x[j]); mx = std::max(mx, s.x[j]); }
            a[j] = mn;
            b[j] = mx - mn;
        } else {  // ZScore
            double m = 0;
            for (const auto& s : app) m += s.x[j];
            m /= N;
            double var = 0;
            for (const auto& s : app) var += (s.x[j] - m) * (s.x[j] - m);
            a[j] = m;
            b[j] = std::sqrt(var / N);
        }
    }
}

void Normaliseur::apply(Sample& s) const {
    if (type == TypeNorm::Aucune) return;
    if (s.x.size() != b.size()) {
        throw std::runtime_error("Normaliseur::apply appele sans fit() ou avec une dimension incompatible");
    }
    for (size_t j = 0; j < s.x.size(); ++j) {
        // Composante quasi constante (ex. 1er coefficient de SA ~ 1 +/- 1e-5, ou derniere
        // composante nulle d'ART) : seuil 1e-4 pour eviter d'amplifier le bruit d'arrondi.
        s.x[j] = (b[j] > 1e-4) ? (s.x[j] - a[j]) / b[j] : 0.0;
    }
}

void Normaliseur::apply(std::vector<Sample>& v) const {
    for (auto& s : v) apply(s);
}

const char* nomNorm(TypeNorm t) {
    switch (t) {
        case TypeNorm::Aucune: return "aucune";
        case TypeNorm::MinMax: return "min-max";
        default:               return "z-score";
    }
}
