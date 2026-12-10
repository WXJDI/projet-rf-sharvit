// Splitter.h - Protocoles de test : decoupage apprentissage / test
//
// Un protocole decoupe les echantillons en plusieurs "plis" (folds). Chaque pli
// dit quels echantillons servent a apprendre et lesquels servent a tester.
// Les evaluations (k-NN, vote, k-means) recoivent un Splitter sans savoir
// lequel : comparer les protocoles (etape 4a) revient a changer d'objet.
#ifndef RF_PROTOCOL_SPLITTER_H
#define RF_PROTOCOL_SPLITTER_H

#include "rf/core/Sample.h"
#include "rf/preprocessing/Normalizer.h"

#include <cstddef>
#include <string>
#include <vector>

namespace rf {

// Un pli : positions (dans le vecteur d'echantillons) d'apprentissage et de test.
// Les positions sont dans l'ordre d'origine des echantillons.
struct Fold {
    std::vector<std::size_t> train;
    std::vector<std::size_t> test;
};

// Interface commune
class Splitter {
public:
    virtual ~Splitter() = default;
    virtual std::vector<Fold> split(const std::vector<Sample>& samples) const = 0;
    virtual std::string name() const = 0;
};

// Leave-One-Out : N plis, chaque echantillon est teste seul contre tous les autres
class LeaveOneOut : public Splitter {
public:
    std::vector<Fold> split(const std::vector<Sample>& samples) const override;
    std::string name() const override { return "LOO"; }
};

// Validation croisee stratifiee en n plis : le pli f teste les echantillons de
// numero YYY tels que (YYY - 1) % n == f, dans toutes les classes. Chaque classe
// est donc representee de la meme facon en apprentissage et en test.
// Avec 12 echantillons par classe, on a 6/6 (apprentissage/test) pour n = 2,
// 9/3 pour n = 4 et 10/2 pour n = 6.
class StratifiedKFold : public Splitter {
public:
    explicit StratifiedKFold(int folds);  // leve une exception si folds < 2
    std::vector<Fold> split(const std::vector<Sample>& samples) const override;
    std::string name() const override;
    int folds() const { return folds_; }

private:
    int folds_;
};

// Les echantillons d'un pli, prets a l'emploi
struct FoldData {
    std::vector<Sample> train;
    std::vector<Sample> test;
};

// Extrait les echantillons d'un pli puis normalise : la normalisation est
// apprise sur l'apprentissage seul et appliquee aux deux ensembles.
FoldData prepareFold(const std::vector<Sample>& samples, const Fold& fold,
                     NormalizationType normalization);

}  // namespace rf

#endif
