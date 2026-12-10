// Splitter.cpp - Protocoles de test : decoupage apprentissage / test
#include "rf/protocol/Splitter.h"

#include <stdexcept>

namespace rf {

// Le pli i teste l'echantillon i et apprend sur tous les autres
std::vector<Fold> LeaveOneOut::split(const std::vector<Sample>& samples) const {
    const std::size_t n = samples.size();
    std::vector<Fold> folds(n);
    for (std::size_t i = 0; i < n; ++i) {
        folds[i].test.push_back(i);
        for (std::size_t j = 0; j < n; ++j)
            if (j != i) folds[i].train.push_back(j);
    }
    return folds;
}

StratifiedKFold::StratifiedKFold(int folds) : folds_(folds) {
    if (folds < 2) throw std::invalid_argument("StratifiedKFold : il faut au moins 2 plis");
}

// Le numero YYY de chaque echantillon decide de son pli. Comme toutes les classes
// ont les numeros 1 a 12, chaque pli contient autant de formes de chaque classe.
std::vector<Fold> StratifiedKFold::split(const std::vector<Sample>& samples) const {
    std::vector<Fold> folds(folds_);
    for (std::size_t i = 0; i < samples.size(); ++i) {
        // Pli ou cet echantillon est teste. Dans tous les autres plis, il sert a apprendre.
        const int f = (samples[i].index - 1) % folds_;
        for (int g = 0; g < folds_; ++g)
            (g == f ? folds[g].test : folds[g].train).push_back(i);
    }
    return folds;
}

std::string StratifiedKFold::name() const { return std::to_string(folds_) + "-fold"; }

// Prepare les donnees d'un pli : copie des echantillons puis normalisation
FoldData prepareFold(const std::vector<Sample>& samples, const Fold& fold,
                     NormalizationType normalization) {
    FoldData data;
    data.train.reserve(fold.train.size());
    data.test.reserve(fold.test.size());
    for (std::size_t i : fold.train) data.train.push_back(samples[i]);
    for (std::size_t i : fold.test) data.test.push_back(samples[i]);

    // fit() ne voit que l'apprentissage, puis on applique la meme transformation au test
    auto normalizer = makeNormalizer(normalization);
    normalizer->fit(data.train);
    normalizer->transform(data.train);
    normalizer->transform(data.test);
    return data;
}

}  // namespace rf
