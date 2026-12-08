// Normalizer.cpp - Normalisation des vecteurs caracteristiques
#include "rf/preprocessing/Normalizer.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace rf {

// En dessous de ce seuil, une composante est consideree comme constante.
// Composantes quasi constantes : 1er coefficient de SA (~ 1 +/- 1e-5), derniere
// composante nulle d'ART. Seuil 1e-4 pour ne pas amplifier le bruit d'arrondi.
static constexpr double kEpsilon = 1e-4;

// Formule commune aux deux normalisations : (x - a) / b.
// Une composante constante est mise a 0 : elle n'apporte aucune information
// pour distinguer les classes.
static void scale(Sample& sample, const std::vector<double>& offset,
                  const std::vector<double>& divisor) {
    if (sample.features.size() != divisor.size())
        throw std::runtime_error(
            "Normalizer::transform appele sans fit() ou avec une dimension incompatible");
    for (size_t j = 0; j < sample.features.size(); ++j)
        sample.features[j] = divisor[j] > kEpsilon ? (sample.features[j] - offset[j]) / divisor[j]
                                                   : 0.0;
}

void Normalizer::transform(std::vector<Sample>& samples) const {
    for (auto& s : samples) transform(s);
}

// ---------------------------------------------------------------------------
void MinMaxNormalizer::fit(const std::vector<Sample>& training) {
    min_.clear();
    range_.clear();
    if (training.empty()) return;
    const size_t dim = training[0].features.size();

    for (size_t j = 0; j < dim; ++j) {
        double lo = training[0].features[j], hi = lo;
        for (const auto& s : training) {
            lo = std::min(lo, s.features[j]);
            hi = std::max(hi, s.features[j]);
        }
        min_.push_back(lo);
        range_.push_back(hi - lo);
    }
}

void MinMaxNormalizer::transform(Sample& sample) const { scale(sample, min_, range_); }

// ---------------------------------------------------------------------------
void ZScoreNormalizer::fit(const std::vector<Sample>& training) {
    mean_.clear();
    stdDev_.clear();
    if (training.empty()) return;
    const size_t dim = training[0].features.size();
    const double n = static_cast<double>(training.size());

    for (size_t j = 0; j < dim; ++j) {
        double mean = 0;
        for (const auto& s : training) mean += s.features[j];
        mean /= n;

        double variance = 0;
        for (const auto& s : training) {
            const double d = s.features[j] - mean;
            variance += d * d;
        }
        mean_.push_back(mean);
        stdDev_.push_back(std::sqrt(variance / n));
    }
}

void ZScoreNormalizer::transform(Sample& sample) const { scale(sample, mean_, stdDev_); }

// ---------------------------------------------------------------------------
std::unique_ptr<Normalizer> makeNormalizer(NormalizationType type) {
    switch (type) {
        case NormalizationType::MinMax: return std::make_unique<MinMaxNormalizer>();
        case NormalizationType::ZScore: return std::make_unique<ZScoreNormalizer>();
        default:                        return std::make_unique<IdentityNormalizer>();
    }
}

std::string normalizationName(NormalizationType type) { return makeNormalizer(type)->name(); }

}  // namespace rf
