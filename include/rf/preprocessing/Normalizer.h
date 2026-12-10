// Normalizer.h - Normalisation des vecteurs caracteristiques
//
// Toutes les normalisations ont les memes fonctions fit et transform. Le reste
// du code manipule un Normalizer sans savoir lequel c'est (patron Strategie).
// Pour ajouter une methode, il suffit d'ecrire une nouvelle classe.
//
// Regle importante : fit() s'appelle seulement sur l'ensemble d'apprentissage,
// puis transform() s'applique a l'apprentissage et au test. Sinon on utiliserait
// des informations sur le test, ce qui fausserait l'evaluation.
#ifndef RF_PREPROCESSING_NORMALIZER_H
#define RF_PREPROCESSING_NORMALIZER_H

#include "rf/core/Sample.h"

#include <memory>
#include <string>
#include <vector>

namespace rf {

// Interface commune
class Normalizer {
public:
    virtual ~Normalizer() = default;

    // Apprend les parametres (min/max, moyenne/ecart-type...) sur ces echantillons
    virtual void fit(const std::vector<Sample>& training) = 0;

    // Normalise un echantillon (sur place)
    virtual void transform(Sample& sample) const = 0;

    // Normalise tous les echantillons (sur place)
    void transform(std::vector<Sample>& samples) const;

    virtual std::string name() const = 0;
};

// Aucune normalisation : sert de reference dans les experiences
class IdentityNormalizer : public Normalizer {
public:
    void fit(const std::vector<Sample>&) override {}
    void transform(Sample&) const override {}
    std::string name() const override { return "aucune"; }
};

// Ramene chaque composante dans [0, 1] : (x - min) / (max - min)
class MinMaxNormalizer : public Normalizer {
public:
    void fit(const std::vector<Sample>& training) override;
    void transform(Sample& sample) const override;
    std::string name() const override { return "min-max"; }

private:
    std::vector<double> min_, range_;
};

// Centre-reduit chaque composante : (x - moyenne) / ecart-type
class ZScoreNormalizer : public Normalizer {
public:
    void fit(const std::vector<Sample>& training) override;
    void transform(Sample& sample) const override;
    std::string name() const override { return "z-score"; }

private:
    std::vector<double> mean_, stdDev_;
};

// Cree la normalisation qui correspond au type demande
enum class NormalizationType { None, MinMax, ZScore };
std::unique_ptr<Normalizer> makeNormalizer(NormalizationType type);

// Nom affichable d'un type de normalisation : "aucune", "min-max", "z-score"
std::string normalizationName(NormalizationType type);

}  // namespace rf

#endif
