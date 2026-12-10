// SvmClassifier.h - Classifieur SVM multi-classe (etape 2d, facultative)
//
// Le SVM (machine a vecteurs de support) cherche, pour chaque paire de classes,
// la frontiere qui laisse la plus grande marge possible entre les deux. Avec le
// noyau RBF, cette frontiere peut etre courbe. Pour plusieurs classes, on
// entraine un SVM par paire de classes ("un contre un") et ils votent.
//
// L'apprentissage est delegue a libsvm (third_party/libsvm, C.-C. Chang et
// C.-J. Lin, licence BSD). Ce fichier n'en depend pas : libsvm n'apparait que
// dans SvmClassifier.cpp (idiome "pimpl"), le reste du projet ne la voit pas.
#ifndef RF_CLASSIFICATION_SVM_CLASSIFIER_H
#define RF_CLASSIFICATION_SVM_CLASSIFIER_H

#include "rf/core/Sample.h"

#include <memory>
#include <string>
#include <vector>

namespace rf {

enum class SvmKernel {
    Linear,  // K(x, y) = x . y
    Rbf      // K(x, y) = exp(-gamma * ||x - y||^2)
};

struct SvmParams {
    SvmKernel kernel = SvmKernel::Rbf;
    double C = 1.0;      // cout d'une erreur d'apprentissage : grand C = marge plus etroite
    double gamma = 0.0;  // largeur du noyau RBF ; 0 = 1 / dimension (valeur par defaut de libsvm)
};

std::string svmParamsName(const SvmParams& params);  // ex. "RBF C=8 gamma=0.5"

class SvmClassifier {
public:
    explicit SvmClassifier(SvmParams params = {});
    ~SvmClassifier();
    SvmClassifier(SvmClassifier&&) noexcept;
    SvmClassifier& operator=(SvmClassifier&&) noexcept;
    SvmClassifier(const SvmClassifier&) = delete;
    SvmClassifier& operator=(const SvmClassifier&) = delete;

    // Entraine le SVM. Leve une exception si la base est vide, si les dimensions
    // different ou si les parametres sont invalides (C <= 0, gamma < 0).
    void fit(const std::vector<Sample>& training);

    // Classe predite (meme numerotation que les labels d'apprentissage)
    int predict(const FeatureVector& features) const;

    int supportVectorCount() const;  // nombre de vecteurs de support (0 avant fit)
    const SvmParams& params() const { return params_; }

private:
    struct Model;  // contient les structures de libsvm
    SvmParams params_;
    std::unique_ptr<Model> model_;
};

}  // namespace rf

#endif
