// SvmClassifier.cpp - Adaptateur entre nos Sample et libsvm
#include "rf/classification/SvmClassifier.h"

#include "libsvm/svm.h"

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace rf {

namespace {

// libsvm affiche sa progression sur la sortie standard : on la fait taire
void quiet(const char*) {}

struct SilenceLibsvm {
    SilenceLibsvm() { svm_set_print_string_function(&quiet); }
};

// Format de libsvm : une liste de (index, valeur), indices a partir de 1,
// terminee par un element d'index -1
std::vector<svm_node> toNodes(const FeatureVector& features) {
    std::vector<svm_node> nodes(features.size() + 1);
    for (size_t j = 0; j < features.size(); ++j) {
        nodes[j].index = static_cast<int>(j) + 1;
        nodes[j].value = features[j];
    }
    nodes.back().index = -1;
    nodes.back().value = 0.0;
    return nodes;
}

}  // namespace

// Le modele libsvm garde des pointeurs vers les vecteurs d'apprentissage
// (ses vecteurs de support) : on conserve donc ces donnees aussi longtemps que lui.
struct SvmClassifier::Model {
    std::vector<std::vector<svm_node>> nodes;
    std::vector<svm_node*> rows;
    std::vector<double> labels;
    svm_problem problem{};
    svm_parameter parameter{};
    svm_model* model = nullptr;
    size_t dimension = 0;

    ~Model() {
        if (model) svm_free_and_destroy_model(&model);
    }
};

std::string svmParamsName(const SvmParams& params) {
    std::ostringstream s;
    if (params.kernel == SvmKernel::Linear) {
        s << "lineaire C=" << params.C;
    } else {
        s << "RBF C=" << params.C << " gamma=";
        if (params.gamma > 0) s << params.gamma;
        else s << "1/d";
    }
    return s.str();
}

SvmClassifier::SvmClassifier(SvmParams params) : params_(params) {
    if (!(params_.C > 0)) throw std::invalid_argument("SvmClassifier : C doit etre > 0");
    if (params_.gamma < 0) throw std::invalid_argument("SvmClassifier : gamma doit etre >= 0");
}

SvmClassifier::~SvmClassifier() = default;
SvmClassifier::SvmClassifier(SvmClassifier&&) noexcept = default;
SvmClassifier& SvmClassifier::operator=(SvmClassifier&&) noexcept = default;

void SvmClassifier::fit(const std::vector<Sample>& training) {
    static const SilenceLibsvm silence;
    if (training.empty()) throw std::invalid_argument("SvmClassifier::fit : base d'apprentissage vide");

    auto m = std::make_unique<Model>();
    m->dimension = training.front().features.size();
    if (m->dimension == 0) throw std::invalid_argument("SvmClassifier::fit : vecteurs vides");

    // Conversion des echantillons au format de libsvm
    m->nodes.reserve(training.size());
    for (const Sample& s : training) {
        if (s.features.size() != m->dimension)
            throw std::invalid_argument("SvmClassifier::fit : dimensions differentes");
        m->nodes.push_back(toNodes(s.features));
        m->labels.push_back(static_cast<double>(s.label));
    }
    for (auto& row : m->nodes) m->rows.push_back(row.data());

    m->problem.l = static_cast<int>(training.size());
    m->problem.y = m->labels.data();
    m->problem.x = m->rows.data();

    // Reglages de libsvm : classification C-SVC avec le noyau choisi.
    // Les autres valeurs sont celles que libsvm prend par defaut.
    svm_parameter& p = m->parameter;
    p.svm_type = C_SVC;
    p.kernel_type = (params_.kernel == SvmKernel::Linear) ? LINEAR : RBF;
    p.degree = 3;
    p.gamma = params_.gamma > 0 ? params_.gamma : 1.0 / static_cast<double>(m->dimension);
    p.coef0 = 0;
    p.cache_size = 100;  // taille du cache en Mo
    p.eps = 1e-3;
    p.C = params_.C;
    p.nr_weight = 0;
    p.weight_label = nullptr;
    p.weight = nullptr;
    p.nu = 0.5;
    p.p = 0.1;
    p.shrinking = 1;
    p.probability = 0;  // sans estimation de probabilite : apprentissage deterministe

    if (const char* error = svm_check_parameter(&m->problem, &p))
        throw std::invalid_argument(std::string("SvmClassifier::fit : ") + error);

    m->model = svm_train(&m->problem, &p);
    model_ = std::move(m);
}

int SvmClassifier::predict(const FeatureVector& features) const {
    if (!model_) throw std::logic_error("SvmClassifier::predict : appeler fit() d'abord");
    if (features.size() != model_->dimension)
        throw std::invalid_argument("SvmClassifier::predict : dimension differente de l'apprentissage");
    const std::vector<svm_node> query = toNodes(features);
    // svm_predict renvoie la classe sous forme de double, on l'arrondit en entier
    return static_cast<int>(std::lround(svm_predict(model_->model, query.data())));
}

int SvmClassifier::supportVectorCount() const {
    return model_ ? svm_get_nr_sv(model_->model) : 0;
}

}  // namespace rf
