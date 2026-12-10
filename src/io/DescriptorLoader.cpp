// DescriptorLoader.cpp - Lecture des fichiers de signatures SharvitB2
#include "rf/io/DescriptorLoader.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace fs = std::filesystem;

namespace rf {

const std::vector<DescriptorInfo>& knownDescriptors() {
    // Noms des sous-dossiers et extensions tels que fournis dans l'archive
    static const std::vector<DescriptorInfo> registry = {
        {"ART", "=ART",      ".art"},
        {"GFD", "=GFD",      ".gfd"},
        {"SA",  "=SA",       ".sa"},
        {"YNG", "=Yang",     ".yng"},
        {"ZRK", "=Zernike7", ".zrk.txt"},
    };
    return registry;
}

const DescriptorInfo& findDescriptor(const std::string& name) {
    for (const auto& d : knownDescriptors())
        if (d.name == name) return d;
    throw std::invalid_argument("Descripteur inconnu : " + name);
}

// Lit tous les nombres d'un fichier (un par ligne, lignes vides ignorees)
static FeatureVector readFeatureFile(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Impossible d'ouvrir " + path);
    FeatureVector values;
    double value;
    while (file >> value) values.push_back(value);
    if (!file.eof()) throw std::runtime_error("Valeur non numerique dans " + path);
    return values;
}

// Chemin du fichier d'un echantillon. L'archive contient des noms mal formes
// (ex. s05n011.zrkt.txt) : si le nom attendu n'existe pas, on cherche un
// fichier commencant par "sXXnYYY.".
static std::string samplePath(const std::string& folder, const std::string& stem,
                              const std::string& extension) {
    std::string path = folder + "/" + stem + extension;
    if (fs::exists(path)) return path;

    const std::string prefix = stem + ".";
    for (const auto& entry : fs::directory_iterator(folder))
        if (entry.path().filename().string().rfind(prefix, 0) == 0)
            return entry.path().string();
    return path;  // introuvable : readFeatureFile signalera l'erreur
}

DescriptorLoader::DescriptorLoader(std::string root, int samplesPerClass)
    : root_(std::move(root)), samplesPerClass_(samplesPerClass) {}

// Lit les fichiers de chaque classe et verifie qu'ils ont tous la meme dimension
Dataset DescriptorLoader::load(const DescriptorInfo& descriptor, int classCount) const {
    Dataset dataset;
    dataset.name = descriptor.name;
    const std::string folder = root_ + "/" + descriptor.folder;
    char stem[32];

    for (int label = 1; label <= classCount; ++label) {
        for (int index = 1; index <= samplesPerClass_; ++index) {
            // Nom de fichier : s01n001, s12n010, ...
            std::snprintf(stem, sizeof stem, "s%02dn%03d", label, index);
            const std::string path = samplePath(folder, stem, descriptor.extension);

            Sample sample{label, index, readFeatureFile(path)};
            if (sample.features.empty()) throw std::runtime_error("Fichier vide : " + path);

            const int dim = static_cast<int>(sample.features.size());
            if (dataset.dimension == 0) dataset.dimension = dim;
            else if (dim != dataset.dimension)
                throw std::runtime_error("Dimension incoherente dans " + path);

            dataset.samples.push_back(std::move(sample));
        }
    }
    return dataset;
}

std::vector<Dataset> DescriptorLoader::loadAll(int classCount) const {
    std::vector<Dataset> all;
    for (const auto& d : knownDescriptors()) all.push_back(load(d, classCount));
    return all;
}

// On part du premier descripteur et on ajoute a la suite les composantes des autres
Dataset concatenate(const std::vector<Dataset>& datasets, const std::string& name) {
    if (datasets.empty()) throw std::invalid_argument("concatenate : aucun descripteur");
    Dataset result;
    result.name = name;
    result.samples = datasets.front().samples;
    result.dimension = datasets.front().dimension;
    for (size_t d = 1; d < datasets.size(); ++d) {
        const Dataset& other = datasets[d];
        if (other.samples.size() != result.samples.size())
            throw std::invalid_argument("concatenate : nombres d'echantillons differents");
        for (size_t i = 0; i < result.samples.size(); ++i) {
            Sample& s = result.samples[i];
            const Sample& o = other.samples[i];
            if (s.label != o.label || s.index != o.index)
                throw std::invalid_argument("concatenate : echantillons desalignes");
            s.features.insert(s.features.end(), o.features.begin(), o.features.end());
        }
        result.dimension += other.dimension;
    }
    return result;
}

}  // namespace rf
