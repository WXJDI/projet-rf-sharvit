// DescriptorLoader.h - Lecture des fichiers de signatures SharvitB2
//
// Les descripteurs disponibles sont declares a un seul endroit (le
// "registre" knownDescriptors). Ajouter un descripteur = ajouter une ligne,
// sans toucher au reste du code.
#ifndef RF_IO_DESCRIPTOR_LOADER_H
#define RF_IO_DESCRIPTOR_LOADER_H

#include "rf/core/Sample.h"

#include <string>
#include <vector>

namespace rf {

// Comment trouver les fichiers d'un descripteur dans l'archive
struct DescriptorInfo {
    std::string name;       // nom court : "ART"
    std::string folder;     // sous-dossier de =Signatures : "=ART"
    std::string extension;  // extension des fichiers : ".art"
};

// Registre des 5 descripteurs fournis avec la base
const std::vector<DescriptorInfo>& knownDescriptors();

// Recherche un descripteur par son nom ("ART", "GFD"...). Leve une exception s'il est inconnu.
const DescriptorInfo& findDescriptor(const std::string& name);

class DescriptorLoader {
public:
    // root : chemin du dossier "=Signatures"
    explicit DescriptorLoader(std::string root, int samplesPerClass = 12);

    // Lit les fichiers sXXnYYY.<ext> des classes 1..classCount.
    // Leve une exception si un fichier manque ou si les dimensions sont incoherentes.
    Dataset load(const DescriptorInfo& descriptor, int classCount) const;

    // Charge les 5 descripteurs du registre
    std::vector<Dataset> loadAll(int classCount) const;

private:
    std::string root_;
    int samplesPerClass_;
};

}  // namespace rf

#endif
