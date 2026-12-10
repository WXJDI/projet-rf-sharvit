// Sample.h - Structures de donnees de base du projet
//
// Ce fichier ne depend d'aucun autre module : tous les autres (lecture,
// normalisation, distances, classifieurs...) s'appuient sur lui.
#ifndef RF_CORE_SAMPLE_H
#define RF_CORE_SAMPLE_H

#include <string>
#include <vector>

namespace rf {

// Un vecteur caracteristique : la forme decrite par une liste de nombres
using FeatureVector = std::vector<double>;

// Un echantillon correspond a une image sXXnYYY de la base SharvitB2
struct Sample {
    int label = 0;            // XX  : classe (1..18)
    int index = 0;            // YYY : numero de l'echantillon dans la classe (1..12)
    FeatureVector features;   // vecteur caracteristique calcule par un descripteur
};

// Un jeu de donnees contient tous les echantillons decrits par un seul descripteur
struct Dataset {
    std::string name;              // "ART", "GFD", "SA", "YNG", "ZRK"
    int dimension = 0;             // taille des vecteurs caracteristiques
    std::vector<Sample> samples;   // tries par classe puis par numero
};

}  // namespace rf

#endif
