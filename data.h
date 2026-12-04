// data.h - Lecture des signatures SharvitB2 et normalisation
// Projet RF M1 - Etape 1 : lecture des donnees
#ifndef DATA_H
#define DATA_H

#include <string>
#include <vector>

// Un echantillon = une image sXXnYYY decrite par un vecteur caracteristique
struct Sample {
    int classe;              // XX : numero de classe (1..18)
    int numero;              // YYY : numero de l'echantillon dans la classe (1..12)
    std::vector<double> x;   // vecteur caracteristique
};

// Une methode (descripteur) = l'ensemble des echantillons decrits par cette methode
struct Dataset {
    std::string nom;              // "ART", "GFD", "SA", "YNG", "ZRK"
    int dim = 0;                  // dimension des vecteurs
    std::vector<Sample> samples;  // echantillons, tries par classe puis numero
};

// Descripteurs disponibles : nom, sous-dossier, extension des fichiers
struct DescripteurInfo {
    std::string nom, dossier, extension;
};
const std::vector<DescripteurInfo>& descripteurs();

// Lit les fichiers sXXnYYY.<ext> des classes 1..nbClasses (12 echantillons par classe).
// racine : dossier "=Signatures". Leve une exception si un fichier manque
// ou si les dimensions sont incoherentes.
Dataset chargerDescripteur(const std::string& racine, const DescripteurInfo& d,
                           int nbClasses = 18, int nbParClasse = 12);

// Charge les 5 descripteurs
std::vector<Dataset> chargerTous(const std::string& racine, int nbClasses = 18);

// ---------------------------------------------------------------------------
// Normalisation, composante par composante.
// Les parametres sont appris (fit) sur l'ensemble d'apprentissage uniquement,
// puis appliques (apply) a l'apprentissage ET au test, pour ne pas utiliser
// d'information sur les echantillons de test.
// ---------------------------------------------------------------------------
enum class TypeNorm { Aucune, MinMax, ZScore };

class Normaliseur {
public:
    explicit Normaliseur(TypeNorm t = TypeNorm::ZScore) : type(t) {}

    // Calcule les parametres (min/max ou moyenne/ecart-type) sur ces echantillons
    void fit(const std::vector<Sample>& apprentissage);

    // Applique la normalisation (sur place)
    void apply(std::vector<Sample>& echantillons) const;
    void apply(Sample& s) const;

private:
    TypeNorm type;
    std::vector<double> a, b;  // MinMax : a=min, b=max-min ; ZScore : a=moyenne, b=ecart-type
};

const char* nomNorm(TypeNorm t);

#endif
