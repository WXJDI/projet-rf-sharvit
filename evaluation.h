// evaluation.h - Matrice de confusion commune, metriques d'evaluation,
// evaluation de clustering (k-means) et courbes Precision/Rappel + AUC (K=12).
// Projet RF M1 - Etapes 3b et 3c (Binome B)
#ifndef EVALUATION_H
#define EVALUATION_H

#include <iosfwd>
#include <string>
#include <vector>

// Metriques pour une classe donnee (cf. Cours RF Chap. 2, slide 9-10)
struct MetriquesClasse {
    int classe = 0;       // numero de classe (1..C)
    int vp = 0;           // vrais positifs
    int fp = 0;           // faux positifs
    int fn = 0;           // faux negatifs
    int support = 0;      // nombre reel d'echantillons (vp + fn)
    double precision = 0.0;
    double rappel = 0.0;
    double f1 = 0.0;
};

// Resume global d'une matrice de confusion
struct MetriquesGlobales {
    int total = 0;
    int bienClasses = 0;
    double tauxReconnaissance = 0.0; // T_reco = bienClasses / total
    double tauxConfusion = 0.0;      // T_conf = 1 - T_reco
    double precisionMacro = 0.0;     // P = (1/C) * sum P_i
    double rappelMacro = 0.0;        // R = (1/C) * sum R_i
    double f1DepuisMacro = 0.0;      // 2 * P * R / (P + R) (formule du cours)
    double f1Macro = 0.0;            // (1/C) * sum F1_i
};

// ---------------------------------------------------------------------------
// Matrice de confusion commune (utilisable par k-NN, vote majoritaire, k-means)
// Convention du cours :
//   - lignes   = classe de reference (verite terrain, 1..nbClasses)
//   - colonnes = classe predite / estimee (1..nbClasses)
// ---------------------------------------------------------------------------
class MatriceConfusion {
public:
    explicit MatriceConfusion(int nbClasses);

    int nbClasses() const { return C_; }
    int total() const;

    // Ajoute une observation (classes indexees de 1 a nbClasses)
    void ajouter(int classeReelle, int classePredite);

    // Acces a une cellule (1..nbClasses)
    int at(int classeReelle, int classePredite) const;

    // Construit une matrice a partir de deux vecteurs alignes
    static MatriceConfusion construire(int nbClasses,
                                       const std::vector<int>& veriteTerrain,
                                       const std::vector<int>& predictions);

    double tauxReconnaissance() const;
    double tauxConfusion() const;
    MetriquesClasse metriquesClasse(int classe) const;
    MetriquesGlobales metriquesGlobales() const;

    void afficher(std::ostream& out, const std::string& titre = "") const;
    void exporterCSV(const std::string& chemin) const;

private:
    int C_;
    std::vector<std::vector<int>> mat_;

    void verifierClasse(int c, const char* contexte) const;
};

// ---------------------------------------------------------------------------
// Evaluation du clustering non supervise (k-means)
// ---------------------------------------------------------------------------
struct EvaluationClustering {
    int nbClusters = 0;
    int nbClasses = 0;
    double purete = 0.0;              // fraction bien classee par vote majoritaire par cluster
    double randIndex = 0.0;           // indice de Rand (RI)
    double adjustedRandIndex = 0.0;   // indice de Rand ajuste (ARI)
    double nmi = 0.0;                 // information mutuelle normalisee

    // Correspondance optimale cluster -> classe (1..nbClasses) par algorithme hongrois.
    // Si nbClusters > nbClasses, les clusters excedentaires prennent leur classe majoritaire.
    std::vector<int> correspondanceClusterClasse;

    // Matrice de contingence (lignes = clusters 0..k-1, colonnes = classes 1..C)
    std::vector<std::vector<int>> contingence;

    // Matrice de confusion C x C apres application de correspondanceClusterClasse
    MatriceConfusion matriceConfusion;
};

// Evalue une partition en clusters (0..nbClusters-1) face a la verite terrain (1..nbClasses)
EvaluationClustering evaluerClustering(int nbClusters,
                                       int nbClasses,
                                       const std::vector<int>& clusters,
                                       const std::vector<int>& veriteTerrain);

void afficherEvaluationClustering(std::ostream& out,
                                  const EvaluationClustering& eval,
                                  const std::string& titre = "");

// ---------------------------------------------------------------------------
// Courbe Precision / Rappel et AUC pour requetes ordonnees (K = 12)
// Conforme a CoursRF2-Poly-1S.pdf (slides 12-14)
// ---------------------------------------------------------------------------
struct PointPR {
    int rang = 0;          // i dans 1..K
    double rappel = 0.0;   // moyenne sur toutes les requetes
    double precision = 0.0;
};

struct ResultatPR {
    int K = 12;
    int nbRequetes = 0;
    std::vector<PointPR> courbe;       // points (rang i, rappel_i, precision_i)
    double aucTrapezes = 0.0;          // aire sous la courbe (R_i, P_i) sur [0, R_K]
    double aucNormalisee = 0.0;        // aucTrapezes / R_K (ou 0 si R_K == 0)
    double map = 0.0;                  // Mean Average Precision sur les K rangs
    double precisionFinale = 0.0;      // precision au rang K
    double rappelFinal = 0.0;          // rappel au rang K
    double f1Finale = 0.0;             // F1 au rang K
};

// Calcule la courbe P/R moyenne sur un ensemble de requetes.
// Pour chaque requete q :
//   - classeRequete[q] est la classe de la requete (1..C)
//   - classesCandidats[q] contient les classes des K meilleurs candidats tries par rang
//   - nbPertinentsParRequete[q] est le nombre total N_u d'elements pertinents dans la base
//     (ex. 11 en Leave-One-Out sur SharvitB2 qui compte 12 echantillons par classe)
ResultatPR calculerCourbePR(const std::vector<int>& classeRequete,
                            const std::vector<std::vector<int>>& classesCandidats,
                            const std::vector<int>& nbPertinentsParRequete,
                            int K = 12);

void exporterCourbePRCSV(const std::string& chemin, const ResultatPR& res);

#endif
