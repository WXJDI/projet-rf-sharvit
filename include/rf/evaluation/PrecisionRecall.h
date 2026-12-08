// PrecisionRecall.h - Courbe Precision / Rappel et AUC pour des requetes ordonnees (etape 3c)
//
// Mode "recherche" (CoursRF2, slides 12-14) : pour chaque requete, on ordonne
// les candidats du plus proche au plus loin et on regarde les K premiers.
// Au rang i : precision = pertinents trouves / i, rappel = pertinents trouves / N_u.
#ifndef RF_EVALUATION_PRECISION_RECALL_H
#define RF_EVALUATION_PRECISION_RECALL_H

#include <string>
#include <vector>

namespace rf {

struct PrecisionRecallPoint {
    int rank = 0;            // i dans 1..K
    double recall = 0.0;     // moyenne sur toutes les requetes
    double precision = 0.0;
};

struct PrecisionRecallResult {
    int K = 12;
    int queryCount = 0;
    std::vector<PrecisionRecallPoint> curve;  // points (rang i, rappel_i, precision_i)
    double aucTrapezoid = 0.0;   // aire sous la courbe (R_i, P_i) sur [0, R_K]
    double aucNormalized = 0.0;  // aucTrapezoid / R_K (0 si R_K == 0)
    double map = 0.0;            // Mean Average Precision sur les K rangs
    double finalPrecision = 0.0; // precision au rang K
    double finalRecall = 0.0;    // rappel au rang K
    double finalF1 = 0.0;        // F1 au rang K
};

// Calcule la courbe P/R moyenne sur un ensemble de requetes. Pour chaque requete q :
//   - queryLabels[q] est la classe de la requete (1..C)
//   - candidateLabels[q] contient les classes des K meilleurs candidats, tries par rang
//   - relevantCounts[q] est le nombre total N_u d'elements pertinents dans la base
//     (ex. 11 en Leave-One-Out sur SharvitB2, qui compte 12 echantillons par classe)
PrecisionRecallResult computePrecisionRecall(const std::vector<int>& queryLabels,
                                             const std::vector<std::vector<int>>& candidateLabels,
                                             const std::vector<int>& relevantCounts, int K = 12);

void exportPrecisionRecallCsv(const std::string& path, const PrecisionRecallResult& result);

}  // namespace rf

#endif
