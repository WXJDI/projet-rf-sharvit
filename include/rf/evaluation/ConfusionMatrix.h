// ConfusionMatrix.h - Matrice de confusion commune et metriques (etape 3b)
//
// Utilisable par toutes les approches (k-NN, vote majoritaire, k-means).
// Convention du cours (CoursRF2, chap. 2) :
//   - lignes   = classe de reference (verite terrain, 1..classCount)
//   - colonnes = classe predite (1..classCount)
#ifndef RF_EVALUATION_CONFUSION_MATRIX_H
#define RF_EVALUATION_CONFUSION_MATRIX_H

#include <iosfwd>
#include <string>
#include <vector>

namespace rf {

// Metriques d'une classe (voir CoursRF2, slides 9 et 10)
struct ClassMetrics {
    int label = 0;           // numero de classe (1..C)
    int truePositives = 0;   // VP : bien reconnus
    int falsePositives = 0;  // FP : autres classes predites comme celle-ci
    int falseNegatives = 0;  // FN : echantillons de cette classe predits ailleurs
    int support = 0;         // nombre reel d'echantillons (VP + FN)
    double precision = 0.0;  // VP / (VP + FP)
    double recall = 0.0;     // VP / (VP + FN)
    double f1 = 0.0;         // 2 P R / (P + R)
};

// Resume global d'une matrice de confusion
struct GlobalMetrics {
    int total = 0;
    int correct = 0;
    double recognitionRate = 0.0;  // T_reco = correct / total
    double confusionRate = 0.0;    // T_conf = 1 - T_reco
    double macroPrecision = 0.0;   // P = (1/C) somme des P_i
    double macroRecall = 0.0;      // R = (1/C) somme des R_i
    double f1FromMacro = 0.0;      // 2 P R / (P + R) (formule du cours)
    double macroF1 = 0.0;          // (1/C) somme des F1_i
};

class ConfusionMatrix {
public:
    explicit ConfusionMatrix(int classCount);

    // Construit une matrice a partir de deux vecteurs alignes
    static ConfusionMatrix fromLabels(int classCount, const std::vector<int>& actual,
                                      const std::vector<int>& predicted);

    // Ajoute une observation (classes numerotees de 1 a classCount)
    void add(int actual, int predicted);

    int at(int actual, int predicted) const;
    int classCount() const { return classCount_; }
    int total() const;

    double recognitionRate() const;
    double confusionRate() const;
    ClassMetrics classMetrics(int label) const;
    GlobalMetrics globalMetrics() const;

    void print(std::ostream& out, const std::string& title = "") const;
    void exportCsv(const std::string& path) const;

private:
    int classCount_;
    std::vector<std::vector<int>> cells_;

    void checkLabel(int label, const char* context) const;
};

}  // namespace rf

#endif
