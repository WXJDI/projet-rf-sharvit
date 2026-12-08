// ConfusionMatrix.cpp - Matrice de confusion commune et metriques
#include "rf/evaluation/ConfusionMatrix.h"

#include <fstream>
#include <iomanip>
#include <ostream>
#include <stdexcept>

namespace rf {

ConfusionMatrix::ConfusionMatrix(int classCount)
    : classCount_(classCount), cells_(classCount, std::vector<int>(classCount, 0)) {
    if (classCount <= 0) throw std::invalid_argument("classCount doit etre strictement positif");
}

ConfusionMatrix ConfusionMatrix::fromLabels(int classCount, const std::vector<int>& actual,
                                            const std::vector<int>& predicted) {
    if (actual.size() != predicted.size())
        throw std::invalid_argument("actual et predicted doivent avoir la meme taille");
    ConfusionMatrix matrix(classCount);
    for (size_t i = 0; i < actual.size(); ++i) matrix.add(actual[i], predicted[i]);
    return matrix;
}

void ConfusionMatrix::checkLabel(int label, const char* context) const {
    if (label < 1 || label > classCount_)
        throw std::out_of_range(std::string(context) + ": classe hors bornes (" +
                                std::to_string(label) + ", attendu 1.." +
                                std::to_string(classCount_) + ")");
}

void ConfusionMatrix::add(int actual, int predicted) {
    checkLabel(actual, "ConfusionMatrix::add(actual)");
    checkLabel(predicted, "ConfusionMatrix::add(predicted)");
    cells_[actual - 1][predicted - 1]++;
}

int ConfusionMatrix::at(int actual, int predicted) const {
    checkLabel(actual, "ConfusionMatrix::at(actual)");
    checkLabel(predicted, "ConfusionMatrix::at(predicted)");
    return cells_[actual - 1][predicted - 1];
}

int ConfusionMatrix::total() const {
    int sum = 0;
    for (const auto& row : cells_)
        for (int v : row) sum += v;
    return sum;
}

double ConfusionMatrix::recognitionRate() const {
    const int tot = total();
    if (tot == 0) return 0.0;
    int diagonal = 0;
    for (int i = 0; i < classCount_; ++i) diagonal += cells_[i][i];
    return static_cast<double>(diagonal) / static_cast<double>(tot);
}

double ConfusionMatrix::confusionRate() const { return 1.0 - recognitionRate(); }

ClassMetrics ConfusionMatrix::classMetrics(int label) const {
    checkLabel(label, "ConfusionMatrix::classMetrics");
    const int c = label - 1;
    ClassMetrics m;
    m.label = label;
    m.truePositives = cells_[c][c];
    for (int j = 0; j < classCount_; ++j)
        if (j != c) m.falseNegatives += cells_[c][j];  // classe c predite ailleurs
    for (int i = 0; i < classCount_; ++i)
        if (i != c) m.falsePositives += cells_[i][c];  // autre classe predite comme c

    m.support = m.truePositives + m.falseNegatives;
    const int tp = m.truePositives;
    m.precision = (tp + m.falsePositives > 0)
                      ? static_cast<double>(tp) / (tp + m.falsePositives) : 0.0;
    m.recall = (tp + m.falseNegatives > 0)
                   ? static_cast<double>(tp) / (tp + m.falseNegatives) : 0.0;
    m.f1 = (m.precision + m.recall > 0.0)
               ? 2.0 * m.precision * m.recall / (m.precision + m.recall) : 0.0;
    return m;
}

GlobalMetrics ConfusionMatrix::globalMetrics() const {
    GlobalMetrics g;
    g.total = total();
    for (int i = 0; i < classCount_; ++i) g.correct += cells_[i][i];
    g.recognitionRate = recognitionRate();
    g.confusionRate = 1.0 - g.recognitionRate;

    double sumP = 0.0, sumR = 0.0, sumF1 = 0.0;
    for (int c = 1; c <= classCount_; ++c) {
        const ClassMetrics m = classMetrics(c);
        sumP += m.precision;
        sumR += m.recall;
        sumF1 += m.f1;
    }
    g.macroPrecision = sumP / classCount_;
    g.macroRecall = sumR / classCount_;
    g.f1FromMacro = (g.macroPrecision + g.macroRecall > 0.0)
                        ? 2.0 * g.macroPrecision * g.macroRecall / (g.macroPrecision + g.macroRecall)
                        : 0.0;
    g.macroF1 = sumF1 / classCount_;
    return g;
}

void ConfusionMatrix::print(std::ostream& out, const std::string& title) const {
    if (!title.empty()) out << "=== " << title << " ===\n";
    const int w = (classCount_ > 9) ? 4 : 5;
    out << std::setw(6) << "V\\P";
    for (int j = 1; j <= classCount_; ++j) out << std::setw(w) << ("C" + std::to_string(j));
    out << std::setw(6) << "Tot" << "\n";

    for (int i = 0; i < classCount_; ++i) {
        out << std::setw(6) << ("C" + std::to_string(i + 1));
        int rowSum = 0;
        for (int j = 0; j < classCount_; ++j) {
            out << std::setw(w) << cells_[i][j];
            rowSum += cells_[i][j];
        }
        out << std::setw(6) << rowSum << "\n";
    }
    out << std::setw(6) << "Tot";
    for (int j = 0; j < classCount_; ++j) {
        int colSum = 0;
        for (int i = 0; i < classCount_; ++i) colSum += cells_[i][j];
        out << std::setw(w) << colSum;
    }
    out << std::setw(6) << total() << "\n";

    const GlobalMetrics g = globalMetrics();
    out << std::fixed << std::setprecision(2)
        << "T_reco = " << g.recognitionRate * 100.0 << "% (" << g.correct << "/" << g.total
        << "), T_conf = " << g.confusionRate * 100.0 << "%\n"
        << std::setprecision(4)
        << "Macro P = " << g.macroPrecision << ", R = " << g.macroRecall
        << ", F1(P,R) = " << g.f1FromMacro << ", F1_macro = " << g.macroF1 << "\n";
}

void ConfusionMatrix::exportCsv(const std::string& path) const {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Impossible d'ouvrir " + path + " en ecriture");
    file << "Verite\\Prediction";
    for (int j = 1; j <= classCount_; ++j) file << ",C" << j;
    file << "\n";
    for (int i = 0; i < classCount_; ++i) {
        file << "C" << (i + 1);
        for (int j = 0; j < classCount_; ++j) file << "," << cells_[i][j];
        file << "\n";
    }
}

}  // namespace rf
