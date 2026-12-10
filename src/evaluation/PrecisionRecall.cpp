// PrecisionRecall.cpp - Courbe Precision / Rappel et AUC
#include "rf/evaluation/PrecisionRecall.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace rf {

PrecisionRecallResult computePrecisionRecall(const std::vector<int>& queryLabels,
                                             const std::vector<std::vector<int>>& candidateLabels,
                                             const std::vector<int>& relevantCounts, int K) {
    if (K <= 0) throw std::invalid_argument("K doit etre strictement positif");
    const size_t Q = queryLabels.size();
    if (Q == 0 || candidateLabels.size() != Q || relevantCounts.size() != Q)
        throw std::invalid_argument("Entrees de computePrecisionRecall vides ou incoherentes");

    PrecisionRecallResult res;
    res.K = K;
    res.queryCount = static_cast<int>(Q);
    res.curve.resize(K);

    // Pour chaque rang i, on additionne la precision et le rappel de toutes les
    // requetes. On divise par le nombre de requetes a la fin.
    std::vector<double> sumP(K, 0.0), sumR(K, 0.0);
    double sumAP = 0.0;

    for (size_t q = 0; q < Q; ++q) {
        if (static_cast<int>(candidateLabels[q].size()) < K)
            throw std::invalid_argument("Nombre de candidats inferieur a K pour une requete");
        const int relevant = relevantCounts[q];
        if (relevant <= 0)
            throw std::invalid_argument("relevantCounts doit etre strictement positif");

        // hits compte les bons candidats (meme classe que la requete) vus jusqu'au rang i.
        // ap additionne la precision a chaque rang ou on trouve un bon candidat.
        int hits = 0;
        double ap = 0.0;
        for (int i = 0; i < K; ++i) {
            if (candidateLabels[q][i] == queryLabels[q]) {
                hits++;
                ap += static_cast<double>(hits) / static_cast<double>(i + 1);
            }
            sumP[i] += static_cast<double>(hits) / static_cast<double>(i + 1);
            sumR[i] += static_cast<double>(hits) / static_cast<double>(relevant);
        }
        // Normalisation standard de AP@K par min(N_u, K)
        sumAP += ap / static_cast<double>(std::min(relevant, K));
    }

    // Courbe moyenne sur toutes les requetes
    for (int i = 0; i < K; ++i) {
        res.curve[i].rank = i + 1;
        res.curve[i].precision = sumP[i] / static_cast<double>(Q);
        res.curve[i].recall = sumR[i] / static_cast<double>(Q);
    }

    // AUC par la methode des trapezes sur la courbe moyenne (R_i, P_i).
    // Le debut est ancre en R_0 = 0 avec P_0 = P_1 (prolongement horizontal).
    double auc = res.curve[0].recall * res.curve[0].precision;
    for (int i = 1; i < K; ++i) {
        const double dR = res.curve[i].recall - res.curve[i - 1].recall;
        const double avgP = 0.5 * (res.curve[i].precision + res.curve[i - 1].precision);
        auc += dR * avgP;
    }

    res.aucTrapezoid = auc;
    const double maxR = res.curve.back().recall;
    res.aucNormalized = (maxR > 1e-12) ? (auc / maxR) : 0.0;
    res.map = sumAP / static_cast<double>(Q);
    res.finalPrecision = res.curve.back().precision;
    res.finalRecall = res.curve.back().recall;
    res.finalF1 = (res.finalPrecision + res.finalRecall > 0.0)
                      ? 2.0 * res.finalPrecision * res.finalRecall /
                            (res.finalPrecision + res.finalRecall)
                      : 0.0;
    return res;
}

// Ecrit les points de la courbe dans un CSV, pour tracer le graphique en Python
void exportPrecisionRecallCsv(const std::string& path, const PrecisionRecallResult& result) {
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Impossible d'ouvrir " + path + " en ecriture");
    file << "rang,rappel,precision\n";
    for (const auto& pt : result.curve)
        file << pt.rank << "," << pt.recall << "," << pt.precision << "\n";
}

}  // namespace rf
