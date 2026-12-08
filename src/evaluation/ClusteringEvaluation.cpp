// ClusteringEvaluation.cpp - Purete, RI/ARI, NMI et appariement hongrois
#include "rf/evaluation/ClusteringEvaluation.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>

namespace rf {

// ---------------------------------------------------------------------------
// Algorithme hongrois (Kuhn-Munkres) : appariement optimal clusters <-> classes.
// Maximise la somme des gains sur un graphe biparti (R lignes, C colonnes).
// Complexite O(min(R,C)^2 * max(R,C)) : negligeable pour R, C <= 18.
// Retourne matchRow[r] = colonne associee (0..C-1), ou -1 si r non apparie (si R > C).
// ---------------------------------------------------------------------------
static std::vector<int> hungarianMaxMatching(const std::vector<std::vector<int>>& gains) {
    const int nRows = static_cast<int>(gains.size());
    const int nCols = nRows > 0 ? static_cast<int>(gains[0].size()) : 0;
    if (nRows == 0 || nCols == 0) return {};

    // Si plus de lignes que de colonnes, on transpose pour garantir n <= m
    const bool transpose = (nRows > nCols);
    const int n = transpose ? nCols : nRows;
    const int m = transpose ? nRows : nCols;

    int maxGain = 0;
    for (int i = 0; i < nRows; ++i)
        for (int j = 0; j < nCols; ++j) maxGain = std::max(maxGain, gains[i][j]);

    // Formulation classique en cout minimal, indices 1..n et 1..m (cout = maxGain - gain >= 0)
    const long long INF = std::numeric_limits<long long>::max() / 4;
    std::vector<std::vector<long long>> cost(n + 1, std::vector<long long>(m + 1, 0));
    for (int i = 1; i <= n; ++i)
        for (int j = 1; j <= m; ++j) {
            const int g = transpose ? gains[j - 1][i - 1] : gains[i - 1][j - 1];
            cost[i][j] = static_cast<long long>(maxGain - g);
        }

    std::vector<long long> u(n + 1, 0), v(m + 1, 0);
    std::vector<int> p(m + 1, 0), way(m + 1, 0);

    for (int i = 1; i <= n; ++i) {
        p[0] = i;
        int j0 = 0;
        std::vector<long long> minv(m + 1, INF);
        std::vector<char> used(m + 1, 0);
        do {
            used[j0] = 1;
            const int i0 = p[j0];
            long long delta = INF;
            int j1 = 0;
            for (int j = 1; j <= m; ++j) {
                if (!used[j]) {
                    const long long cur = cost[i0][j] - u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (int j = 0; j <= m; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            const int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<int> matchRow(nRows, -1);
    for (int j = 1; j <= m; ++j)
        if (p[j] != 0) {
            if (!transpose) matchRow[p[j] - 1] = j - 1;
            else matchRow[j - 1] = p[j] - 1;
        }
    return matchRow;
}

// Nombre de paires parmi n elements : n(n-1)/2
static double pairCount(long long n) {
    return (n < 2) ? 0.0 : static_cast<double>(n * (n - 1)) / 2.0;
}

ClusteringEvaluation evaluateClustering(int clusterCount, int classCount,
                                        const std::vector<int>& clusters,
                                        const std::vector<int>& groundTruth) {
    if (clusterCount <= 0 || classCount <= 0)
        throw std::invalid_argument("clusterCount et classCount doivent etre strictement positifs");
    if (clusters.size() != groundTruth.size() || clusters.empty())
        throw std::invalid_argument("Tailles de clusters et groundTruth incompatibles ou vides");

    const int N = static_cast<int>(clusters.size());
    std::vector<std::vector<int>> cont(clusterCount, std::vector<int>(classCount, 0));
    std::vector<int> clusterSize(clusterCount, 0);
    std::vector<int> classSize(classCount, 0);

    for (int i = 0; i < N; ++i) {
        const int cl = clusters[i];
        const int c = groundTruth[i] - 1;
        if (cl < 0 || cl >= clusterCount) throw std::out_of_range("Indice de cluster hors bornes");
        if (c < 0 || c >= classCount) throw std::out_of_range("Numero de classe hors bornes");
        cont[cl][c]++;
        clusterSize[cl]++;
        classSize[c]++;
    }

    // 1. Purete
    int sumMax = 0;
    for (int cl = 0; cl < clusterCount; ++cl) {
        int mx = 0;
        for (int c = 0; c < classCount; ++c) mx = std::max(mx, cont[cl][c]);
        sumMax += mx;
    }
    const double purity = static_cast<double>(sumMax) / static_cast<double>(N);

    // 2. Indice de Rand (RI) et indice de Rand ajuste (ARI)
    double sumPairsIJ = 0.0;
    for (int cl = 0; cl < clusterCount; ++cl)
        for (int c = 0; c < classCount; ++c) sumPairsIJ += pairCount(cont[cl][c]);

    double sumPairsA = 0.0;
    for (int cl = 0; cl < clusterCount; ++cl) sumPairsA += pairCount(clusterSize[cl]);

    double sumPairsB = 0.0;
    for (int c = 0; c < classCount; ++c) sumPairsB += pairCount(classSize[c]);

    const double totalPairs = pairCount(N);
    double ri = 0.0, ari = 0.0;
    if (totalPairs > 0.0) {
        // TP = sumPairsIJ ; FP = sumPairsA - TP ; FN = sumPairsB - TP ;
        // TN = totalPairs - (TP + FP + FN) = totalPairs - sumPairsA - sumPairsB + TP
        const double agree = totalPairs - sumPairsA - sumPairsB + 2.0 * sumPairsIJ;
        ri = agree / totalPairs;

        const double expectedIndex = (sumPairsA * sumPairsB) / totalPairs;
        const double maxIndex = 0.5 * (sumPairsA + sumPairsB);
        const double denom = maxIndex - expectedIndex;
        ari = (std::abs(denom) > 1e-12) ? (sumPairsIJ - expectedIndex) / denom : 1.0;
    }

    // 3. Information mutuelle normalisee : NMI = 2 I / (H(U) + H(V))
    double hCluster = 0.0, hClass = 0.0, mi = 0.0;
    const double dN = static_cast<double>(N);
    for (int cl = 0; cl < clusterCount; ++cl)
        if (clusterSize[cl] > 0) {
            const double p = clusterSize[cl] / dN;
            hCluster -= p * std::log(p);
        }
    for (int c = 0; c < classCount; ++c)
        if (classSize[c] > 0) {
            const double p = classSize[c] / dN;
            hClass -= p * std::log(p);
        }
    for (int cl = 0; cl < clusterCount; ++cl) {
        if (clusterSize[cl] == 0) continue;
        for (int c = 0; c < classCount; ++c)
            if (cont[cl][c] > 0) {
                const double pij = cont[cl][c] / dN;
                const double pi = clusterSize[cl] / dN;
                const double pj = classSize[c] / dN;
                mi += pij * std::log(pij / (pi * pj));
            }
    }
    const double nmi = (hCluster + hClass > 1e-12) ? (2.0 * mi) / (hCluster + hClass) : 1.0;

    // 4. Appariement optimal cluster -> classe (algorithme hongrois)
    const std::vector<int> match = hungarianMaxMatching(cont);
    std::vector<int> mapping(clusterCount, 1);
    for (int cl = 0; cl < clusterCount; ++cl) {
        if (match[cl] >= 0) {
            mapping[cl] = match[cl] + 1;  // classes numerotees a partir de 1
        } else {
            // Cluster en trop (si k > C) : classe majoritaire du cluster
            int best = 0;
            for (int c = 1; c < classCount; ++c)
                if (cont[cl][c] > cont[cl][best]) best = c;
            mapping[cl] = best + 1;
        }
    }

    std::vector<int> predicted(N);
    for (int i = 0; i < N; ++i) predicted[i] = mapping[clusters[i]];

    return ClusteringEvaluation{
        clusterCount, classCount, purity, ri, ari, nmi,
        std::move(mapping), std::move(cont),
        ConfusionMatrix::fromLabels(classCount, groundTruth, predicted),
    };
}

void printClusteringEvaluation(std::ostream& out, const ClusteringEvaluation& eval,
                               const std::string& title) {
    if (!title.empty()) out << "=== " << title << " ===\n";
    out << std::fixed << std::setprecision(4) << "Purete = " << eval.purity * 100.0
        << "% | RI = " << eval.randIndex << " | ARI = " << eval.adjustedRandIndex
        << " | NMI = " << eval.nmi << "\n";

    out << "Table de contingence (lignes=clusters, colonnes=classes) :\n";
    const int w = (eval.classCount > 9) ? 4 : 5;
    out << std::setw(8) << "K\\C";
    for (int c = 1; c <= eval.classCount; ++c) out << std::setw(w) << ("C" + std::to_string(c));
    out << "  -> Map\n";
    for (int cl = 0; cl < eval.clusterCount; ++cl) {
        out << std::setw(8) << ("K" + std::to_string(cl));
        for (int c = 0; c < eval.classCount; ++c) out << std::setw(w) << eval.contingency[cl][c];
        out << "  -> C" << eval.clusterToClass[cl] << "\n";
    }
    eval.confusion.print(out, "Matrice de confusion apres appariement optimal");
}

}  // namespace rf
