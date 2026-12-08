// evaluation.cpp - Implementation de la matrice de confusion commune,
// de l'evaluation du clustering (algorithme hongrois, purete, ARI, NMI)
// et des courbes Precision/Rappel + AUC.
#include "evaluation.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <ostream>
#include <stdexcept>

// ---------------------------------------------------------------------------
// MatriceConfusion
// ---------------------------------------------------------------------------
MatriceConfusion::MatriceConfusion(int nbClasses)
    : C_(nbClasses), mat_(nbClasses, std::vector<int>(nbClasses, 0)) {
    if (nbClasses <= 0) {
        throw std::invalid_argument("nbClasses doit etre strictement positif");
    }
}

void MatriceConfusion::verifierClasse(int c, const char* contexte) const {
    if (c < 1 || c > C_) {
        throw std::out_of_range(std::string(contexte) + ": classe hors bornes (" +
                                std::to_string(c) + ", attendu 1.." + std::to_string(C_) + ")");
    }
}

void MatriceConfusion::ajouter(int classeReelle, int classePredite) {
    verifierClasse(classeReelle, "MatriceConfusion::ajouter(reelle)");
    verifierClasse(classePredite, "MatriceConfusion::ajouter(predite)");
    mat_[classeReelle - 1][classePredite - 1]++;
}

int MatriceConfusion::at(int classeReelle, int classePredite) const {
    verifierClasse(classeReelle, "MatriceConfusion::at(reelle)");
    verifierClasse(classePredite, "MatriceConfusion::at(predite)");
    return mat_[classeReelle - 1][classePredite - 1];
}

int MatriceConfusion::total() const {
    int s = 0;
    for (const auto& ligne : mat_) {
        for (int v : ligne) s += v;
    }
    return s;
}

MatriceConfusion MatriceConfusion::construire(int nbClasses,
                                            const std::vector<int>& veriteTerrain,
                                            const std::vector<int>& predictions) {
    if (veriteTerrain.size() != predictions.size()) {
        throw std::invalid_argument("veriteTerrain et predictions doivent avoir la meme taille");
    }
    MatriceConfusion mc(nbClasses);
    for (size_t i = 0; i < veriteTerrain.size(); ++i) {
        mc.ajouter(veriteTerrain[i], predictions[i]);
    }
    return mc;
}

double MatriceConfusion::tauxReconnaissance() const {
    int tot = total();
    if (tot == 0) return 0.0;
    int diag = 0;
    for (int i = 0; i < C_; ++i) diag += mat_[i][i];
    return static_cast<double>(diag) / static_cast<double>(tot);
}

double MatriceConfusion::tauxConfusion() const {
    return 1.0 - tauxReconnaissance();
}

MetriquesClasse MatriceConfusion::metriquesClasse(int classe) const {
    verifierClasse(classe, "MatriceConfusion::metriquesClasse");
    int idx = classe - 1;
    MetriquesClasse m;
    m.classe = classe;
    m.vp = mat_[idx][idx];

    for (int j = 0; j < C_; ++j) {
        if (j != idx) m.fn += mat_[idx][j]; // classe reelle idx predite ailleurs
    }
    for (int i = 0; i < C_; ++i) {
        if (i != idx) m.fp += mat_[i][idx]; // autre classe predite comme idx
    }
    m.support = m.vp + m.fn;
    m.precision = (m.vp + m.fp > 0) ? static_cast<double>(m.vp) / (m.vp + m.fp) : 0.0;
    m.rappel = (m.vp + m.fn > 0) ? static_cast<double>(m.vp) / (m.vp + m.fn) : 0.0;
    m.f1 = (m.precision + m.rappel > 0.0)
               ? 2.0 * m.precision * m.rappel / (m.precision + m.rappel)
               : 0.0;
    return m;
}

MetriquesGlobales MatriceConfusion::metriquesGlobales() const {
    MetriquesGlobales g;
    g.total = total();
    for (int i = 0; i < C_; ++i) g.bienClasses += mat_[i][i];
    g.tauxReconnaissance = tauxReconnaissance();
    g.tauxConfusion = 1.0 - g.tauxReconnaissance;

    double sumP = 0.0, sumR = 0.0, sumF1 = 0.0;
    for (int c = 1; c <= C_; ++c) {
        MetriquesClasse mc = metriquesClasse(c);
        sumP += mc.precision;
        sumR += mc.rappel;
        sumF1 += mc.f1;
    }
    g.precisionMacro = sumP / C_;
    g.rappelMacro = sumR / C_;
    g.f1DepuisMacro = (g.precisionMacro + g.rappelMacro > 0.0)
                          ? 2.0 * g.precisionMacro * g.rappelMacro / (g.precisionMacro + g.rappelMacro)
                          : 0.0;
    g.f1Macro = sumF1 / C_;
    return g;
}

void MatriceConfusion::afficher(std::ostream& out, const std::string& titre) const {
    if (!titre.empty()) out << "=== " << titre << " ===\n";
    const int w = (C_ > 9) ? 4 : 5;
    out << std::setw(6) << "V\\P";
    for (int j = 1; j <= C_; ++j) out << std::setw(w) << ("C" + std::to_string(j));
    out << std::setw(6) << "Tot" << "\n";

    for (int i = 0; i < C_; ++i) {
        out << std::setw(6) << ("C" + std::to_string(i + 1));
        int rowSum = 0;
        for (int j = 0; j < C_; ++j) {
            out << std::setw(w) << mat_[i][j];
            rowSum += mat_[i][j];
        }
        out << std::setw(6) << rowSum << "\n";
    }
    out << std::setw(6) << "Tot";
    for (int j = 0; j < C_; ++j) {
        int colSum = 0;
        for (int i = 0; i < C_; ++i) colSum += mat_[i][j];
        out << std::setw(w) << colSum;
    }
    out << std::setw(6) << total() << "\n";

    MetriquesGlobales g = metriquesGlobales();
    out << std::fixed << std::setprecision(2)
        << "T_reco = " << g.tauxReconnaissance * 100.0 << "% (" << g.bienClasses << "/" << g.total
        << "), T_conf = " << g.tauxConfusion * 100.0 << "%\n"
        << std::setprecision(4)
        << "Macro P = " << g.precisionMacro << ", R = " << g.rappelMacro
        << ", F1(P,R) = " << g.f1DepuisMacro << ", F1_macro = " << g.f1Macro << "\n";
}

void MatriceConfusion::exporterCSV(const std::string& chemin) const {
    std::ofstream f(chemin);
    if (!f) throw std::runtime_error("Impossible d'ouvrir " + chemin + " en ecriture");
    f << "Verite\\Prediction";
    for (int j = 1; j <= C_; ++j) f << ",C" << j;
    f << "\n";
    for (int i = 0; i < C_; ++i) {
        f << "C" << (i + 1);
        for (int j = 0; j < C_; ++j) f << "," << mat_[i][j];
        f << "\n";
    }
}

// ---------------------------------------------------------------------------
// Algorithme hongrois (Kuhn-Munkres) pour appariement optimal clusters <-> classes
// Maximise la somme des poids sur un graphe biparti (n lignes <= m colonnes, ou inverse).
// Complexite O(min(R,C)^2 * max(R,C)) — negligeable pour R,C <= 18.
// Retourne matchRow[r] = colonne assignee (0..C-1), ou -1 si r non apparie (si R > C).
// ---------------------------------------------------------------------------
static std::vector<int> appariementHongroisMax(const std::vector<std::vector<int>>& gains) {
    int nRows = static_cast<int>(gains.size());
    int nCols = nRows > 0 ? static_cast<int>(gains[0].size()) : 0;
    if (nRows == 0 || nCols == 0) return {};

    // Si plus de lignes que de colonnes, on transpose pour garantir n <= m
    bool transpose = (nRows > nCols);
    int n = transpose ? nCols : nRows;
    int m = transpose ? nRows : nCols;

    int maxGain = 0;
    for (int i = 0; i < nRows; ++i)
        for (int j = 0; j < nCols; ++j)
            maxGain = std::max(maxGain, gains[i][j]);

    // Formulation classique min-cost sur indices 1..n et 1..m (cout = maxGain - gain >= 0)
    const long long INF = std::numeric_limits<long long>::max() / 4;
    std::vector<std::vector<long long>> cost(n + 1, std::vector<long long>(m + 1, 0));
    for (int i = 1; i <= n; ++i) {
        for (int j = 1; j <= m; ++j) {
            int g = transpose ? gains[j - 1][i - 1] : gains[i - 1][j - 1];
            cost[i][j] = static_cast<long long>(maxGain - g);
        }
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
            int i0 = p[j0];
            long long delta = INF;
            int j1 = 0;
            for (int j = 1; j <= m; ++j) {
                if (!used[j]) {
                    long long cur = cost[i0][j] - u[i0] - v[j];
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
            int j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }

    std::vector<int> matchRow(nRows, -1);
    for (int j = 1; j <= m; ++j) {
        if (p[j] != 0) {
            if (!transpose) {
                matchRow[p[j] - 1] = j - 1;
            } else {
                matchRow[j - 1] = p[j] - 1;
            }
        }
    }
    return matchRow;
}

static double comb2(long long n) {
    return (n < 2) ? 0.0 : static_cast<double>(n * (n - 1)) / 2.0;
}

EvaluationClustering evaluerClustering(int nbClusters,
                                       int nbClasses,
                                       const std::vector<int>& clusters,
                                       const std::vector<int>& veriteTerrain) {
    if (nbClusters <= 0 || nbClasses <= 0) {
        throw std::invalid_argument("nbClusters et nbClasses doivent etre strictement positifs");
    }
    if (clusters.size() != veriteTerrain.size() || clusters.empty()) {
        throw std::invalid_argument("Tailles de clusters et veriteTerrain incompatibles ou vides");
    }

    const int N = static_cast<int>(clusters.size());
    std::vector<std::vector<int>> cont(nbClusters, std::vector<int>(nbClasses, 0));
    std::vector<int> tailleCluster(nbClusters, 0);
    std::vector<int> tailleClasse(nbClasses, 0);

    for (int i = 0; i < N; ++i) {
        int cl = clusters[i];
        int c = veriteTerrain[i] - 1;
        if (cl < 0 || cl >= nbClusters) {
            throw std::out_of_range("Indice de cluster hors bornes");
        }
        if (c < 0 || c >= nbClasses) {
            throw std::out_of_range("Numero de classe hors bornes");
        }
        cont[cl][c]++;
        tailleCluster[cl]++;
        tailleClasse[c]++;
    }

    // 1. Purete
    int sumMax = 0;
    for (int cl = 0; cl < nbClusters; ++cl) {
        int mx = 0;
        for (int c = 0; c < nbClasses; ++c) mx = std::max(mx, cont[cl][c]);
        sumMax += mx;
    }
    double purete = static_cast<double>(sumMax) / static_cast<double>(N);

    // 2. Indice de Rand (RI) et Indice de Rand Ajuste (ARI)
    double sumCombIJ = 0.0;
    for (int cl = 0; cl < nbClusters; ++cl)
        for (int c = 0; c < nbClasses; ++c)
            sumCombIJ += comb2(cont[cl][c]);

    double sumCombA = 0.0;
    for (int cl = 0; cl < nbClusters; ++cl) sumCombA += comb2(tailleCluster[cl]);

    double sumCombB = 0.0;
    for (int c = 0; c < nbClasses; ++c) sumCombB += comb2(tailleClasse[c]);

    double totalPairs = comb2(N);
    double ri = 0.0, ari = 0.0;
    if (totalPairs > 0.0) {
        // TP = sumCombIJ; FP = sumCombA - sumCombIJ; FN = sumCombB - sumCombIJ;
        // TN = totalPairs - (TP + FP + FN) = totalPairs - sumCombA - sumCombB + sumCombIJ
        double agree = totalPairs - sumCombA - sumCombB + 2.0 * sumCombIJ;
        ri = agree / totalPairs;

        double expectedIndex = (sumCombA * sumCombB) / totalPairs;
        double maxIndex = 0.5 * (sumCombA + sumCombB);
        double denom = maxIndex - expectedIndex;
        ari = (std::abs(denom) > 1e-12) ? (sumCombIJ - expectedIndex) / denom : 1.0;
    }

    // 3. Information Mutuelle Normalisee (NMI = 2*I / (H(U) + H(V)))
    double hCluster = 0.0, hClasse = 0.0, mi = 0.0;
    const double dN = static_cast<double>(N);
    for (int cl = 0; cl < nbClusters; ++cl) {
        if (tailleCluster[cl] > 0) {
            double p = tailleCluster[cl] / dN;
            hCluster -= p * std::log(p);
        }
    }
    for (int c = 0; c < nbClasses; ++c) {
        if (tailleClasse[c] > 0) {
            double p = tailleClasse[c] / dN;
            hClasse -= p * std::log(p);
        }
    }
    for (int cl = 0; cl < nbClusters; ++cl) {
        if (tailleCluster[cl] == 0) continue;
        for (int c = 0; c < nbClasses; ++c) {
            if (cont[cl][c] > 0) {
                double pij = cont[cl][c] / dN;
                double pi = tailleCluster[cl] / dN;
                double pj = tailleClasse[c] / dN;
                mi += pij * std::log(pij / (pi * pj));
            }
        }
    }
    double nmi = (hCluster + hClasse > 1e-12) ? (2.0 * mi) / (hCluster + hClasse) : 1.0;

    // 4. Appariement optimal cluster -> classe via algorithme hongrois
    std::vector<int> match = appariementHongroisMax(cont);
    std::vector<int> mapping(nbClusters, 1);
    for (int cl = 0; cl < nbClusters; ++cl) {
        if (match[cl] >= 0) {
            mapping[cl] = match[cl] + 1; // 1-based
        } else {
            // Cluster excedentaire (si k > C) : classe majoritaire du cluster
            int bestC = 0;
            for (int c = 1; c < nbClasses; ++c) {
                if (cont[cl][c] > cont[cl][bestC]) bestC = c;
            }
            mapping[cl] = bestC + 1;
        }
    }

    std::vector<int> preds(N);
    for (int i = 0; i < N; ++i) preds[i] = mapping[clusters[i]];

    EvaluationClustering res{
        nbClusters,
        nbClasses,
        purete,
        ri,
        ari,
        nmi,
        std::move(mapping),
        std::move(cont),
        MatriceConfusion::construire(nbClasses, veriteTerrain, preds),
    };
    return res;
}

void afficherEvaluationClustering(std::ostream& out,
                                  const EvaluationClustering& eval,
                                  const std::string& titre) {
    if (!titre.empty()) out << "=== " << titre << " ===\n";
    out << std::fixed << std::setprecision(4)
        << "Purete = " << eval.purete * 100.0 << "% | RI = " << eval.randIndex
        << " | ARI = " << eval.adjustedRandIndex << " | NMI = " << eval.nmi << "\n";

    out << "Table de contingence (lignes=clusters, colonnes=classes) :\n";
    const int w = (eval.nbClasses > 9) ? 4 : 5;
    out << std::setw(8) << "K\\C";
    for (int c = 1; c <= eval.nbClasses; ++c) out << std::setw(w) << ("C" + std::to_string(c));
    out << "  -> Map\n";
    for (int cl = 0; cl < eval.nbClusters; ++cl) {
        out << std::setw(8) << ("K" + std::to_string(cl));
        for (int c = 0; c < eval.nbClasses; ++c) {
            out << std::setw(w) << eval.contingence[cl][c];
        }
        out << "  -> C" << eval.correspondanceClusterClasse[cl] << "\n";
    }
    eval.matriceConfusion.afficher(out, "Matrice de confusion apres appariement optimal");
}

// ---------------------------------------------------------------------------
// Courbe Precision / Rappel et AUC (K=12)
// ---------------------------------------------------------------------------
ResultatPR calculerCourbePR(const std::vector<int>& classeRequete,
                            const std::vector<std::vector<int>>& classesCandidats,
                            const std::vector<int>& nbPertinentsParRequete,
                            int K) {
    if (K <= 0) throw std::invalid_argument("K doit etre strictement positif");
    const size_t Q = classeRequete.size();
    if (Q == 0 || classesCandidats.size() != Q || nbPertinentsParRequete.size() != Q) {
        throw std::invalid_argument("Entrees de calculerCourbePR vides ou incoherentes");
    }

    ResultatPR res;
    res.K = K;
    res.nbRequetes = static_cast<int>(Q);
    res.courbe.resize(K);

    std::vector<double> sumP(K, 0.0), sumR(K, 0.0);
    double sumAP = 0.0;

    for (size_t q = 0; q < Q; ++q) {
        if (static_cast<int>(classesCandidats[q].size()) < K) {
            throw std::invalid_argument("Nombre de candidats inferieur a K pour une requete");
        }
        int nRel = nbPertinentsParRequete[q];
        if (nRel <= 0) {
            throw std::invalid_argument("nbPertinentsParRequete doit etre strictement positif");
        }
        int hits = 0;
        double ap = 0.0;
        for (int i = 0; i < K; ++i) {
            if (classesCandidats[q][i] == classeRequete[q]) {
                hits++;
                ap += static_cast<double>(hits) / static_cast<double>(i + 1);
            }
            sumP[i] += static_cast<double>(hits) / static_cast<double>(i + 1);
            sumR[i] += static_cast<double>(hits) / static_cast<double>(nRel);
        }
        // Normalisation standard AP@K par min(nRel, K)
        sumAP += ap / static_cast<double>(std::min(nRel, K));
    }

    for (int i = 0; i < K; ++i) {
        res.courbe[i].rang = i + 1;
        res.courbe[i].precision = sumP[i] / static_cast<double>(Q);
        res.courbe[i].rappel = sumR[i] / static_cast<double>(Q);
    }

    // Calcul de l'AUC par methode des trapezes sur la courbe moyenne (R_i, P_i).
    // On ancre a R_0 = 0 avec P_0 = P_1 (ou extension horizontale depuis 0 jusqu'au premier rappel).
    double auc = res.courbe[0].rappel * res.courbe[0].precision;
    for (int i = 1; i < K; ++i) {
        double dR = res.courbe[i].rappel - res.courbe[i - 1].rappel;
        double avgP = 0.5 * (res.courbe[i].precision + res.courbe[i - 1].precision);
        auc += dR * avgP;
    }

    res.aucTrapezes = auc;
    double maxR = res.courbe.back().rappel;
    res.aucNormalisee = (maxR > 1e-12) ? (auc / maxR) : 0.0;
    res.map = sumAP / static_cast<double>(Q);
    res.precisionFinale = res.courbe.back().precision;
    res.rappelFinal = res.courbe.back().rappel;
    res.f1Finale = (res.precisionFinale + res.rappelFinal > 0.0)
                       ? 2.0 * res.precisionFinale * res.rappelFinal /
                             (res.precisionFinale + res.rappelFinal)
                       : 0.0;
    return res;
}

void exporterCourbePRCSV(const std::string& chemin, const ResultatPR& res) {
    std::ofstream f(chemin);
    if (!f) throw std::runtime_error("Impossible d'ouvrir " + chemin + " en ecriture");
    f << "rang,rappel,precision\n";
    for (const auto& pt : res.courbe) {
        f << pt.rang << "," << pt.rappel << "," << pt.precision << "\n";
    }
}
