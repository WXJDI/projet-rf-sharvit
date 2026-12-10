// knn_study.cpp - Partie A : etude du k-NN et du vote majoritaire
//
// Couvre :
//   - Etape 2a : choix de k et de la distance (L1, L2, L3) pour chaque descripteur,
//                selon la normalisation (6 classes, Leave-One-Out)
//   - Etape 2c : vote majoritaire avec les meilleurs reglages par descripteur
//   - Etape 3b : taux de reconnaissance ET F-mesure du k-NN et du vote
//   - Etape 4a : effet du protocole de test (2/4/6-fold, LOO) sur le k-NN et le vote
//
// Compilation : make          Execution : build/knn_study [dossier_Signatures] [--csv]
//   --csv : ecrit aussi les resultats dans results/
#include "rf/experiment/KnnExperiment.h"
#include "rf/experiment/ProtocolStudy.h"
#include "rf/experiment/VoteExperiment.h"
#include "rf/io/DescriptorLoader.h"
#include "rf/preprocessing/Normalizer.h"
#include "rf/protocol/Splitter.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace rf;

// Grille de l'etude (etape 2a)
static const std::vector<int> kValues = {1, 3, 5, 7, 9, 11};
static const std::vector<double> pValues = {1, 2, 3};
static const std::vector<NormalizationType> normValues = {
    NormalizationType::None, NormalizationType::MinMax, NormalizationType::ZScore};

// Un point de la grille et son score
struct KnnScore {
    KnnConfig config;
    GlobalMetrics metrics;
};

// Meilleur = plus grand taux, puis plus grande F-mesure, puis plus petit k
// (a resultat egal, le modele le plus simple), puis distance L2 (la plus classique)
static bool isBetter(const KnnScore& a, const KnnScore& b) {
    const double eps = 1e-12;
    if (a.metrics.recognitionRate > b.metrics.recognitionRate + eps) return true;
    if (a.metrics.recognitionRate < b.metrics.recognitionRate - eps) return false;
    if (a.metrics.f1FromMacro > b.metrics.f1FromMacro + eps) return true;
    if (a.metrics.f1FromMacro < b.metrics.f1FromMacro - eps) return false;
    if (a.config.k != b.config.k) return a.config.k < b.config.k;
    return a.config.p == 2 && b.config.p != 2;
}

static std::string distanceName(double p) { return makeDistance(p)->name(); }

static std::string configName(const KnnConfig& c) {
    std::ostringstream s;
    s << "k=" << c.k << ", " << distanceName(c.p) << ", " << normalizationName(c.normalization);
    return s.str();
}

static std::string percent(double rate) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(2) << rate * 100.0 << "%";
    return s.str();
}

static void printLine(char c = '=') { std::cout << std::string(78, c) << "\n"; }

static void printTitle(const std::string& title) {
    std::cout << "\n";
    printLine();
    std::cout << title << "\n";
    printLine();
}

// Ligne "taux / P / R / F1" d'une matrice de confusion (etape 3b)
static void printMetricsRow(const std::string& name, const std::string& setting, const GlobalMetrics& g) {
    std::cout << std::left << std::setw(10) << name << std::setw(26) << setting << std::right
              << std::fixed << std::setprecision(2) << std::setw(7) << g.recognitionRate * 100.0 << "%"
              << std::setw(7) << g.confusionRate * 100.0 << "%" << std::setprecision(3)
              << std::setw(8) << g.macroPrecision << std::setw(8) << g.macroRecall << std::setw(8)
              << g.f1FromMacro << std::setw(9) << g.macroF1 << "\n";
}

static void printMetricsHeader() {
    std::cout << std::left << std::setw(10) << "Methode" << std::setw(26) << "Reglage" << std::right
              << std::setw(8) << "T_reco" << std::setw(8) << "T_conf" << std::setw(8) << "P"
              << std::setw(8) << "R" << std::setw(8) << "F1" << std::setw(9) << "F1-macro" << "\n";
}

// Detail par classe : precision, rappel, F-mesure de chaque classe
static void printClassMetrics(const ConfusionMatrix& cm) {
    std::cout << "  Classe | VP  FP  FN | Precision  Rappel   F1\n";
    for (int c = 1; c <= cm.classCount(); ++c) {
        const ClassMetrics m = cm.classMetrics(c);
        std::cout << "  " << std::setw(6) << c << " | " << std::setw(2) << m.truePositives << "  "
                  << std::setw(2) << m.falsePositives << "  " << std::setw(2) << m.falseNegatives
                  << " | " << std::fixed << std::setprecision(3) << std::setw(9) << m.precision
                  << std::setw(8) << m.recall << std::setw(7) << m.f1 << "\n";
    }
}

int main(int argc, char** argv) {
    std::string root = "data/=SharvitB2/=Signatures";
    bool exportCsv = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--csv") exportCsv = true;
        else root = arg;
    }

    try {
        if (exportCsv) fs::create_directories("results");
        const DescriptorLoader loader(root);
        const LeaveOneOut loo;
        const int C = 6;
        const std::vector<Dataset> ds = loader.loadAll(C);

        // ==================================================================
        // 1. ETAPE 2a : choix de k et de la distance
        // ==================================================================
        printTitle("1. ETAPE 2a : k-NN - choix de k et de la distance (6 classes, LOO)\n"
                   "   Case = taux de reconnaissance / F-mesure");

        std::ofstream csvGrid;
        if (exportCsv) {
            csvGrid.open("results/knn_etude_k_distance_6.csv");
            csvGrid << "descripteur,normalisation,distance,k,t_reco,precision,rappel,f1,f1_macro\n";
        }

        std::vector<KnnScore> best(ds.size());
        // Pour les tableaux de synthese : somme des taux par k et par distance
        std::vector<double> sumByK(kValues.size(), 0.0), sumByP(pValues.size(), 0.0);
        int cellsPerK = 0;

        for (size_t m = 0; m < ds.size(); ++m) {
            std::cout << "\n--- " << ds[m].name << " (dimension " << ds[m].dimension << ") ---\n";
            std::cout << "norm     dist |";
            for (int k : kValues) std::cout << "     k=" << std::left << std::setw(6) << k << std::right;
            std::cout << "\n";

            bool first = true;
            for (NormalizationType norm : normValues) {
                for (size_t pi = 0; pi < pValues.size(); ++pi) {
                    const double p = pValues[pi];
                    std::cout << std::left << std::setw(9) << normalizationName(norm) << std::setw(5)
                              << distanceName(p) << std::right << "|";
                    for (size_t ki = 0; ki < kValues.size(); ++ki) {
                        const KnnConfig cfg{kValues[ki], p, norm};
                        const GlobalMetrics g = evaluateKnn(ds[m], C, cfg, loo).globalMetrics();
                        const KnnScore score{cfg, g};
                        if (first || isBetter(score, best[m])) best[m] = score;
                        first = false;
                        sumByK[ki] += g.recognitionRate;
                        sumByP[pi] += g.recognitionRate;

                        std::cout << " " << std::fixed << std::setprecision(1) << std::setw(5)
                                  << g.recognitionRate * 100.0 << "/" << std::setprecision(3)
                                  << g.f1FromMacro;
                        if (csvGrid.is_open())
                            csvGrid << ds[m].name << "," << normalizationName(norm) << ","
                                    << distanceName(p) << "," << cfg.k << "," << g.recognitionRate
                                    << "," << g.macroPrecision << "," << g.macroRecall << ","
                                    << g.f1FromMacro << "," << g.macroF1 << "\n";
                    }
                    std::cout << "\n";
                }
            }
            std::cout << "=> Meilleur reglage : " << configName(best[m].config) << " ("
                      << percent(best[m].metrics.recognitionRate) << ", F1="
                      << std::setprecision(3) << best[m].metrics.f1FromMacro << ")\n";
        }
        cellsPerK = static_cast<int>(ds.size() * normValues.size() * pValues.size());
        const int cellsPerP = static_cast<int>(ds.size() * normValues.size() * kValues.size());

        std::cout << "\n--- Effet moyen de k (moyenne sur les 5 descripteurs, 3 normalisations, 3 distances) ---\n";
        for (size_t ki = 0; ki < kValues.size(); ++ki)
            std::cout << "  k=" << std::left << std::setw(3) << kValues[ki] << std::right << ": "
                      << percent(sumByK[ki] / cellsPerK) << "\n";
        std::cout << "--- Effet moyen de la distance (moyenne sur 5 descripteurs, 3 normalisations, 6 valeurs de k) ---\n";
        for (size_t pi = 0; pi < pValues.size(); ++pi)
            std::cout << "  " << std::left << std::setw(5) << distanceName(pValues[pi]) << std::right
                      << ": " << percent(sumByP[pi] / cellsPerP) << "\n";

        std::cout << "\nRemarque : les reglages sont choisis et evalues sur les memes donnees (LOO) ;\n"
                     "le meilleur taux est donc legerement optimiste.\n";

        // ==================================================================
        // 2. ETAPES 2c et 3b : taux de reconnaissance et F-mesure (k-NN et vote)
        // ==================================================================
        printTitle("2. ETAPES 2c & 3b : taux de reconnaissance et F-mesure (6 classes, LOO)\n"
                   "   P, R : precision et rappel moyens ; F1 = 2PR/(P+R) (cours) ; F1-macro = moyenne des F1");

        std::ofstream csvMetrics;
        if (exportCsv) {
            csvMetrics.open("results/knn_vote_metriques_6.csv");
            csvMetrics << "methode,reglage,t_reco,t_conf,precision,rappel,f1,f1_macro,egalites,unanimes\n";
        }
        auto writeMetrics = [&](const std::string& name, const std::string& setting,
                                const GlobalMetrics& g, int ties, int unanimous) {
            if (csvMetrics.is_open())
                csvMetrics << name << ",\"" << setting << "\"," << g.recognitionRate << ","
                           << g.confusionRate << "," << g.macroPrecision << "," << g.macroRecall << ","
                           << g.f1FromMacro << "," << g.macroF1 << "," << ties << "," << unanimous << "\n";
        };

        std::cout << "\n--- k-NN : reglage de reference (k=1, L2, adaptee) et meilleur reglage ---\n";
        printMetricsHeader();
        const VoteConfig reference = adaptedVoteConfig(1, 2);
        for (size_t m = 0; m < ds.size(); ++m) {
            const GlobalMetrics gRef = evaluateKnn(ds[m], C, reference.members[m], loo).globalMetrics();
            printMetricsRow(ds[m].name, configName(reference.members[m]), gRef);
            printMetricsRow("", configName(best[m].config), best[m].metrics);
            writeMetrics(ds[m].name, configName(reference.members[m]), gRef, 0, 0);
            writeMetrics(ds[m].name, configName(best[m].config), best[m].metrics, 0, 0);
        }

        // Vote "optimise" : chaque descripteur vote avec son meilleur reglage
        VoteConfig optimized;
        for (const KnnScore& s : best) optimized.members.push_back(s.config);

        struct NamedVote {
            std::string name;
            VoteConfig config;
        };
        std::vector<NamedVote> votes = {
            {"adaptee k=1 L2", adaptedVoteConfig(1, 2)},
            {"MinMax k=1 L2", uniformVoteConfig(1, 2, NormalizationType::MinMax)},
            {"adaptee k=3 L1", adaptedVoteConfig(3, 1)},
            {"optimise", optimized},
        };

        std::cout << "\n--- Vote majoritaire des 5 descripteurs ---\n";
        std::cout << "(departage des egalites : confiance = score de confiance, proche = plus petite distance)\n";
        std::cout << std::left << std::setw(10) << "Methode" << std::setw(26) << "Reglage" << std::right
                  << std::setw(8) << "T_reco" << std::setw(8) << "T_conf" << std::setw(8) << "P"
                  << std::setw(8) << "R" << std::setw(8) << "F1" << std::setw(9) << "F1-macro"
                  << "   egal. unan.\n";
        VoteEvaluation bestVote{ConfusionMatrix(C), 0, 0};
        std::string bestVoteName;
        double bestVoteRate = -1.0;
        for (const NamedVote& v : votes) {
            for (TieBreak tb : {TieBreak::ConfidenceScore, TieBreak::NearestDistance}) {
                VoteConfig cfg = v.config;
                cfg.tieBreak = tb;
                const VoteEvaluation ev = evaluateVote(ds, C, cfg, loo);
                const GlobalMetrics g = ev.confusion.globalMetrics();
                const std::string setting =
                    v.name + (tb == TieBreak::ConfidenceScore ? " /confiance" : " /proche");
                std::cout << std::left << std::setw(10) << "VOTE" << std::setw(26) << setting
                          << std::right << std::fixed << std::setprecision(2) << std::setw(7)
                          << g.recognitionRate * 100.0 << "%" << std::setw(7) << g.confusionRate * 100.0
                          << "%" << std::setprecision(3) << std::setw(8) << g.macroPrecision
                          << std::setw(8) << g.macroRecall << std::setw(8) << g.f1FromMacro
                          << std::setw(9) << g.macroF1 << std::setw(7) << ev.ties << std::setw(6)
                          << ev.unanimous << "\n";
                writeMetrics("VOTE", setting, g, ev.ties, ev.unanimous);
                if (g.recognitionRate > bestVoteRate + 1e-12) {
                    bestVoteRate = g.recognitionRate;
                    bestVote = ev;
                    bestVoteName = setting;
                }
            }
        }
        std::cout << "\nReglages du vote optimise :\n";
        for (size_t m = 0; m < ds.size(); ++m)
            std::cout << "  " << std::left << std::setw(4) << ds[m].name << std::right << " : "
                      << configName(optimized.members[m]) << "\n";

        std::cout << "\n--- Meilleur vote (" << bestVoteName << ") : detail par classe ---\n";
        bestVote.confusion.print(std::cout, "Matrice de confusion du vote (6 classes, LOO)");
        printClassMetrics(bestVote.confusion);
        if (exportCsv) bestVote.confusion.exportCsv("results/cm_vote_6_meilleur.csv");

        // ==================================================================
        // 3. ETAPE 4a : effet du protocole de test
        // ==================================================================
        printTitle("3. ETAPE 4a : effet du protocole de test (6 puis 18 classes)\n"
                   "   T_reco et F1 : tous les plis cumules ; moy +/- ecart-type, min-max : taux pli par pli");

        std::vector<std::unique_ptr<Splitter>> protocols;
        protocols.push_back(std::make_unique<StratifiedKFold>(2));
        protocols.push_back(std::make_unique<StratifiedKFold>(4));
        protocols.push_back(std::make_unique<StratifiedKFold>(6));
        protocols.push_back(std::make_unique<LeaveOneOut>());

        std::ofstream csvProto;
        if (exportCsv) {
            csvProto.open("results/protocoles_4a.csv");
            csvProto << "methode,reglage,protocole,apprentissage,test,plis,t_reco,f1,moyenne_plis,"
                        "ecart_type_plis,min_pli,max_pli\n";
        }

        auto printProtocol = [&](const std::string& name, const std::string& setting,
                                 const ProtocolResult& r) {
            const GlobalMetrics g = r.confusion.globalMetrics();
            std::ostringstream split;
            split << r.trainSize << "/" << r.testSize;
            std::cout << "  " << std::left << std::setw(8) << r.protocol << std::setw(9) << split.str()
                      << std::right << std::setw(5) << r.foldRates.size() << " |" << std::fixed
                      << std::setprecision(2) << std::setw(7) << g.recognitionRate * 100.0 << "%"
                      << std::setprecision(3) << std::setw(7) << g.f1FromMacro << " |"
                      << std::setprecision(2) << std::setw(7) << r.meanFoldRate() * 100.0 << " +/-"
                      << std::setw(6) << r.stdFoldRate() * 100.0 << " | " << std::setw(6)
                      << r.minFoldRate() * 100.0 << " - " << std::setw(6) << r.maxFoldRate() * 100.0
                      << "\n";
            if (csvProto.is_open())
                csvProto << name << ",\"" << setting << "\"," << r.protocol << "," << r.trainSize << ","
                         << r.testSize << "," << r.foldRates.size() << "," << g.recognitionRate << ","
                         << g.f1FromMacro << "," << r.meanFoldRate() << "," << r.stdFoldRate() << ","
                         << r.minFoldRate() << "," << r.maxFoldRate() << "\n";
        };
        auto printProtocolHeader = [](const std::string& title) {
            std::cout << "\n--- " << title << " ---\n";
            std::cout << "  Protocole App/Test  Plis | T_reco     F1 |  moy. +/- e.-t. |  min  -  max (%)\n";
        };

        // Detail par methode, sur 6 classes (perimetre de l'etape 2) puis 18 classes,
        // ou les differences entre protocoles sont plus visibles
        auto protocolStudy = [&](const std::vector<Dataset>& data, int classCount) {
            const std::string suffix = " - " + std::to_string(classCount) + " classes";
            for (size_t m = 0; m < data.size(); ++m) {
                printProtocolHeader(data[m].name + " (" + configName(best[m].config) + ")" + suffix);
                for (const auto& proto : protocols)
                    printProtocol(data[m].name + "_" + std::to_string(classCount), configName(best[m].config),
                                  knnProtocolResult(data[m], classCount, best[m].config, *proto));
            }
            for (const NamedVote& v : {votes[0], votes[3]}) {
                printProtocolHeader("VOTE " + v.name + suffix);
                for (const auto& proto : protocols)
                    printProtocol("VOTE_" + std::to_string(classCount), v.name,
                                  voteProtocolResult(data, classCount, v.config, *proto));
            }
        };
        protocolStudy(ds, C);
        const std::vector<Dataset> ds18 = loader.loadAll(18);
        protocolStudy(ds18, 18);
        std::cout << "\nRemarque : en LOO chaque pli ne teste qu'un echantillon (taux 0 % ou 100 %) ;\n"
                     "son ecart-type pli par pli ne mesure donc pas la stabilite comme en k-fold.\n";

        // Effet de k selon le protocole : moins d'exemples d'apprentissage par classe
        // (6 en 2-fold, 11 en LOO) => les grandes valeurs de k sont penalisees
        std::cout << "\n--- Effet de k selon le protocole (6 classes, taux moyen des 5 descripteurs,\n"
                     "    distance et normalisation du meilleur reglage) ---\n";
        std::ofstream csvKProto;
        if (exportCsv) {
            csvKProto.open("results/knn_k_selon_protocole_6.csv");
            csvKProto << "protocole,k,t_reco_moyen\n";
        }
        std::cout << "  Protocole ";
        for (int k : kValues) std::cout << "   k=" << std::left << std::setw(4) << k << std::right;
        std::cout << "\n";
        for (const auto& proto : protocols) {
            std::cout << "  " << std::left << std::setw(9) << proto->name() << std::right;
            for (int k : kValues) {
                double sum = 0.0;
                for (size_t m = 0; m < ds.size(); ++m) {
                    KnnConfig cfg = best[m].config;
                    cfg.k = k;
                    sum += evaluateKnn(ds[m], C, cfg, *proto).recognitionRate();
                }
                std::cout << std::fixed << std::setprecision(2) << std::setw(8)
                          << sum / ds.size() * 100.0 << "%";
                if (csvKProto.is_open())
                    csvKProto << proto->name() << "," << k << "," << sum / ds.size() << "\n";
            }
            std::cout << "\n";
        }

    } catch (const std::exception& e) {
        std::cerr << "Erreur : " << e.what() << "\n";
        return 1;
    }
    return 0;
}
