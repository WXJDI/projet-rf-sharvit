// svm_study.cpp - Etape 2d (facultative) : SVM et comparaison avec le k-NN et le vote
//
// Couvre :
//   1. Recherche en grille de (C, gamma) pour le noyau RBF (6 classes, LOO),
//      pour chaque descripteur et pour les 5 descripteurs concatenes
//   2. Comparaison honnete SVM / k-NN / vote sur 6, 12 et 18 classes : le SVM
//      est evalue par validation imbriquee (pli externe 4-fold, choix de C et
//      gamma par 3-fold interne sur l'apprentissage seul)
//   3. Matrice de confusion du meilleur SVM sur 18 classes
//
// Compilation : make          Execution : build/svm_study [dossier_Signatures] [--csv]
//   --csv : ecrit aussi les resultats dans results/
#include "rf/experiment/KnnExperiment.h"
#include "rf/experiment/SvmExperiment.h"
#include "rf/experiment/VoteExperiment.h"
#include "rf/io/DescriptorLoader.h"
#include "rf/preprocessing/Normalizer.h"
#include "rf/protocol/Splitter.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace rf;

static void printTitle(const std::string& title) {
    std::cout << "\n" << std::string(78, '=') << "\n" << title << "\n" << std::string(78, '=') << "\n";
}

// Puissance de 2 lisible : 0.5 -> "2^-1"
static std::string pow2(double v) {
    std::ostringstream s;
    s << "2^" << static_cast<int>(std::lround(std::log2(v)));
    return s.str();
}

// Normalisation "adaptee" du k-NN (cf. knn_study) : ART et GFD bruts, sinon min-max
static NormalizationType knnNormalization(const std::string& name) {
    return (name == "ART" || name == "GFD") ? NormalizationType::None : NormalizationType::MinMax;
}

// Reglage le plus souvent choisi par la validation imbriquee
static std::string mostChosen(const std::vector<SvmParams>& chosen) {
    std::map<std::string, int> count;
    for (const SvmParams& p : chosen) count["C=" + pow2(p.C) + " g=" + pow2(p.gamma)]++;
    std::string best;
    int n = 0;
    for (const auto& [name, c] : count)
        if (c > n) { best = name; n = c; }
    std::ostringstream s;
    s << best << " (" << n << "/" << chosen.size() << ")";
    return s.str();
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
        const auto start = std::chrono::steady_clock::now();
        const DescriptorLoader loader(root);
        const SvmGrid grid = defaultSvmGrid();
        const LeaveOneOut loo;

        // ==================================================================
        // 1. Recherche en grille de (C, gamma), 6 classes, LOO
        // ==================================================================
        printTitle("1. SVM RBF : recherche en grille de (C, gamma) (6 classes, LOO, min-max)\n"
                   "   Case = taux de reconnaissance (%)");
        std::vector<Dataset> ds6 = loader.loadAll(6);
        ds6.push_back(concatenate(ds6));

        std::ofstream csvGrid;
        if (exportCsv) {
            csvGrid.open("results/svm_grille_6.csv");
            csvGrid << "descripteur,normalisation,C,gamma,t_reco,f1\n";
        }
        for (const Dataset& ds : ds6) {
            std::cout << "\n--- " << ds.name << " (dimension " << ds.dimension << ") ---\n";
            std::cout << "  C \\ gamma";
            for (double g : grid.gamma) std::cout << std::setw(7) << pow2(g);
            std::cout << "\n";
            double bestRate = -1, bestF1 = 0;
            SvmParams best;
            for (double C : grid.C) {
                std::cout << "  " << std::left << std::setw(9) << pow2(C) << std::right;
                for (double g : grid.gamma) {
                    const SvmConfig cfg{SvmParams{SvmKernel::Rbf, C, g}, NormalizationType::MinMax};
                    const GlobalMetrics m = evaluateSvm(ds, 6, cfg, loo).globalMetrics();
                    std::cout << std::fixed << std::setprecision(1) << std::setw(7) << m.recognitionRate * 100.0;
                    if (m.recognitionRate > bestRate + 1e-12) {
                        bestRate = m.recognitionRate;
                        bestF1 = m.f1FromMacro;
                        best = cfg.params;
                    }
                    if (csvGrid.is_open())
                        csvGrid << ds.name << ",min-max," << C << "," << g << "," << m.recognitionRate << ","
                                << m.f1FromMacro << "\n";
                }
                std::cout << "\n";
            }
            std::cout << "=> Meilleur : C=" << pow2(best.C) << ", gamma=" << pow2(best.gamma) << " ("
                      << std::setprecision(2) << bestRate * 100.0 << "%, F1=" << std::setprecision(3) << bestF1
                      << ")\n";
        }
        std::cout << "\nRemarque : comme pour le k-NN, choisir le meilleur reglage en regardant le LOO\n"
                     "est optimiste. La partie 2 corrige ce biais par validation imbriquee.\n";

        // ==================================================================
        // 2. Comparaison honnete SVM / k-NN / vote, 6, 12 et 18 classes
        // ==================================================================
        printTitle("2. Comparaison SVM / 1-NN / vote (protocole 4-fold stratifie)\n"
                   "   SVM : validation imbriquee (C et gamma choisis par 3-fold sur l'apprentissage seul)\n"
                   "   1-NN : L2, normalisation adaptee (ART, GFD bruts ; autres et CONCAT en min-max)");
        const StratifiedKFold outer(4);
        std::ofstream csvCmp;
        if (exportCsv) {
            csvCmp.open("results/svm_vs_knn.csv");
            csvCmp << "nbClasses,methode,svm_t_reco,svm_f1,knn_t_reco,knn_f1,svm_reglage\n";
        }
        ConfusionMatrix bestSvm18(18);
        std::string bestSvm18Name;
        double bestSvm18Rate = -1;

        for (int nc : {6, 12, 18}) {
            std::vector<Dataset> ds = loader.loadAll(nc);
            const VoteEvaluation vote = evaluateVote(ds, nc, adaptedVoteConfig(1, 2), outer);
            ds.push_back(concatenate(ds));

            std::cout << "\n--- " << nc << " classes (" << nc * 12 << " formes) ---\n";
            std::cout << "  Methode  |   SVM T_reco    F1 |  1-NN T_reco    F1 | reglage SVM le plus choisi\n";
            for (const Dataset& d : ds) {
                const NestedSvmResult svm = evaluateSvmNested(d, nc, NormalizationType::MinMax, grid, outer, 3);
                const GlobalMetrics gs = svm.confusion.globalMetrics();
                const KnnConfig knnCfg{1, 2, d.name == "CONCAT" ? NormalizationType::MinMax : knnNormalization(d.name)};
                const GlobalMetrics gk = evaluateKnn(d, nc, knnCfg, outer).globalMetrics();
                const std::string chosen = mostChosen(svm.chosen);
                std::cout << "  " << std::left << std::setw(8) << d.name << std::right << " |" << std::fixed
                          << std::setprecision(2) << std::setw(11) << gs.recognitionRate * 100.0 << "%"
                          << std::setprecision(3) << std::setw(7) << gs.f1FromMacro << " |" << std::setprecision(2)
                          << std::setw(11) << gk.recognitionRate * 100.0 << "%" << std::setprecision(3)
                          << std::setw(7) << gk.f1FromMacro << " | " << chosen << "\n";
                if (csvCmp.is_open())
                    csvCmp << nc << "," << d.name << "," << gs.recognitionRate << "," << gs.f1FromMacro << ","
                           << gk.recognitionRate << "," << gk.f1FromMacro << ",\"" << chosen << "\"\n";
                if (nc == 18 && gs.recognitionRate > bestSvm18Rate) {
                    bestSvm18Rate = gs.recognitionRate;
                    bestSvm18 = svm.confusion;
                    bestSvm18Name = d.name;
                }
            }
            const GlobalMetrics gv = vote.confusion.globalMetrics();
            std::cout << "  " << std::left << std::setw(8) << "VOTE" << std::right << " |" << std::setw(19) << "-"
                      << " |" << std::fixed << std::setprecision(2) << std::setw(11) << gv.recognitionRate * 100.0
                      << "%" << std::setprecision(3) << std::setw(7) << gv.f1FromMacro
                      << " | vote des 5 k-NN (1-NN, normalisation adaptee)\n";
            if (csvCmp.is_open())
                csvCmp << nc << ",VOTE,,," << gv.recognitionRate << "," << gv.f1FromMacro << ",\n";
        }

        // ==================================================================
        // 3. Matrice de confusion du meilleur SVM sur 18 classes
        // ==================================================================
        std::cout << "\n";
        bestSvm18.print(std::cout, "Matrice de confusion du SVM " + bestSvm18Name +
                                       " (18 classes, 4-fold, validation imbriquee)");
        if (exportCsv) bestSvm18.exportCsv("results/cm_svm_18_" + bestSvm18Name + ".csv");

        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cout << "\nDuree totale : " << std::fixed << std::setprecision(1) << seconds << " s\n";
    } catch (const std::exception& e) {
        std::cerr << "Erreur : " << e.what() << "\n";
        return 1;
    }
    return 0;
}
