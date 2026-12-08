// experiments.cpp - Programme d'experiences du projet
//
// Couvre :
//   - Etapes 2b & 3b : k-means (6 classes) + matrice de confusion (hongrois, ARI, NMI, purete)
//   - Etape 3a       : comparaison des protocoles (2-fold, 4-fold, 6-fold, LOO)
//   - Etape 3c       : courbes Precision/Rappel et AUC (K=12), 5 methodes et vote majoritaire
//   - Etape 4b       : taux de reconnaissance k-NN (2a) et vote (2c) pour 6, 12 et 18 classes
//
// Compilation : make          Execution : build/experiments [dossier_Signatures] [--csv]
//   --csv : ecrit aussi les resultats dans results/
#include "rf/clustering/KMeans.h"
#include "rf/evaluation/ClusteringEvaluation.h"
#include "rf/experiment/KnnExperiment.h"
#include "rf/experiment/VoteExperiment.h"
#include "rf/io/DescriptorLoader.h"
#include "rf/preprocessing/Normalizer.h"
#include "rf/protocol/Splitter.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace rf;

static constexpr double L2 = 2;  // distance euclidienne

static std::vector<int> labelsOf(const std::vector<Sample>& samples) {
    std::vector<int> y;
    y.reserve(samples.size());
    for (const auto& s : samples) y.push_back(s.label);
    return y;
}

// Normalise tous les echantillons (k-means non supervise : pas d'ensemble de test)
static std::vector<Sample> normalizedCopy(const std::vector<Sample>& samples, NormalizationType type) {
    std::vector<Sample> data = samples;
    auto normalizer = makeNormalizer(type);
    normalizer->fit(data);
    normalizer->transform(data);
    return data;
}

static void evaluateKMeansFull(const Dataset& ds, int classCount, NormalizationType norm,
                               KMeansInit init, KMeansDistance dist, int k,
                               std::ofstream* csvOut = nullptr) {
    const std::vector<Sample> data = normalizedCopy(ds.samples, norm);
    KMeansParams params;
    params.k = k;
    params.init = init;
    params.distance = dist;
    params.restarts = 30;
    params.maxIterations = 100;
    params.seed = 42;

    const KMeansResult km = runKMeans(data, params);
    const ClusteringEvaluation ev = evaluateClustering(k, classCount, km.assignments, labelsOf(data));
    const GlobalMetrics g = ev.confusion.globalMetrics();

    if (csvOut && csvOut->is_open()) {
        *csvOut << ds.name << "," << normalizationName(norm) << "," << kmeansInitName(init) << ","
                << kmeansDistanceName(dist) << "," << k << "," << km.sse << "," << ev.purity << ","
                << g.recognitionRate << "," << g.f1FromMacro << "," << ev.adjustedRandIndex << ","
                << ev.nmi << "\n";
    }

    std::cout << std::left << std::setw(5) << ds.name << std::setw(9) << normalizationName(norm)
              << std::setw(11) << kmeansInitName(init) << std::setw(4) << kmeansDistanceName(dist)
              << " k=" << std::setw(3) << k << std::right << std::fixed
              << " | SSE=" << std::setw(12) << std::setprecision(3) << km.sse
              << " | Pur=" << std::setw(6) << std::setprecision(2) << ev.purity * 100.0 << "%"
              << " | T_reco=" << std::setw(6) << g.recognitionRate * 100.0 << "%"
              << " | F1=" << std::setw(6) << std::setprecision(4) << g.f1FromMacro
              << " | ARI=" << std::setw(6) << ev.adjustedRandIndex
              << " | NMI=" << std::setw(6) << ev.nmi << "\n";
}

// k-means evalue en generalisation : clusters et appariement appris sur l'apprentissage,
// puis chaque echantillon de test prend la classe de son cluster le plus proche
static double kmeansKFoldRecognition(const Dataset& ds, int classCount, NormalizationType norm,
                                     int folds) {
    ConfusionMatrix confusion(classCount);
    const StratifiedKFold splitter(folds);
    int f = 0;
    for (const Fold& fold : splitter.split(ds.samples)) {
        const FoldData data = prepareFold(ds.samples, fold, norm);
        KMeansParams params;
        params.k = classCount;
        params.restarts = 30;
        params.seed = 42 + static_cast<unsigned int>(f++) * 100;
        const KMeansResult km = runKMeans(data.train, params);
        const ClusteringEvaluation evTrain =
            evaluateClustering(classCount, classCount, km.assignments, labelsOf(data.train));
        const std::vector<int> testClusters = predictClusters(data.test, km.centroids, params.distance);
        for (size_t i = 0; i < data.test.size(); ++i)
            confusion.add(data.test[i].label, evTrain.clusterToClass[testClusters[i]]);
    }
    return confusion.recognitionRate();
}

static void printPrecisionRecallLine(const std::string& name, const PrecisionRecallResult& pr) {
    std::cout << std::left << std::setw(16) << name << std::right << std::fixed << std::setprecision(4)
              << " | P@1=" << pr.curve[0].precision << " | P@6=" << pr.curve[5].precision
              << " | P@12=" << pr.finalPrecision << " | R@12=" << pr.finalRecall
              << " | F1@12=" << pr.finalF1 << " | MAP=" << pr.map << " | AUC=" << pr.aucTrapezoid
              << " (norm=" << pr.aucNormalized << ")\n";
}

// Normalisation "adaptee" utilisee pour les protocoles : ART et GFD bruts, sinon min-max
static NormalizationType adaptedNormalization(const std::string& descriptor) {
    return (descriptor == "GFD" || descriptor == "ART") ? NormalizationType::None
                                                        : NormalizationType::MinMax;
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

        // ==================================================================
        // PARTIE 1 : k-means et evaluation (6 premieres classes) - Etapes 2b & 3b
        // ==================================================================
        const int C6 = 6;
        const std::vector<Dataset> ds6 = loader.loadAll(C6);

        std::cout << "========================================================================\n";
        std::cout << "1. ETAPES 2b & 3b : k-means (6 premieres classes, 72 echantillons, k=6)\n";
        std::cout << "========================================================================\n";
        std::ofstream csvKmNorm;
        if (exportCsv) {
            csvKmNorm.open("results/kmeans_6_norm.csv");
            csvKmNorm << "descripteur,norm,init,dist,k,sse,purete,t_reco,f1,ari,nmi\n";
        }
        for (const auto& ds : ds6) {
            for (auto t : {NormalizationType::None, NormalizationType::MinMax, NormalizationType::ZScore})
                evaluateKMeansFull(ds, C6, t, KMeansInit::KMeansPlusPlus, KMeansDistance::Euclidean, C6,
                                   exportCsv ? &csvKmNorm : nullptr);
            std::cout << "------------------------------------------------------------------------\n";
        }

        std::cout << "\n--- Matrices de confusion detaillees (k-means, C=6, config adaptee) ---\n";
        for (const auto& ds : ds6) {
            const NormalizationType tn = (ds.name == "GFD") ? NormalizationType::None : NormalizationType::MinMax;
            const std::vector<Sample> data = normalizedCopy(ds.samples, tn);
            KMeansParams p;
            p.k = C6;
            p.restarts = 30;
            const KMeansResult km = runKMeans(data, p);
            const ClusteringEvaluation ev = evaluateClustering(C6, C6, km.assignments, labelsOf(data));
            printClusteringEvaluation(std::cout, ev, ds.name + " (" + normalizationName(tn) + ", k=6)");
            if (exportCsv) ev.confusion.exportCsv("results/cm_kmeans_6_" + ds.name + ".csv");
            std::cout << "\n";
        }

        std::cout << "--- Effet de k (methode du coude + ARI/NMI, C=6, MinMax sauf GFD brut) ---\n";
        std::ofstream csvKmK;
        if (exportCsv) {
            csvKmK.open("results/kmeans_6_k_sweep.csv");
            csvKmK << "descripteur,norm,init,dist,k,sse,purete,t_reco,f1,ari,nmi\n";
        }
        for (const auto& ds : ds6) {
            const NormalizationType tn = (ds.name == "GFD") ? NormalizationType::None : NormalizationType::MinMax;
            for (int k : {4, 6, 8, 10, 12})
                evaluateKMeansFull(ds, C6, tn, KMeansInit::KMeansPlusPlus, KMeansDistance::Euclidean, k,
                                   exportCsv ? &csvKmK : nullptr);
            std::cout << "------------------------------------------------------------------------\n";
        }

        // ==================================================================
        // PARTIE 2 : Protocole de test (Etape 3a) - Comparaison sur 6 classes
        // ==================================================================
        std::cout << "\n========================================================================\n";
        std::cout << "2. ETAPE 3a : Comparaison des protocoles (6 classes, L2, k=1)\n";
        std::cout << "========================================================================\n";
        std::cout << "Methode  Norm     | 2-fold(6/6) | 4-fold(9/3) | 6-fold(10/2) | LOO(11/1)\n";
        const StratifiedKFold kfold2(2), kfold4(4), kfold6(6);
        for (const auto& ds : ds6) {
            const KnnConfig cfg{1, L2, adaptedNormalization(ds.name)};
            const double r2 = evaluateKnn(ds, C6, cfg, kfold2).recognitionRate();
            const double r4 = evaluateKnn(ds, C6, cfg, kfold4).recognitionRate();
            const double r6 = evaluateKnn(ds, C6, cfg, kfold6).recognitionRate();
            const double r12 = evaluateKnn(ds, C6, cfg, loo).recognitionRate();
            std::cout << std::left << std::setw(9) << ds.name << std::setw(9)
                      << normalizationName(cfg.normalization) << std::right << std::fixed
                      << std::setprecision(2) << "|   " << std::setw(6) << r2 * 100.0 << "%   "
                      << "|   " << std::setw(6) << r4 * 100.0 << "%   "
                      << "|    " << std::setw(6) << r6 * 100.0 << "%   "
                      << "|  " << std::setw(6) << r12 * 100.0 << "%\n";
        }
        {
            const VoteConfig cfg = adaptedVoteConfig(1, L2);
            const double v2 = evaluateVote(ds6, C6, cfg, kfold2).confusion.recognitionRate();
            const double v4 = evaluateVote(ds6, C6, cfg, kfold4).confusion.recognitionRate();
            const double v6 = evaluateVote(ds6, C6, cfg, kfold6).confusion.recognitionRate();
            const double v12 = evaluateVote(ds6, C6, cfg, loo).confusion.recognitionRate();
            std::cout << std::left << std::setw(9) << "VOTE_5M" << std::setw(9) << "adaptee"
                      << std::right << std::fixed << std::setprecision(2)
                      << "|   " << std::setw(6) << v2 * 100.0 << "%   "
                      << "|   " << std::setw(6) << v4 * 100.0 << "%   "
                      << "|    " << std::setw(6) << v6 * 100.0 << "%   "
                      << "|  " << std::setw(6) << v12 * 100.0 << "%\n";
        }
        std::cout << "\nGeneralisation k-means (k=6, appariement appris sur train seul) :\n";
        for (const auto& ds : ds6) {
            const NormalizationType tn = adaptedNormalization(ds.name);
            const double k2 = kmeansKFoldRecognition(ds, C6, tn, 2);
            const double k4 = kmeansKFoldRecognition(ds, C6, tn, 4);
            const double k6 = kmeansKFoldRecognition(ds, C6, tn, 6);
            std::cout << std::left << std::setw(9) << ds.name << std::setw(9) << normalizationName(tn)
                      << std::right << std::fixed << std::setprecision(2)
                      << "|   " << std::setw(6) << k2 * 100.0 << "%   "
                      << "|   " << std::setw(6) << k4 * 100.0 << "%   "
                      << "|    " << std::setw(6) << k6 * 100.0 << "%\n";
        }

        // ==================================================================
        // PARTIE 3 : Etape 3c - Courbes Precision/Rappel et AUC (K=12, C=6)
        // ==================================================================
        std::cout << "\n========================================================================\n";
        std::cout << "3. ETAPE 3c : Courbes Precision/Rappel et AUC (K=12, C=6, LOO)\n";
        std::cout << "========================================================================\n";

        for (const std::string title : {"Uniforme MinMax", "Uniforme Brut", "Normalisation Adaptee"}) {
            const VoteConfig cfg = (title == "Uniforme MinMax") ? uniformVoteConfig(1, L2, NormalizationType::MinMax)
                                 : (title == "Uniforme Brut")   ? uniformVoteConfig(1, L2, NormalizationType::None)
                                                                : adaptedVoteConfig(1, L2);
            const bool exportThis = exportCsv && title == "Normalisation Adaptee";
            std::cout << "--- " << title << " ---\n";
            for (size_t m = 0; m < ds6.size(); ++m) {
                const PrecisionRecallResult pr = evaluateKnnPrecisionRecall(ds6[m], cfg.members[m], 12);
                printPrecisionRecallLine(ds6[m].name, pr);
                if (exportThis) exportPrecisionRecallCsv("results/pr_6_" + ds6[m].name + ".csv", pr);
            }
            for (RankFusion fusion : {RankFusion::VoteTopK, RankFusion::Borda, RankFusion::CombSum}) {
                const PrecisionRecallResult pr = evaluateVotePrecisionRecall(ds6, cfg, fusion, 12);
                printPrecisionRecallLine(std::string("VOTE_") + rankFusionName(fusion), pr);
                if (exportThis)
                    exportPrecisionRecallCsv(std::string("results/pr_6_VOTE_") + rankFusionName(fusion) + ".csv", pr);
            }
        }

        // Detail des 12 points de la courbe PR pour VoteTopK (config adaptee)
        {
            const PrecisionRecallResult pr =
                evaluateVotePrecisionRecall(ds6, adaptedVoteConfig(1, L2), RankFusion::VoteTopK, 12);
            std::cout << "\nDetail rang par rang (1..12) pour VOTE_VoteTopK (config adaptee, C=6) :\n";
            for (const auto& pt : pr.curve)
                std::cout << "  rang " << std::setw(2) << pt.rank << " : Rappel=" << std::fixed
                          << std::setprecision(4) << pt.recall << ", Precision=" << pt.precision << "\n";
        }

        // ==================================================================
        // PARTIE 4 : Etape 4b - Comparaison 6, 12 et 18 classes (2a k-NN & 2c Vote)
        // ==================================================================
        std::cout << "\n========================================================================\n";
        std::cout << "4. ETAPE 4b : Evolution 6, 12 et 18 classes (2a k-NN & 2c Vote majoritaire)\n";
        std::cout << "========================================================================\n";

        std::ofstream csv4b;
        if (exportCsv) {
            csv4b.open("results/etape_4b_6_12_18.csv");
            csv4b << "nbClasses,protocole,normalisation,k,ART,GFD,SA,YNG,ZRK,VOTE,egalites,unanime\n";
        }

        for (int nc : {6, 12, 18}) {
            const std::vector<Dataset> ds = loader.loadAll(nc);
            std::cout << "\n--- " << nc << " classes (" << nc * 12 << " echantillons) ---\n";

            // k=1 et k=3, en LOO, sous Brut, MinMax, ZScore et Adaptee
            for (int k : {1, 3}) {
                for (const std::string cfgName : {"Brut", "MinMax", "ZScore", "Adaptee"}) {
                    const VoteConfig cfg =
                        (cfgName == "Brut")     ? uniformVoteConfig(k, L2, NormalizationType::None)
                        : (cfgName == "MinMax") ? uniformVoteConfig(k, L2, NormalizationType::MinMax)
                        : (cfgName == "ZScore") ? uniformVoteConfig(k, L2, NormalizationType::ZScore)
                                                : adaptedVoteConfig(k, L2);

                    std::cout << "  LOO  k=" << k << " [" << std::left << std::setw(7) << cfgName << "] : ";
                    double acc[5];
                    for (int m = 0; m < 5; ++m) {
                        acc[m] = evaluateKnn(ds[m], nc, cfg.members[m], loo).recognitionRate();
                        std::cout << ds[m].name << "=" << std::fixed << std::setprecision(2) << std::setw(5)
                                  << acc[m] * 100.0 << "% ";
                    }
                    const VoteEvaluation rv = evaluateVote(ds, nc, cfg, loo);
                    const double voteAcc = rv.confusion.recognitionRate();
                    std::cout << "| VOTE=" << std::setw(6) << voteAcc * 100.0 << "% "
                              << "(eq=" << rv.ties << ", unan=" << rv.unanimous << "/" << nc * 12 << ")\n";

                    if (exportCsv)
                        csv4b << nc << ",LOO," << cfgName << "," << k << "," << acc[0] << "," << acc[1]
                              << "," << acc[2] << "," << acc[3] << "," << acc[4] << "," << voteAcc << ","
                              << rv.ties << "," << rv.unanimous << "\n";
                }
            }

            // Verification complementaire en 4-fold stratifie (k=1, config MinMax et Adaptee)
            for (const std::string cfgName : {"MinMax", "Adaptee"}) {
                const VoteConfig cfg = (cfgName == "MinMax") ? uniformVoteConfig(1, L2, NormalizationType::MinMax)
                                                             : adaptedVoteConfig(1, L2);
                std::cout << "  4F   k=1 [" << std::left << std::setw(7) << cfgName << "] : ";
                double acc[5];
                for (int m = 0; m < 5; ++m) {
                    acc[m] = evaluateKnn(ds[m], nc, cfg.members[m], kfold4).recognitionRate();
                    std::cout << ds[m].name << "=" << std::fixed << std::setprecision(2) << std::setw(5)
                              << acc[m] * 100.0 << "% ";
                }
                const VoteEvaluation rv = evaluateVote(ds, nc, cfg, kfold4);
                const double voteAcc = rv.confusion.recognitionRate();
                std::cout << "| VOTE=" << std::setw(6) << voteAcc * 100.0 << "% "
                          << "(eq=" << rv.ties << ", unan=" << rv.unanimous << "/" << nc * 12 << ")\n";

                if (exportCsv)
                    csv4b << nc << ",4-fold," << cfgName << ",1," << acc[0] << "," << acc[1] << ","
                          << acc[2] << "," << acc[3] << "," << acc[4] << "," << voteAcc << ","
                          << rv.ties << "," << rv.unanimous << "\n";
            }
        }

        // Matrice de confusion du vote majoritaire sur 18 classes (LOO, k=1, Adaptee)
        {
            const std::vector<Dataset> ds18 = loader.loadAll(18);
            const VoteEvaluation rv18 = evaluateVote(ds18, 18, adaptedVoteConfig(1, L2), loo);
            std::cout << "\n";
            rv18.confusion.print(std::cout, "Matrice de confusion Vote Majoritaire (18 classes, LOO, k=1, Adaptee)");
            if (exportCsv) rv18.confusion.exportCsv("results/cm_vote_18_adaptee.csv");
        }
    } catch (const std::exception& e) {
        std::cerr << "Erreur : " << e.what() << "\n";
        return 1;
    }
    return 0;
}
