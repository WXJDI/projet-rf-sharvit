// main_b.cpp - Programme experimental complet pour la partie B (binome)
// Couvre :
//   - Etape 2b & 3b : k-means (6 classes) + matrice de confusion commune (hongrois, ARI, NMI, Purete)
//   - Etape 3a      : comparaison des protocoles (Holdout 50/50, 4-fold, 6-fold, LOO)
//   - Etape 3c      : courbes Precision/Rappel et AUC (K=12) pour Vote majoritaire vs 5 methodes
//   - Etape 4b      : evolution du taux de reconnaissance (2a k-NN et 2c Vote) pour 6, 12 et 18 classes
// Compilation : make rf_b
// Execution   : ./rf_b [dossier_Signatures] [--csv]
#include "data.h"
#include "evaluation.h"
#include "kmeans.h"
#include "knn.h"
#include "vote.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static std::vector<int> extraireLabels(const std::vector<Sample>& samples) {
    std::vector<int> y;
    y.reserve(samples.size());
    for (const auto& s : samples) y.push_back(s.classe);
    return y;
}

static void splitStratifiedFold(const std::vector<Sample>& samples,
                                int nbFolds,
                                int foldTest,
                                std::vector<Sample>& train,
                                std::vector<Sample>& test) {
    train.clear();
    test.clear();
    for (const auto& s : samples) {
        if ((s.numero - 1) % nbFolds == foldTest) test.push_back(s);
        else train.push_back(s);
    }
}

static void evaluerKMeansComplet(const Dataset& ds,
                                 int nbClasses,
                                 TypeNorm normType,
                                 InitKMeans init,
                                 DistanceKMeans dist,
                                 int k,
                                 std::ofstream* csvOut = nullptr) {
    std::vector<Sample> data = ds.samples;
    if (normType != TypeNorm::Aucune) {
        Normaliseur norm(normType);
        norm.fit(data);
        norm.apply(data);
    }
    KMeansParams params;
    params.k = k;
    params.init = init;
    params.distance = dist;
    params.nbRestarts = 30;
    params.maxIter = 100;
    params.seed = 42;

    KMeansResult km = executerKMeans(data, params);
    EvaluationClustering ev = evaluerClustering(k, nbClasses, km.assignments, extraireLabels(data));
    MetriquesGlobales g = ev.matriceConfusion.metriquesGlobales();

    if (csvOut && csvOut->is_open()) {
        *csvOut << ds.nom << "," << nomNorm(normType) << "," << nomInitKMeans(init) << ","
                << nomDistanceKMeans(dist) << "," << k << "," << km.sse << ","
                << ev.purete << "," << g.tauxReconnaissance << "," << g.f1DepuisMacro << ","
                << ev.adjustedRandIndex << "," << ev.nmi << "\n";
    }

    std::cout << std::left << std::setw(5) << ds.nom
              << std::setw(9) << nomNorm(normType)
              << std::setw(11) << nomInitKMeans(init)
              << std::setw(4) << nomDistanceKMeans(dist)
              << " k=" << std::setw(3) << k
              << std::right << std::fixed
              << " | SSE=" << std::setw(12) << std::setprecision(3) << km.sse
              << " | Pur=" << std::setw(6) << std::setprecision(2) << ev.purete * 100.0 << "%"
              << " | T_reco=" << std::setw(6) << g.tauxReconnaissance * 100.0 << "%"
              << " | F1=" << std::setw(6) << std::setprecision(4) << g.f1DepuisMacro
              << " | ARI=" << std::setw(6) << ev.adjustedRandIndex
              << " | NMI=" << std::setw(6) << ev.nmi
              << "\n";
}

static double evaluerKMeansKFoldReco(const Dataset& ds, int nbClasses, TypeNorm normType, int nbFolds) {
    MatriceConfusion mc(nbClasses);
    for (int f = 0; f < nbFolds; ++f) {
        std::vector<Sample> train, test;
        splitStratifiedFold(ds.samples, nbFolds, f, train, test);
        if (normType != TypeNorm::Aucune) {
            Normaliseur norm(normType);
            norm.fit(train);
            norm.apply(train);
            norm.apply(test);
        }
        KMeansParams params;
        params.k = nbClasses;
        params.nbRestarts = 30;
        params.seed = 42 + static_cast<unsigned int>(f) * 100;
        KMeansResult km = executerKMeans(train, params);
        EvaluationClustering evTrain =
            evaluerClustering(nbClasses, nbClasses, km.assignments, extraireLabels(train));
        std::vector<int> clTest = predireClusters(test, km.centroids, params.distance);
        for (size_t i = 0; i < test.size(); ++i) {
            mc.ajouter(test[i].classe, evTrain.correspondanceClusterClasse[clTest[i]]);
        }
    }
    return mc.tauxReconnaissance();
}

static void afficherLignePR(const std::string& nom, const ResultatPR& pr) {
    std::cout << std::left << std::setw(16) << nom << std::right << std::fixed << std::setprecision(4)
              << " | P@1=" << pr.courbe[0].precision
              << " | P@6=" << pr.courbe[5].precision
              << " | P@12=" << pr.precisionFinale
              << " | R@12=" << pr.rappelFinal
              << " | F1@12=" << pr.f1Finale
              << " | MAP=" << pr.map
              << " | AUC=" << pr.aucTrapezes
              << " (norm=" << pr.aucNormalisee << ")\n";
}

int main(int argc, char** argv) {
    std::string racine = "data/=SharvitB2/=Signatures";
    bool exportCSV = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--csv") exportCSV = true;
        else racine = a;
    }

    try {
        if (exportCSV) fs::create_directories("resultats");

        // ==================================================================
        // PARTIE 1 : k-means et evaluation (6 premieres classes) - Etapes 2b & 3b
        // ==================================================================
        const int C6 = 6;
        std::vector<Dataset> ds6 = chargerTous(racine, C6);

        std::cout << "========================================================================\n";
        std::cout << "1. ETAPES 2b & 3b : k-means (6 premieres classes, 72 echantillons, k=6)\n";
        std::cout << "========================================================================\n";
        std::ofstream fKmNorm;
        if (exportCSV) {
            fKmNorm.open("resultats/kmeans_6_norm.csv");
            fKmNorm << "descripteur,norm,init,dist,k,sse,purete,t_reco,f1,ari,nmi\n";
        }
        for (const auto& ds : ds6) {
            for (TypeNorm t : {TypeNorm::Aucune, TypeNorm::MinMax, TypeNorm::ZScore}) {
                evaluerKMeansComplet(ds, C6, t, InitKMeans::KMeansPlusPlus,
                                     DistanceKMeans::Euclidienne, C6,
                                     exportCSV ? &fKmNorm : nullptr);
            }
            std::cout << "------------------------------------------------------------------------\n";
        }

        std::cout << "\n--- Matrices de confusion detaillees (k-means, C=6, config adaptee) ---\n";
        for (const auto& ds : ds6) {
            TypeNorm tn = (ds.nom == "GFD") ? TypeNorm::Aucune : TypeNorm::MinMax;
            std::vector<Sample> data = ds.samples;
            if (tn != TypeNorm::Aucune) {
                Normaliseur norm(tn);
                norm.fit(data);
                norm.apply(data);
            }
            KMeansParams p;
            p.k = C6;
            p.nbRestarts = 30;
            KMeansResult km = executerKMeans(data, p);
            EvaluationClustering ev = evaluerClustering(C6, C6, km.assignments, extraireLabels(data));
            afficherEvaluationClustering(std::cout, ev, ds.nom + " (" + nomNorm(tn) + ", k=6)");
            if (exportCSV) {
                ev.matriceConfusion.exporterCSV("resultats/cm_kmeans_6_" + ds.nom + ".csv");
            }
            std::cout << "\n";
        }

        std::cout << "--- Effet de k (methode du coude + ARI/NMI, C=6, MinMax sauf GFD brut) ---\n";
        std::ofstream fKmK;
        if (exportCSV) {
            fKmK.open("resultats/kmeans_6_k_sweep.csv");
            fKmK << "descripteur,norm,init,dist,k,sse,purete,t_reco,f1,ari,nmi\n";
        }
        for (const auto& ds : ds6) {
            TypeNorm tn = (ds.nom == "GFD") ? TypeNorm::Aucune : TypeNorm::MinMax;
            for (int k : {4, 6, 8, 10, 12}) {
                evaluerKMeansComplet(ds, C6, tn, InitKMeans::KMeansPlusPlus,
                                     DistanceKMeans::Euclidienne, k,
                                     exportCSV ? &fKmK : nullptr);
            }
            std::cout << "------------------------------------------------------------------------\n";
        }

        // ==================================================================
        // PARTIE 2 : Protocole de test (Etape 3a) - Comparaison sur 6 classes
        // ==================================================================
        std::cout << "\n========================================================================\n";
        std::cout << "2. ETAPE 3a : Comparaison des protocoles (6 classes, L2, k=1)\n";
        std::cout << "========================================================================\n";
        std::cout << "Methode  Norm     | 2-fold(6/6) | 4-fold(9/3) | 6-fold(10/2) | LOO(11/1)\n";
        for (const auto& ds : ds6) {
            TypeNorm tn = (ds.nom == "GFD" || ds.nom == "ART") ? TypeNorm::Aucune : TypeNorm::MinMax;
            double r2 = evaluerKNN_KFold(ds, C6, 1, DistanceKNN::Euclidienne, tn, 2).tauxReconnaissance();
            double r4 = evaluerKNN_KFold(ds, C6, 1, DistanceKNN::Euclidienne, tn, 4).tauxReconnaissance();
            double r6 = evaluerKNN_KFold(ds, C6, 1, DistanceKNN::Euclidienne, tn, 6).tauxReconnaissance();
            double r12 = evaluerKNN_LOO(ds, C6, 1, DistanceKNN::Euclidienne, tn).tauxReconnaissance();
            std::cout << std::left << std::setw(9) << ds.nom << std::setw(9) << nomNorm(tn)
                      << std::right << std::fixed << std::setprecision(2)
                      << "|   " << std::setw(6) << r2 * 100.0 << "%   "
                      << "|   " << std::setw(6) << r4 * 100.0 << "%   "
                      << "|    " << std::setw(6) << r6 * 100.0 << "%   "
                      << "|  " << std::setw(6) << r12 * 100.0 << "%\n";
        }
        {
            VoteConfig cfgAdap = creerVoteConfigAdaptee(1, DistanceKNN::Euclidienne);
            double v2 = evaluerVote_KFold(ds6, C6, cfgAdap, 2).matrice.tauxReconnaissance();
            double v4 = evaluerVote_KFold(ds6, C6, cfgAdap, 4).matrice.tauxReconnaissance();
            double v6 = evaluerVote_KFold(ds6, C6, cfgAdap, 6).matrice.tauxReconnaissance();
            double v12 = evaluerVote_LOO(ds6, C6, cfgAdap).matrice.tauxReconnaissance();
            std::cout << std::left << std::setw(9) << "VOTE_5M" << std::setw(9) << "adaptee"
                      << std::right << std::fixed << std::setprecision(2)
                      << "|   " << std::setw(6) << v2 * 100.0 << "%   "
                      << "|   " << std::setw(6) << v4 * 100.0 << "%   "
                      << "|    " << std::setw(6) << v6 * 100.0 << "%   "
                      << "|  " << std::setw(6) << v12 * 100.0 << "%\n";
        }
        std::cout << "\nGeneralisation k-means (k=6, appariement appris sur train seul) :\n";
        for (const auto& ds : ds6) {
            TypeNorm tn = (ds.nom == "GFD" || ds.nom == "ART") ? TypeNorm::Aucune : TypeNorm::MinMax;
            double k2 = evaluerKMeansKFoldReco(ds, C6, tn, 2);
            double k4 = evaluerKMeansKFoldReco(ds, C6, tn, 4);
            double k6 = evaluerKMeansKFoldReco(ds, C6, tn, 6);
            std::cout << std::left << std::setw(9) << ds.nom << std::setw(9) << nomNorm(tn)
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

        for (const std::string& titreCfg : {"Uniforme MinMax", "Uniforme Brut", "Normalisation Adaptee"}) {
            VoteConfig cfg = (titreCfg == "Uniforme MinMax")
                                 ? creerVoteConfigUniforme(1, DistanceKNN::Euclidienne, TypeNorm::MinMax)
                                 : (titreCfg == "Uniforme Brut")
                                       ? creerVoteConfigUniforme(1, DistanceKNN::Euclidienne, TypeNorm::Aucune)
                                       : creerVoteConfigAdaptee(1, DistanceKNN::Euclidienne);
            std::cout << "--- " << titreCfg << " ---\n";
            for (int m = 0; m < 5; ++m) {
                ResultatPR pr = evaluerPR_KNN_LOO(ds6[m], C6, cfg.distParMethode[m], cfg.normParMethode[m], 12);
                afficherLignePR(ds6[m].nom, pr);
                if (exportCSV && titreCfg == "Normalisation Adaptee") {
                    exporterCourbePRCSV("resultats/pr_6_" + ds6[m].nom + ".csv", pr);
                }
            }
            for (StrategieVotePR st : {StrategieVotePR::VoteTopK, StrategieVotePR::Borda, StrategieVotePR::CombSUM}) {
                ResultatPR prV = evaluerPR_Vote_LOO(ds6, C6, cfg, st, 12);
                afficherLignePR(std::string("VOTE_") + nomStrategieVotePR(st), prV);
                if (exportCSV && titreCfg == "Normalisation Adaptee") {
                    exporterCourbePRCSV(std::string("resultats/pr_6_VOTE_") + nomStrategieVotePR(st) + ".csv", prV);
                }
            }
        }

        // Detail des 12 points de la courbe PR pour VoteTopK vs ART (config adaptee)
        {
            VoteConfig cfgAdap = creerVoteConfigAdaptee(1, DistanceKNN::Euclidienne);
            ResultatPR prVote = evaluerPR_Vote_LOO(ds6, C6, cfgAdap, StrategieVotePR::VoteTopK, 12);
            std::cout << "\nDetail rang par rang (1..12) pour VOTE_VoteTopK (config adaptee, C=6) :\n";
            for (const auto& pt : prVote.courbe) {
                std::cout << "  rang " << std::setw(2) << pt.rang
                          << " : Rappel=" << std::fixed << std::setprecision(4) << pt.rappel
                          << ", Precision=" << pt.precision << "\n";
            }
        }

        // ==================================================================
        // PARTIE 4 : Etape 4b - Comparaison 6, 12 et 18 classes (2a k-NN & 2c Vote)
        // ==================================================================
        std::cout << "\n========================================================================\n";
        std::cout << "4. ETAPE 4b : Evolution 6, 12 et 18 classes (2a k-NN & 2c Vote majoritaire)\n";
        std::cout << "========================================================================\n";

        std::ofstream f4b;
        if (exportCSV) {
            f4b.open("resultats/etape_4b_6_12_18.csv");
            f4b << "nbClasses,protocole,normalisation,k,ART,GFD,SA,YNG,ZRK,VOTE,egalites,unanime\n";
        }

        for (int nc : {6, 12, 18}) {
            std::vector<Dataset> ds = chargerTous(racine, nc);
            std::cout << "\n--- " << nc << " classes (" << nc * 12 << " echantillons) ---\n";

            // On compare k=1 et k=3, en LOO et en 4-fold, sous Brut, MinMax, ZScore et Adaptee
            for (int k : {1, 3}) {
                for (const std::string& nomCfg : {"Brut", "MinMax", "ZScore", "Adaptee"}) {
                    VoteConfig cfg =
                        (nomCfg == "Brut")    ? creerVoteConfigUniforme(k, DistanceKNN::Euclidienne, TypeNorm::Aucune)
                      : (nomCfg == "MinMax")  ? creerVoteConfigUniforme(k, DistanceKNN::Euclidienne, TypeNorm::MinMax)
                      : (nomCfg == "ZScore")  ? creerVoteConfigUniforme(k, DistanceKNN::Euclidienne, TypeNorm::ZScore)
                                              : creerVoteConfigAdaptee(k, DistanceKNN::Euclidienne);

                    std::cout << "  LOO  k=" << k << " [" << std::left << std::setw(7) << nomCfg << "] : ";
                    double accs[5];
                    for (int m = 0; m < 5; ++m) {
                        accs[m] = evaluerKNN_LOO(ds[m], nc, k, DistanceKNN::Euclidienne, cfg.normParMethode[m])
                                      .tauxReconnaissance();
                        std::cout << ds[m].nom << "=" << std::fixed << std::setprecision(2) << std::setw(5)
                                  << accs[m] * 100.0 << "% ";
                    }
                    ResultatVoteEval rv = evaluerVote_LOO(ds, nc, cfg);
                    double vAcc = rv.matrice.tauxReconnaissance();
                    std::cout << "| VOTE=" << std::setw(6) << vAcc * 100.0 << "% "
                              << "(eq=" << rv.nbEgalites << ", unan=" << rv.nbConsensusUnanime << "/" << nc * 12 << ")\n";

                    if (exportCSV) {
                        f4b << nc << ",LOO," << nomCfg << "," << k << ","
                            << accs[0] << "," << accs[1] << "," << accs[2] << ","
                            << accs[3] << "," << accs[4] << "," << vAcc << ","
                            << rv.nbEgalites << "," << rv.nbConsensusUnanime << "\n";
                    }
                }
            }

            // Verification complementaire en 4-fold stratifie (k=1, config Adaptee et MinMax)
            for (const std::string& nomCfg : {"MinMax", "Adaptee"}) {
                VoteConfig cfg = (nomCfg == "MinMax")
                                     ? creerVoteConfigUniforme(1, DistanceKNN::Euclidienne, TypeNorm::MinMax)
                                     : creerVoteConfigAdaptee(1, DistanceKNN::Euclidienne);
                std::cout << "  4F   k=1 [" << std::left << std::setw(7) << nomCfg << "] : ";
                double accs[5];
                for (int m = 0; m < 5; ++m) {
                    accs[m] = evaluerKNN_KFold(ds[m], nc, 1, DistanceKNN::Euclidienne, cfg.normParMethode[m], 4)
                                  .tauxReconnaissance();
                    std::cout << ds[m].nom << "=" << std::fixed << std::setprecision(2) << std::setw(5)
                              << accs[m] * 100.0 << "% ";
                }
                ResultatVoteEval rv = evaluerVote_KFold(ds, nc, cfg, 4);
                double vAcc = rv.matrice.tauxReconnaissance();
                std::cout << "| VOTE=" << std::setw(6) << vAcc * 100.0 << "% "
                          << "(eq=" << rv.nbEgalites << ", unan=" << rv.nbConsensusUnanime << "/" << nc * 12 << ")\n";

                if (exportCSV) {
                    f4b << nc << ",4-fold," << nomCfg << ",1,"
                        << accs[0] << "," << accs[1] << "," << accs[2] << ","
                        << accs[3] << "," << accs[4] << "," << vAcc << ","
                        << rv.nbEgalites << "," << rv.nbConsensusUnanime << "\n";
                }
            }
        }

        // Sauvegarde de la matrice de confusion du vote majoritaire sur 18 classes (LOO, k=1, Adaptee)
        {
            std::vector<Dataset> ds18 = chargerTous(racine, 18);
            VoteConfig cfg18 = creerVoteConfigAdaptee(1, DistanceKNN::Euclidienne);
            ResultatVoteEval rv18 = evaluerVote_LOO(ds18, 18, cfg18);
            std::cout << "\n";
            rv18.matrice.afficher(std::cout, "Matrice de confusion Vote Majoritaire (18 classes, LOO, k=1, Adaptee)");
            if (exportCSV) rv18.matrice.exporterCSV("resultats/cm_vote_18_adaptee.csv");
        }
    } catch (const std::exception& e) {
        std::cerr << "Erreur : " << e.what() << "\n";
        return 1;
    }
    return 0;
}
