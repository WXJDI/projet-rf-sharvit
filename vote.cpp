// vote.cpp - Implementation du vote majoritaire multi-descripteurs et de sa courbe P/R
#include "vote.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

VoteConfig creerVoteConfigUniforme(int k, DistanceKNN dist, TypeNorm norm) {
    return VoteConfig{
        std::vector<int>(5, k),
        std::vector<DistanceKNN>(5, dist),
        std::vector<TypeNorm>(5, norm),
        ModeDepartageVote::ScoreConfiance,
    };
}

VoteConfig creerVoteConfigAdaptee(int k, DistanceKNN dist) {
    // ART et GFD conservent leurs composantes basses frequences dominantes sans normalisation ;
    // SA, YNG et ZRK ont des echelles heterogenes et profitent de MinMax.
    return VoteConfig{
        std::vector<int>(5, k),
        std::vector<DistanceKNN>(5, dist),
        {TypeNorm::Aucune, TypeNorm::Aucune, TypeNorm::MinMax, TypeNorm::MinMax, TypeNorm::MinMax},
        ModeDepartageVote::ScoreConfiance,
    };
}

const char* nomStrategieVotePR(StrategieVotePR s) {
    switch (s) {
        case StrategieVotePR::VoteTopK: return "VoteTopK";
        case StrategieVotePR::Borda:    return "Borda";
        default:                        return "CombSUM";
    }
}

static void verifierDatasetsAlignes(const std::vector<Dataset>& datasets, const VoteConfig& cfg) {
    if (datasets.size() != 5) {
        throw std::invalid_argument("Le vote majoritaire attend exactement 5 descripteurs");
    }
    if (cfg.kParMethode.size() != 5 || cfg.distParMethode.size() != 5 || cfg.normParMethode.size() != 5) {
        throw std::invalid_argument("VoteConfig doit contenir 5 elements par parametre");
    }
    const size_t N = datasets[0].samples.size();
    for (int m = 1; m < 5; ++m) {
        if (datasets[m].samples.size() != N) {
            throw std::invalid_argument("Les 5 datasets doivent avoir le meme nombre d'echantillons");
        }
        for (size_t i = 0; i < N; ++i) {
            if (datasets[m].samples[i].classe != datasets[0].samples[i].classe ||
                datasets[m].samples[i].numero != datasets[0].samples[i].numero) {
                throw std::invalid_argument("Desalignement entre les echantillons des 5 descripteurs");
            }
        }
    }
}

// Agrege les 5 predictions k-NN pour un echantillon
static int agregerVotes(const std::vector<PredictionKNN>& preds,
                        int nbClasses,
                        ModeDepartageVote departage,
                        bool& egalite,
                        bool& unanime) {
    std::vector<int> votes(nbClasses + 1, 0);
    std::vector<double> scoreTie(nbClasses + 1, 0.0);
    std::vector<double> minDist(nbClasses + 1, std::numeric_limits<double>::infinity());

    for (const auto& p : preds) {
        votes[p.classe]++;
        scoreTie[p.classe] += p.confiance / (1.0 + p.distMin);
        minDist[p.classe] = std::min(minDist[p.classe], p.distMin);
    }

    int maxVotes = 0;
    for (int c = 1; c <= nbClasses; ++c) maxVotes = std::max(maxVotes, votes[c]);

    int nbMax = 0;
    int bestC = 1;
    for (int c = 1; c <= nbClasses; ++c) {
        if (votes[c] == maxVotes) {
            if (nbMax == 0) {
                bestC = c;
            } else {
                if (departage == ModeDepartageVote::ScoreConfiance) {
                    if (scoreTie[c] > scoreTie[bestC]) bestC = c;
                } else {
                    if (minDist[c] < minDist[bestC]) bestC = c;
                }
            }
            nbMax++;
        }
    }
    egalite = (nbMax > 1);
    unanime = (maxVotes == 5);
    return bestC;
}

ResultatVoteEval evaluerVote_LOO(const std::vector<Dataset>& datasets,
                                 int nbClasses,
                                 const VoteConfig& cfg) {
    verifierDatasetsAlignes(datasets, cfg);
    const size_t N = datasets[0].samples.size();
    ResultatVoteEval res{MatriceConfusion(nbClasses), 0, 0};

    std::vector<Sample> train;
    train.reserve(N > 0 ? N - 1 : 0);

    for (size_t i = 0; i < N; ++i) {
        std::vector<PredictionKNN> preds(5);
        for (int m = 0; m < 5; ++m) {
            train.clear();
            for (size_t j = 0; j < N; ++j) {
                if (j != i) train.push_back(datasets[m].samples[j]);
            }
            Sample query = datasets[m].samples[i];

            if (cfg.normParMethode[m] != TypeNorm::Aucune) {
                Normaliseur norm(cfg.normParMethode[m]);
                norm.fit(train);
                norm.apply(train);
                norm.apply(query);
            }
            preds[m] = predireKNN(query.x, train, cfg.kParMethode[m], nbClasses, cfg.distParMethode[m]);
        }

        bool eq = false, unan = false;
        int classePredite = agregerVotes(preds, nbClasses, cfg.departage, eq, unan);
        if (eq) res.nbEgalites++;
        if (unan) res.nbConsensusUnanime++;
        res.matrice.ajouter(datasets[0].samples[i].classe, classePredite);
    }
    return res;
}

ResultatVoteEval evaluerVote_KFold(const std::vector<Dataset>& datasets,
                                   int nbClasses,
                                   const VoteConfig& cfg,
                                   int nbFolds) {
    verifierDatasetsAlignes(datasets, cfg);
    if (nbFolds <= 1) throw std::invalid_argument("evaluerVote_KFold : nbFolds doit etre >= 2");

    const size_t N = datasets[0].samples.size();
    ResultatVoteEval res{MatriceConfusion(nbClasses), 0, 0};

    for (int f = 0; f < nbFolds; ++f) {
        // Indices des plis train / test alignes sur les 5 methodes
        std::vector<size_t> testIdx;
        for (size_t i = 0; i < N; ++i) {
            if ((datasets[0].samples[i].numero - 1) % nbFolds == f) testIdx.push_back(i);
        }

        std::vector<std::vector<PredictionKNN>> predsTest(testIdx.size(), std::vector<PredictionKNN>(5));
        for (int m = 0; m < 5; ++m) {
            std::vector<Sample> train, test;
            for (size_t i = 0; i < N; ++i) {
                if ((datasets[m].samples[i].numero - 1) % nbFolds == f) test.push_back(datasets[m].samples[i]);
                else train.push_back(datasets[m].samples[i]);
            }
            if (cfg.normParMethode[m] != TypeNorm::Aucune) {
                Normaliseur norm(cfg.normParMethode[m]);
                norm.fit(train);
                norm.apply(train);
                norm.apply(test);
            }
            for (size_t t = 0; t < test.size(); ++t) {
                predsTest[t][m] = predireKNN(test[t].x, train, cfg.kParMethode[m],
                                             nbClasses, cfg.distParMethode[m]);
            }
        }

        for (size_t t = 0; t < testIdx.size(); ++t) {
            bool eq = false, unan = false;
            int classePredite = agregerVotes(predsTest[t], nbClasses, cfg.departage, eq, unan);
            if (eq) res.nbEgalites++;
            if (unan) res.nbConsensusUnanime++;
            res.matrice.ajouter(datasets[0].samples[testIdx[t]].classe, classePredite);
        }
    }
    return res;
}

ResultatPR evaluerPR_Vote_LOO(const std::vector<Dataset>& datasets,
                              int nbClasses,
                              const VoteConfig& cfg,
                              StrategieVotePR strat,
                              int K,
                              int nbParClasse) {
    (void)nbClasses;
    verifierDatasetsAlignes(datasets, cfg);
    const size_t N = datasets[0].samples.size();
    const int M = static_cast<int>(N) - 1;
    if (M < K) throw std::invalid_argument("evaluerPR_Vote_LOO : pas assez de candidats pour K");

    std::vector<int> qClasses;
    std::vector<std::vector<int>> candsClasses;
    std::vector<int> nRel;
    qClasses.reserve(N);
    candsClasses.reserve(N);
    nRel.reserve(N);

    std::vector<Sample> train;
    train.reserve(M);

    for (size_t i = 0; i < N; ++i) {
        // Pour chaque candidat j != i (index local c dans 0..M-1), on accumule les rangs et distances
        std::vector<int> votesTopK(M, 0);
        std::vector<int> sumRangs(M, 0);
        std::vector<double> sumDistNorm(M, 0.0);
        std::vector<int> classeCandidat(M, 0);

        for (int c = 0, j = 0; j < static_cast<int>(N); ++j) {
            if (j != static_cast<int>(i)) {
                classeCandidat[c++] = datasets[0].samples[j].classe;
            }
        }

        for (int m = 0; m < 5; ++m) {
            train.clear();
            for (size_t j = 0; j < N; ++j) {
                if (j != i) train.push_back(datasets[m].samples[j]);
            }
            Sample query = datasets[m].samples[i];

            if (cfg.normParMethode[m] != TypeNorm::Aucune) {
                Normaliseur norm(cfg.normParMethode[m]);
                norm.fit(train);
                norm.apply(train);
                norm.apply(query);
            }

            std::vector<Voisin> voisins = trierVoisins(query.x, train, cfg.distParMethode[m]);
            double dMin = voisins.front().dist;
            double dMax = voisins.back().dist;
            double span = (dMax - dMin > 1e-12) ? (dMax - dMin) : 1.0;

            for (int r = 0; r < M; ++r) {
                int idxCand = voisins[r].index;
                if (r < K) votesTopK[idxCand]++;
                sumRangs[idxCand] += r;
                sumDistNorm[idxCand] += (voisins[r].dist - dMin) / span;
            }
        }

        std::vector<int> ordre(M);
        std::iota(ordre.begin(), ordre.end(), 0);
        std::sort(ordre.begin(), ordre.end(), [&](int a, int b) {
            if (strat == StrategieVotePR::VoteTopK) {
                if (votesTopK[a] != votesTopK[b]) return votesTopK[a] > votesTopK[b];
                if (sumRangs[a] != sumRangs[b]) return sumRangs[a] < sumRangs[b];
                return sumDistNorm[a] < sumDistNorm[b];
            }
            if (strat == StrategieVotePR::Borda) {
                if (sumRangs[a] != sumRangs[b]) return sumRangs[a] < sumRangs[b];
                return sumDistNorm[a] < sumDistNorm[b];
            }
            return sumDistNorm[a] < sumDistNorm[b];
        });

        std::vector<int> topK;
        topK.reserve(K);
        for (int r = 0; r < K; ++r) topK.push_back(classeCandidat[ordre[r]]);

        qClasses.push_back(datasets[0].samples[i].classe);
        candsClasses.push_back(std::move(topK));
        nRel.push_back(nbParClasse - 1);
    }

    return calculerCourbePR(qClasses, candsClasses, nRel, K);
}
