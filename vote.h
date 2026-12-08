// vote.h - Approche de vote majoritaire supervisee a partir des 5 methodes M
// (ART, GFD, SA, YNG, ZRK) + courbe Precision/Rappel et AUC (K=12) pour la fusion.
// Projet RF M1 - Etapes 2c, 3c, 4b
#ifndef VOTE_H
#define VOTE_H

#include "data.h"
#include "evaluation.h"
#include "knn.h"

#include <vector>

enum class ModeDepartageVote {
    ScoreConfiance,   // En cas d'egalite de voix : somme des confiances k-NN / (1 + distMin)
    OrdreMethodes     // En cas d'egalite de voix : priorite a la classe predite avec plus petite distMin
};

struct VoteConfig {
    std::vector<int> kParMethode;               // taille 5 (un k par descripteur)
    std::vector<DistanceKNN> distParMethode;    // taille 5
    std::vector<TypeNorm> normParMethode;       // taille 5
    ModeDepartageVote departage = ModeDepartageVote::ScoreConfiance;
};

// Fabrique une config identique pour les 5 methodes
VoteConfig creerVoteConfigUniforme(int k = 1,
                                   DistanceKNN dist = DistanceKNN::Euclidienne,
                                   TypeNorm norm = TypeNorm::MinMax);

// Fabrique une config adaptee a chaque descripteur (ART/GFD brut, SA/YNG/ZRK min-max)
VoteConfig creerVoteConfigAdaptee(int k = 1, DistanceKNN dist = DistanceKNN::Euclidienne);

struct ResultatVoteEval {
    MatriceConfusion matrice;
    int nbEgalites = 0;           // nombre de cas ou le max de voix etait ex aequo
    int nbConsensusUnanime = 0;   // nombre de cas ou les 5 methodes ont vote identique
    double tauxEgalites() const {
        int tot = matrice.total();
        return tot > 0 ? static_cast<double>(nbEgalites) / tot : 0.0;
    }
    double tauxUnanimite() const {
        int tot = matrice.total();
        return tot > 0 ? static_cast<double>(nbConsensusUnanime) / tot : 0.0;
    }
};

// Evaluation du vote majoritaire par Leave-One-Out (fit du Normaliseur sur train seul)
ResultatVoteEval evaluerVote_LOO(const std::vector<Dataset>& datasets,
                                 int nbClasses,
                                 const VoteConfig& cfg);

// Evaluation du vote majoritaire par K-fold stratifie
ResultatVoteEval evaluerVote_KFold(const std::vector<Dataset>& datasets,
                                   int nbClasses,
                                   const VoteConfig& cfg,
                                   int nbFolds);

// Strategies pour ordonner les top-K candidats en recherche/requete (Etape 3c)
enum class StrategieVotePR {
    VoteTopK,  // Nombre de methodes (0..5) classant le candidat dans leur top-K (departage par somme des rangs)
    Borda,     // Somme des rangs sur les 5 methodes
    CombSUM    // Somme des distances normalisees min-max par requete sur les 5 methodes
};

const char* nomStrategieVotePR(StrategieVotePR s);

// Courbe Precision/Rappel et AUC (K=12) pour la fusion des 5 methodes en LOO
ResultatPR evaluerPR_Vote_LOO(const std::vector<Dataset>& datasets,
                              int nbClasses,
                              const VoteConfig& cfg,
                              StrategieVotePR strat = StrategieVotePR::VoteTopK,
                              int K = 12,
                              int nbParClasse = 12);

#endif
