// MajorityVote.h - Vote majoritaire entre plusieurs classifieurs (etape 2c)
//
// Chaque descripteur (ART, GFD, SA, YNG, ZRK) donne sa propre prediction k-NN ;
// la classe qui recoit le plus de voix l'emporte. Ce fichier ne contient que la
// regle de combinaison : la facon d'obtenir les predictions est ailleurs
// (cf. experiment/VoteExperiment.h).
#ifndef RF_CLASSIFICATION_MAJORITY_VOTE_H
#define RF_CLASSIFICATION_MAJORITY_VOTE_H

#include "rf/classification/KnnClassifier.h"

#include <vector>

namespace rf {

// Que faire quand plusieurs classes ont le meme nombre de voix ?
enum class TieBreak {
    ConfidenceScore,  // somme de confiance / (1 + distance min) la plus grande
    NearestDistance   // la classe predite avec la plus petite distance l'emporte
};

struct VoteDecision {
    int label = 0;           // classe retenue
    bool tie = false;        // plusieurs classes etaient a egalite de voix
    bool unanimous = false;  // tous les votants ont donne la meme classe
};

// Combine les predictions des votants (une par descripteur)
VoteDecision majorityVote(const std::vector<KnnPrediction>& predictions, int classCount,
                          TieBreak tieBreak);

// Fusion de classements, pour la courbe precision/rappel du vote (etape 3c) :
// chaque descripteur ordonne les candidats, on combine ces ordres.
enum class RankFusion {
    VoteTopK,  // nombre de descripteurs classant le candidat dans leur top-K (departage : somme des rangs)
    Borda,     // somme des rangs sur les descripteurs
    CombSum    // somme des distances normalisees (min-max par requete)
};

const char* rankFusionName(RankFusion fusion);  // "VoteTopK", "Borda", "CombSUM"

}  // namespace rf

#endif
