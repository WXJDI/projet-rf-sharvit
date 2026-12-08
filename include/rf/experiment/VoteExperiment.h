// VoteExperiment.h - Evaluation du vote majoritaire multi-descripteurs (etapes 2c, 3c, 4b)
//
// Chaque descripteur a son propre k-NN (k, distance, normalisation) ; pour
// chaque forme de test, les k-NN votent et la regle de MajorityVote tranche.
#ifndef RF_EXPERIMENT_VOTE_EXPERIMENT_H
#define RF_EXPERIMENT_VOTE_EXPERIMENT_H

#include "rf/classification/MajorityVote.h"
#include "rf/core/Sample.h"
#include "rf/evaluation/ConfusionMatrix.h"
#include "rf/evaluation/PrecisionRecall.h"
#include "rf/experiment/KnnExperiment.h"
#include "rf/protocol/Splitter.h"

#include <vector>

namespace rf {

// Un k-NN par descripteur, dans l'ordre des datasets (ART, GFD, SA, YNG, ZRK)
struct VoteConfig {
    std::vector<KnnConfig> members;
    TieBreak tieBreak = TieBreak::ConfidenceScore;
};

// Meme reglage pour les 5 descripteurs
VoteConfig uniformVoteConfig(int k = 1, double p = 2,
                             NormalizationType normalization = NormalizationType::MinMax);

// Normalisation adaptee a chaque descripteur : ART et GFD bruts (leurs composantes
// basses frequences dominantes sont informatives), SA, YNG et ZRK en min-max
// (echelles heterogenes)
VoteConfig adaptedVoteConfig(int k = 1, double p = 2);

struct VoteEvaluation {
    ConfusionMatrix confusion;
    int ties = 0;       // cas ou plusieurs classes etaient a egalite de voix
    int unanimous = 0;  // cas ou tous les descripteurs ont vote pareil

    double tieRate() const {
        const int tot = confusion.total();
        return tot > 0 ? static_cast<double>(ties) / tot : 0.0;
    }
    double unanimityRate() const {
        const int tot = confusion.total();
        return tot > 0 ? static_cast<double>(unanimous) / tot : 0.0;
    }
};

// datasets : un Dataset par descripteur, echantillons alignes (meme classe, meme numero)
VoteEvaluation evaluateVote(const std::vector<Dataset>& datasets, int classCount,
                            const VoteConfig& config, const Splitter& splitter);

// Courbe precision/rappel (K=12) de la fusion des classements, en Leave-One-Out
PrecisionRecallResult evaluateVotePrecisionRecall(const std::vector<Dataset>& datasets,
                                                  const VoteConfig& config,
                                                  RankFusion fusion = RankFusion::VoteTopK,
                                                  int K = 12, int samplesPerClass = 12);

}  // namespace rf

#endif
