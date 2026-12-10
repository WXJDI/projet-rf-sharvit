// MajorityVote.cpp - Vote majoritaire entre plusieurs classifieurs
#include "rf/classification/MajorityVote.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace rf {

VoteDecision majorityVote(const std::vector<KnnPrediction>& predictions, int classCount,
                          TieBreak tieBreak) {
    if (predictions.empty()) throw std::invalid_argument("majorityVote : aucun votant");

    // Pour chaque classe : nombre de voix, score de confiance et plus petite distance.
    // La case 0 n'est pas utilisee, on indexe directement par le numero de classe.
    std::vector<int> votes(classCount + 1, 0);
    std::vector<double> tieScore(classCount + 1, 0.0);
    std::vector<double> minDist(classCount + 1, std::numeric_limits<double>::infinity());
    for (const auto& p : predictions) {
        if (p.label < 1 || p.label > classCount)
            throw std::out_of_range("majorityVote : classe hors bornes");
        votes[p.label]++;
        tieScore[p.label] += p.confidence / (1.0 + p.minDistance);
        minDist[p.label] = std::min(minDist[p.label], p.minDistance);
    }

    // Nombre de voix de la classe gagnante
    int maxVotes = 0;
    for (int c = 1; c <= classCount; ++c) maxVotes = std::max(maxVotes, votes[c]);

    // On parcourt les classes qui ont ce nombre de voix. S'il y en a plusieurs,
    // on les departage avec la regle choisie (score de confiance ou distance).
    int tiedClasses = 0;
    int best = 1;
    for (int c = 1; c <= classCount; ++c) {
        if (votes[c] != maxVotes) continue;
        if (tiedClasses == 0) {
            best = c;
        } else if (tieBreak == TieBreak::ConfidenceScore) {
            if (tieScore[c] > tieScore[best]) best = c;
        } else {
            if (minDist[c] < minDist[best]) best = c;
        }
        tiedClasses++;
    }

    // Le vote est unanime si tous les votants ont donne la meme classe
    VoteDecision decision;
    decision.label = best;
    decision.tie = (tiedClasses > 1);
    decision.unanimous = (maxVotes == static_cast<int>(predictions.size()));
    return decision;
}

// Nom de la methode de fusion, utilise dans l'affichage et les fichiers CSV
const char* rankFusionName(RankFusion fusion) {
    switch (fusion) {
        case RankFusion::VoteTopK: return "VoteTopK";
        case RankFusion::Borda:    return "Borda";
        default:                   return "CombSUM";
    }
}

}  // namespace rf
