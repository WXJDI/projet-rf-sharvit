// MajorityVote.cpp - Vote majoritaire entre plusieurs classifieurs
#include "rf/classification/MajorityVote.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace rf {

VoteDecision majorityVote(const std::vector<KnnPrediction>& predictions, int classCount,
                          TieBreak tieBreak) {
    if (predictions.empty()) throw std::invalid_argument("majorityVote : aucun votant");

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

    int maxVotes = 0;
    for (int c = 1; c <= classCount; ++c) maxVotes = std::max(maxVotes, votes[c]);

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

    VoteDecision decision;
    decision.label = best;
    decision.tie = (tiedClasses > 1);
    decision.unanimous = (maxVotes == static_cast<int>(predictions.size()));
    return decision;
}

const char* rankFusionName(RankFusion fusion) {
    switch (fusion) {
        case RankFusion::VoteTopK: return "VoteTopK";
        case RankFusion::Borda:    return "Borda";
        default:                   return "CombSUM";
    }
}

}  // namespace rf
