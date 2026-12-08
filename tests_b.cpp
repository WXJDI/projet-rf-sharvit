// tests_b.cpp - Tests unitaires complets (Etapes 1, 2a, 2b, 2c, 3b, 3c)
// Compilation : make test
#include "data.h"
#include "evaluation.h"
#include "kmeans.h"
#include "knn.h"
#include "vote.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

static bool proche(double a, double b, double eps = 1e-6) {
    return std::abs(a - b) <= eps;
}

// Verifie la matrice de confusion sur l'exercice du cours (CoursRF2-Poly-1S.pdf, slide 11)
static void testMatriceConfusionCours() {
    MatriceConfusion mc(3);
    for (int i = 0; i < 60; ++i) mc.ajouter(1, 1);
    for (int i = 0; i < 15; ++i) mc.ajouter(1, 2);
    for (int i = 0; i < 25; ++i) mc.ajouter(1, 3);
    for (int i = 0; i < 70; ++i) mc.ajouter(2, 2);
    for (int i = 0; i < 30; ++i) mc.ajouter(2, 3);
    for (int i = 0; i < 40; ++i) mc.ajouter(3, 2);
    for (int i = 0; i < 60; ++i) mc.ajouter(3, 3);

    assert(mc.total() == 300);
    assert(proche(mc.tauxReconnaissance(), 190.0 / 300.0));
    assert(proche(mc.tauxConfusion(), 110.0 / 300.0));

    auto m1 = mc.metriquesClasse(1);
    assert(m1.vp == 60 && m1.fp == 0 && m1.fn == 40);
    assert(proche(m1.precision, 1.0));
    assert(proche(m1.rappel, 0.6));
    assert(proche(m1.f1, 0.75));

    auto m2 = mc.metriquesClasse(2);
    assert(proche(m2.precision, 70.0 / 125.0));
    assert(proche(m2.rappel, 0.7));

    auto m3 = mc.metriquesClasse(3);
    assert(proche(m3.precision, 60.0 / 115.0));
    assert(proche(m3.rappel, 0.6));
    std::cout << "[OK] testMatriceConfusionCours\n";
}

// Verifie la courbe Precision/Rappel sur l'exercice du cours (CoursRF2-Poly-1S.pdf, slide 14)
static void testCourbePRCours() {
    std::vector<int> qClasses = {1};
    std::vector<std::vector<int>> cands = {{1, 1, 2, 1, 2, 1, 1, 1, 2, 2}};
    std::vector<int> nRel = {10};

    ResultatPR pr = calculerCourbePR(qClasses, cands, nRel, 10);
    assert(pr.courbe.size() == 10);
    assert(proche(pr.courbe[0].precision, 1.0) && proche(pr.courbe[0].rappel, 0.1));
    assert(proche(pr.courbe[2].precision, 2.0 / 3.0) && proche(pr.courbe[2].rappel, 0.2));
    assert(proche(pr.precisionFinale, 0.6));
    assert(proche(pr.rappelFinal, 0.6));
    assert(proche(pr.f1Finale, 0.6));

    std::vector<std::vector<int>> candsParfait = {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2}};
    ResultatPR prParfait = calculerCourbePR({1}, candsParfait, {11}, 12);
    assert(proche(prParfait.rappelFinal, 1.0));
    assert(proche(prParfait.precisionFinale, 11.0 / 12.0));
    assert(proche(prParfait.aucTrapezes, 1.0));
    assert(proche(prParfait.map, 1.0));
    std::cout << "[OK] testCourbePRCours\n";
}

// Verifie k-means + Huygens + appariement hongrois
static void testKMeansEtClusteringEval() {
    std::vector<Sample> pts = {
        {1, 1, {0.0, 0.0}}, {1, 2, {0.1, -0.1}}, {1, 3, {-0.1, 0.1}},
        {2, 1, {10.0, 0.0}}, {2, 2, {10.1, 0.1}}, {2, 3, {9.9, -0.1}},
        {3, 1, {0.0, 10.0}}, {3, 2, {0.1, 10.1}}, {3, 3, {-0.1, 9.9}},
    };
    KMeansParams p;
    p.k = 3;
    p.nbRestarts = 5;
    KMeansResult km = executerKMeans(pts, p);

    assert(km.converged);
    assert(proche(km.sse + km.inertieInter, km.inertieTotale, 1e-7));

    std::vector<int> yTrue;
    for (const auto& s : pts) yTrue.push_back(s.classe);
    EvaluationClustering ev = evaluerClustering(3, 3, km.assignments, yTrue);
    assert(proche(ev.purete, 1.0));
    assert(proche(ev.adjustedRandIndex, 1.0));
    assert(proche(ev.nmi, 1.0));
    assert(proche(ev.matriceConfusion.tauxReconnaissance(), 1.0));
    std::cout << "[OK] testKMeansEtClusteringEval\n";
}

// Verifie k-NN et vote majoritaire sur un mini jeu synthetique
static void testKNNEnVoteSynthetique() {
    Dataset base{"D", 2, {
        {1, 1, {0.0, 0.0}}, {1, 2, {0.2, 0.1}},
        {2, 1, {5.0, 5.0}}, {2, 2, {5.2, 4.9}},
    }};
    auto pred1 = predireKNN({0.1, 0.05}, base.samples, 1, 2, DistanceKNN::Euclidienne);
    assert(pred1.classe == 1);
    auto pred2 = predireKNN({4.9, 5.1}, base.samples, 2, 2, DistanceKNN::Manhattan);
    assert(pred2.classe == 2);

    // 5 copies : 3 avec classe 1 proche, 2 bruitees -> le vote majoritaire tranche vers 1
    Dataset bruit{"B", 2, {
        {1, 1, {10.0, 10.0}}, {1, 2, {10.2, 10.1}},
        {2, 1, {0.0, 0.0}},   {2, 2, {0.2, 0.1}},
    }};
    // On teste evaluerVote_LOO sur 6 classes reelles plus bas ; ici verifions la coherence
    std::vector<Dataset> ds5 = {base, base, base, bruit, bruit};
    VoteConfig cfg = creerVoteConfigUniforme(1, DistanceKNN::Euclidienne, TypeNorm::Aucune);
    auto ev = evaluerVote_LOO(ds5, 2, cfg);
    assert(proche(ev.matrice.tauxReconnaissance(), 1.0));
    std::cout << "[OK] testKNNEnVoteSynthetique\n";
}

// Verifie les correctifs de data.cpp (SA col 0, ART col 35, garde Normaliseur::apply)
static void testChargementEtCorrectifsData(const std::string& racine) {
    // 1. Garde Normaliseur::apply sans fit()
    Normaliseur nonFit(TypeNorm::ZScore);
    Sample sTest{1, 1, {1.0, 2.0}};
    bool exceptionLevee = false;
    try {
        nonFit.apply(sTest);
    } catch (const std::runtime_error&) {
        exceptionLevee = true;
    }
    assert(exceptionLevee);

    // 2. Lecture complete des 1080 fichiers et verification de la normalisation de SA et ART
    std::vector<Dataset> tous = chargerTous(racine, 18);
    assert(tous.size() == 5);
    const int dimsAttendues[5] = {36, 100, 20, 29, 18};
    for (int i = 0; i < 5; ++i) {
        assert(tous[i].samples.size() == 216);
        assert(tous[i].dim == dimsAttendues[i]);
    }

    for (TypeNorm t : {TypeNorm::MinMax, TypeNorm::ZScore}) {
        Dataset sa = tous[2]; // SA
        Normaliseur normSA(t);
        normSA.fit(sa.samples);
        normSA.apply(sa.samples);
        for (const auto& s : sa.samples) {
            assert(proche(s.x[0], 0.0, 1e-12)); // 1er coef quasi-constant mis a 0
        }

        Dataset art = tous[0]; // ART
        Normaliseur normART(t);
        normART.fit(art.samples);
        normART.apply(art.samples);
        for (const auto& s : art.samples) {
            assert(proche(s.x[35], 0.0, 1e-12)); // derniere composante nulle mise a 0
        }
    }
    std::cout << "[OK] testChargementEtCorrectifsData (1080 fichiers + SA col 0 + ART col 35 + garde)\n";
}

int main(int argc, char** argv) {
    std::string racine = argc > 1 ? argv[1] : "data/=SharvitB2/=Signatures";
    testMatriceConfusionCours();
    testCourbePRCours();
    testKMeansEtClusteringEval();
    testKNNEnVoteSynthetique();
    testChargementEtCorrectifsData(racine);
    std::cout << "\nTous les tests unitaires B ont reussi.\n";
    return 0;
}
