// check.h - Mini outil de test commun a tous les fichiers de tests/
//
// CHECK(condition)            : verifie une condition
// CHECK_NEAR(a, b, tolerance) : verifie que deux nombres sont proches
// CHECK_THROWS(expression)    : verifie que l'expression leve une exception
// return testSummary();       : a la fin du main, affiche le bilan (code 1 si echec)
#ifndef RF_TESTS_CHECK_H
#define RF_TESTS_CHECK_H

#include <cmath>
#include <cstdio>

namespace rf_test {

inline int& failures() {
    static int count = 0;
    return count;
}

inline void report(bool ok, const char* what, const char* file, int line) {
    if (!ok) {
        std::printf("  [FAIL] %s (%s:%d)\n", what, file, line);
        ++failures();
    }
}

}  // namespace rf_test

#define CHECK(cond) rf_test::report(static_cast<bool>(cond), #cond, __FILE__, __LINE__)
#define CHECK_NEAR(a, b, tol) \
    rf_test::report(std::fabs((a) - (b)) <= (tol), #a " ~ " #b, __FILE__, __LINE__)
#define CHECK_THROWS(expr)                                                     \
    do {                                                                       \
        bool thrown_ = false;                                                  \
        try { expr; } catch (...) { thrown_ = true; }                          \
        rf_test::report(thrown_, "exception attendue : " #expr, __FILE__, __LINE__); \
    } while (0)

// Annonce une section de tests
#define TEST(name) std::printf("[TEST] %s\n", name)

inline int testSummary() {
    const int n = rf_test::failures();
    std::printf(n == 0 ? "Tous les tests passent.\n" : "%d verification(s) en echec.\n", n);
    return n == 0 ? 0 : 1;
}

#endif
