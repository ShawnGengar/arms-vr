#pragma once
// Minimal test helper: unlike assert(), stays active in Release builds.
#include <cmath>
#include <cstdio>
#include <cstdlib>

inline int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

#define CHECK_NEAR(a, b) CHECK(std::fabs(double(a) - double(b)) < 1e-4)

inline int test_result(const char* name) {
    std::printf("%s: %s\n", name, g_failures ? "FAILED" : "ok");
    return g_failures ? 1 : 0;
}
