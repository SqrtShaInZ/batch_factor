#ifndef BATCH_H
#define BATCH_H

#include <gmp.h>
#include <gmpxx.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <time.h>
#include <math.h>
#include <algorithm>
#include <vector>
#include <string>
#include <chrono>
#include <fstream>
#include <sstream>
#include <map>
#include <utility>
#include <iostream>

#include "candidate.h"

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <unistd.h>
#endif

#ifdef __linux__
static inline std::map<std::string, std::string> batch_proc_fields(pid_t pid, std::string const& endpoint) {
    std::map<std::string, std::string> D;
    const std::string str = std::string("/proc/") + std::to_string(pid) + "/" + endpoint;
    std::ifstream f(str);
    for (std::string key; f >> key; ) {
        std::string value;
        key.erase(key.end() - 1);
        std::getline(f, value);
        D[key] = value;
    }
    return D;
}
static inline size_t batch_memusage_kb(void) {
    size_t mem;
    if (std::istringstream(batch_proc_fields(getpid(), "status")["VmSize"]) >> mem) return mem;
    return (size_t)-1;
}
static inline size_t batch_peak_memusage_kb(void) {
    size_t mem;
    if (std::istringstream(batch_proc_fields(getpid(), "status")["VmPeak"]) >> mem) return mem;
    return (size_t)-1;
}
#elif defined(_WIN32)
static inline size_t batch_memusage_kb(void) {
    HANDLE hProcess = GetCurrentProcess();
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(hProcess, &pmc, sizeof(pmc))) return pmc.WorkingSetSize / 1024;
    return (size_t)-1;
}
static inline size_t batch_peak_memusage_kb(void) {
    HANDLE hProcess = GetCurrentProcess();
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(hProcess, &pmc, sizeof(pmc))) return pmc.PeakWorkingSetSize / 1024;
    return (size_t)-1;
}
#else
static inline size_t batch_memusage_kb(void) { return (size_t)-1; }
static inline size_t batch_peak_memusage_kb(void) { return (size_t)-1; }
#endif

#define BATCH_TIMING(str, cpu, wct, ...) do { \
    fprintf(stderr, str " took %.3lfms cpu (%.6lfms wct); memory %.3lfMB, peak %.3lfMB\n", \
        ##__VA_ARGS__, (clock() - (cpu)) * 1000.0 / CLOCKS_PER_SEC, \
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - (wct)).count() / 1e6, \
        batch_memusage_kb() / 1024.0, batch_peak_memusage_kb() / 1024.0); \
    (cpu) = clock(); \
    (wct) = std::chrono::steady_clock::now(); \
} while(0)

struct PrimeCursor { void *impl; };
void prime_cursor_init(PrimeCursor &c, uint64_t start, uint64_t end);
bool prime_cursor_next(PrimeCursor &c, uint64_t &out);
void prime_cursor_clear(PrimeCursor &c);
void primorial_range_chunks(uint64_t start, uint64_t end, mpz_t result, const char* out_path);

enum BatchType {
    BATCH_NONE = 0,
    BATCH_KBNC_K,
    BATCH_KBNC_B,
    BATCH_KBNC_N,
    BATCH_KBNC_CA,
    BATCH_KBNC_CB,
    BATCH_PHI_BASE,
    BATCH_ARBITRARY
};

int primorial_main(int argc, char** argv);
int factor_main(int argc, char** argv);
int sort_main(int argc, char** argv);
int test_main(int argc, char** argv);
int ecm_main(int argc, char** argv);
int prove_main(int argc, char** argv);

#endif
