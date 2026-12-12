#include "batch.h"
#include "pipeline.h"
#include "pari_utils.h"
#include <cstring>
#include <iostream>

static void usage_sort(const char* prog) {
    fprintf(stderr, "Usage: %s sort [-i IN_PATH] [-o OUT_PATH]\n", prog);
}
static void usage_test(const char* prog) {
    fprintf(stderr, "Usage: %s test [-i IN_PATH] [-o OUT_PATH]\n", prog);
}
static void usage_ecm(const char* prog) {
    fprintf(stderr, "Usage: %s ecm [-i IN_PATH] [-o OUT_PATH] [-T T] [--pm1 B1]\n", prog);
}

int sort_main(int argc, char** argv) {
    std::string in_path, out_path;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) { in_path = argv[++i]; continue; }
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) { out_path = argv[++i]; continue; }
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) { usage_sort(argv[0]); return 0; }
        fprintf(stderr, "Error: unknown option '%s'\n", argv[i]);
        usage_sort(argv[0]);
        return 1;
    }
    CandidateSet cs;
    int rc = in_path.empty() ? load_candidates_from_stdin(cs, false, false)
                             : load_candidates_from_path(in_path, cs, false, false);
    if (rc != 0) return rc;
    if (sort_candidates(cs) != 0) return 1;
    return write_candidates_path(out_path, cs, false);
}

int test_main(int argc, char** argv) {
    std::string in_path, out_path;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) { in_path = argv[++i]; continue; }
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) { out_path = argv[++i]; continue; }
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) { usage_test(argv[0]); return 0; }
        fprintf(stderr, "Error: unknown option '%s'\n", argv[i]);
        usage_test(argv[0]);
        return 1;
    }
    CandidateSet cs;
    int rc = in_path.empty() ? load_candidates_from_stdin(cs, false, false)
                             : load_candidates_from_path(in_path, cs, false, false);
    if (rc != 0) return rc;
    if (test_candidates(cs) != 0) return 1;
    return write_candidates_path(out_path, cs, false);
}

int ecm_main(int argc, char** argv) {
    std::string in_path, out_path;
    bool has_t = false; double tlevel = 0.0;
    bool has_pm1 = false; int pm1 = 0;
    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) { in_path = argv[++i]; continue; }
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) { out_path = argv[++i]; continue; }
        if (strcmp(argv[i], "-T") == 0 && i + 1 < argc) { has_t = true; tlevel = atof(argv[++i]); continue; }
        if (strcmp(argv[i], "--pm1") == 0 && i + 1 < argc) { has_pm1 = true; pm1 = atoi(argv[++i]); continue; }
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) { usage_ecm(argv[0]); return 0; }
        fprintf(stderr, "Error: unknown option '%s'\n", argv[i]);
        usage_ecm(argv[0]);
        return 1;
    }
    if (!has_t && !has_pm1) {
        fprintf(stderr, "Error: ecm requires -T and/or --pm1\n");
        usage_ecm(argv[0]);
        return 1;
    }
    CandidateSet cs;
    int rc = in_path.empty() ? load_candidates_from_stdin(cs, false, false)
                             : load_candidates_from_path(in_path, cs, false, false);
    if (rc != 0) return rc;
    PipelineOptions opt;
    opt.run_pm1 = has_pm1;
    opt.pm1_B1 = pm1;
    opt.run_ecm = has_t;
    opt.ecm_level = tlevel;
    if (run_pipeline(cs, opt) != 0) return 1;
    return write_candidates_path(out_path, cs, false);
}
