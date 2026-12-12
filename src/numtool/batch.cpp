#include "batch.h"
#include "pipeline.h"
#include "pari_utils.h"
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static void usage(const char* prog) {
    fprintf(stderr, "Usage:\n");
    fprintf(stderr, "  %s factor \"FORMULA\" [--start START] --end END ARG_A\n", prog);
    fprintf(stderr, "  %s factor \"FORMULA\" --primorial PRIM_PATH ARG_A\n", prog);
    fprintf(stderr, "  %s factor -i IN_PATH [--start START] --end END ARG_A\n", prog);
    fprintf(stderr, "  %s factor -i IN_PATH --primorial PRIM_PATH ARG_A\n", prog);
    fprintf(stderr, "  %s primorial --start START --end END -o OUT_PATH\n", prog);
    fprintf(stderr, "  %s sort [-i IN_PATH] [-o OUT_PATH]\n", prog);
    fprintf(stderr, "  %s test [-i IN_PATH] [-o OUT_PATH]\n", prog);
    fprintf(stderr, "  %s ecm [-i IN_PATH] [-o OUT_PATH] -T T [--pm1 B1]\n", prog);
    fprintf(stderr, "  %s prove [-i IN_PATH] [-o CERT_DIR] [--offset N]\n", prog);
    fprintf(stderr, "  %s help\n", prog);
    fprintf(stderr, "\nARG_A:\n");
    fprintf(stderr, "  [--ecm T] [--pm1 B1] [--sort] [--test] [--out-num] [-o OUT_PATH]\n");
}

static bool is_flag(const char* s, const char* f) { return strcmp(s, f) == 0; }

static int parse_factor_args(int argc, char** argv, std::string &formula, std::string &in_path,
                             bool &has_start, uint64_t &start, bool &has_end, uint64_t &end,
                             std::string &prim_path, PipelineOptions &opt, std::string &out_path) {
    // argv[0]=prog argv[1]=factor ...
    std::vector<std::string> positionals;
    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--start") {
            if (i + 1 >= argc) { fprintf(stderr, "Error: --start requires a value\n"); return 1; }
            has_start = true; start = strtoull(argv[++i], NULL, 10); continue;
        }
        if (a == "--end") {
            if (i + 1 >= argc) { fprintf(stderr, "Error: --end requires a value\n"); return 1; }
            has_end = true; end = strtoull(argv[++i], NULL, 10); continue;
        }
        if (a == "--primorial") {
            if (i + 1 >= argc) { fprintf(stderr, "Error: --primorial requires a path\n"); return 1; }
            prim_path = argv[++i]; continue;
        }
        if (a == "-i") {
            if (i + 1 >= argc) { fprintf(stderr, "Error: -i requires a path\n"); return 1; }
            in_path = argv[++i]; continue;
        }
        if (a == "-o") {
            if (i + 1 >= argc) { fprintf(stderr, "Error: -o requires a path\n"); return 1; }
            out_path = argv[++i]; continue;
        }
        if (a == "--sort") { opt.sort = true; continue; }
        if (a == "--test") { opt.run_test = true; continue; }
        if (a == "--out-num") { opt.out_num = true; continue; }
        if (a == "--ecm") {
            if (i + 1 >= argc) { fprintf(stderr, "Error: --ecm requires a value\n"); return 1; }
            opt.run_ecm = true; opt.ecm_level = atof(argv[++i]); continue;
        }
        if (a == "--pm1") {
            if (i + 1 >= argc) { fprintf(stderr, "Error: --pm1 requires a value\n"); return 1; }
            opt.run_pm1 = true; opt.pm1_B1 = atoi(argv[++i]); continue;
        }
        if (a == "--help" || a == "-h") { usage(argv[0]); return 2; }
        if (!a.empty() && a[0] == '-') {
            fprintf(stderr, "Error: unknown option '%s'\n", a.c_str());
            return 1;
        }
        positionals.push_back(a);
    }

    if (positionals.size() > 1) {
        fprintf(stderr, "Error: unexpected positional arguments\n");
        return 1;
    }
    if (positionals.size() == 1) formula = positionals[0];

    if (formula.empty() == in_path.empty()) {
        fprintf(stderr, "Error: specify exactly one input source: FORMULA or -i IN_PATH\n");
        return 1;
    }
    if (!prim_path.empty() && (has_start || has_end)) {
        fprintf(stderr, "Error: --primorial is mutually exclusive with --start/--end\n");
        return 1;
    }
    if (prim_path.empty()) {
        if (!has_end) { fprintf(stderr, "Error: --end is required for range-based factorization\n"); return 1; }
        if (has_start && start >= end) { fprintf(stderr, "Error: --start must be less than --end\n"); return 1; }
    }
    if (!has_start) start = 0;
    return 0;
}

// wrappers implemented in treegcd.cpp
int factor_run_formula(const std::string &formula, bool has_start, uint64_t start, uint64_t end,
                       const std::string &prim_path, CandidateSet &out);
int factor_run_file(const std::string &in_path, bool has_start, uint64_t start, uint64_t end,
                    const std::string &prim_path, CandidateSet &out);

static int factor_main_cmd(int argc, char** argv) {
    std::string formula, in_path, prim_path, out_path;
    bool has_start = false, has_end = false;
    uint64_t start = 0, end = 0;
    PipelineOptions opt;
    int pr = parse_factor_args(argc, argv, formula, in_path, has_start, start, has_end, end, prim_path, opt, out_path);
    if (pr == 2) return 0;
    if (pr != 0) return pr;

    CandidateSet cs;
    int rc = 0;
    if (!formula.empty()) rc = factor_run_formula(formula, has_start, start, end, prim_path, cs);
    else rc = factor_run_file(in_path, has_start, start, end, prim_path, cs);
    if (rc != 0) return rc;

    if (run_pipeline(cs, opt) != 0) return 1;
    return write_candidates_path(out_path, cs, opt.out_num);
}

int main(int argc, char** argv) {
    if (argc < 2) { usage(argv[0]); return 1; }
    std::string cmd = argv[1];
    if (cmd == "help" || cmd == "--help" || cmd == "-h") { usage(argv[0]); return 0; }
    if (cmd == "factor") return factor_main_cmd(argc, argv);
    if (cmd == "primorial") return primorial_main(argc, argv);
    if (cmd == "sort") return sort_main(argc, argv);
    if (cmd == "test") return test_main(argc, argv);
    if (cmd == "ecm") return ecm_main(argc, argv);
    if (cmd == "prove") return prove_main(argc, argv);

    fprintf(stderr, "Error: unknown command '%s'\n", cmd.c_str());
    usage(argv[0]);
    return 1;
}
