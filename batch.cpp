#include "batch.h"
#include <string.h>

static bool has_arg(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; i++) if (strcmp(argv[i], name) == 0) return true;
    return false;
}

static void usage(const char* prog) {
    fprintf(stderr, "Usage:\n");
    fprintf(stderr, "  %s --prim [--start S] [--end E] [-o out.dat] [N]\n", prog);
    fprintf(stderr, "  %s --batch [--start S] [--end E] [-i infile] [-o outfile] [--primorial primfile] [expression]\n", prog);
    fprintf(stderr, "  %s --sort [sort_proof options...]\n", prog);
    fprintf(stderr, "\nModes:\n");
    fprintf(stderr, "  --prim   Compute primorial (Algorithm B, 2^32 chunks)\n");
    fprintf(stderr, "  --batch  Batch factorization (Algorithm A for KBNC_K/Ca/Cb, Algorithm B+tree GCD otherwise)\n");
    fprintf(stderr, "  --sort   Sort/proof/filter numbers (sort_proof)\n");
}

int main(int argc, char** argv) {
    bool prim_mode = has_arg(argc, argv, "--prim");
    bool batch_mode = has_arg(argc, argv, "--batch");
    bool sort_mode = has_arg(argc, argv, "--sort");

    int modes = (prim_mode ? 1 : 0) + (batch_mode ? 1 : 0) + (sort_mode ? 1 : 0);
    if (modes > 1) {
        fprintf(stderr, "Error: specify only one of --prim, --batch, --sort\n");
        return 1;
    }

    if (prim_mode) return primorial_main(argc, argv);
    if (batch_mode) return batch_main(argc, argv);
    if (sort_mode) return sort_proof_main(argc, argv);

    // No mode specified. Check for batch-like arguments.
    bool has_batch_args = false;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--start") == 0 || strcmp(argv[i], "--end") == 0 ||
            strcmp(argv[i], "-i") == 0 || strcmp(argv[i], "-o") == 0 ||
            strcmp(argv[i], "--primorial") == 0 || strcmp(argv[i], "--pure-num") == 0 ||
            strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "-s") == 0 ||
            strcmp(argv[i], "--ecm") == 0 || strcmp(argv[i], "--pm1") == 0) {
            has_batch_args = true;
            break;
        }
        if (argv[i][0] != '-') {
            // positional arg could be an expression/number
            has_batch_args = true;
            break;
        }
    }

    if (has_batch_args) {
        fprintf(stderr, "Error: batch arguments provided but no --batch specified. Use --batch for batch factorization mode (or --prim/--sort).\n");
        usage(argv[0]);
        return 1;
    }

    usage(argv[0]);
    return 1;
}
