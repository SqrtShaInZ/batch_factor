#include "batch.h"
#include "pari_utils.h"
#include <fstream>
#include <pari/pari.h>
#include <stdio.h>
#include <gmpxx.h>
#include <stdlib.h>
#include <vector>
#include <thread>
#include <string>
#include <sys/stat.h>
#include <sys/types.h>
#include <cstring>
#include <cerrno>

static std::vector<mpz_class> prove_nums;
static std::string g_cert_dir = ".";
static size_t g_start_index = 0;

static void ensure_dir(const std::string &dir) {
    if (dir.empty()) return;
    struct stat st;
    if (stat(dir.c_str(), &st) == 0) {
        if (S_ISDIR(st.st_mode)) return;
        fprintf(stderr, "Error: output path '%s' exists and is not a directory\n", dir.c_str());
        exit(1);
    }
    if (mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) {
        fprintf(stderr, "Error: cannot create directory '%s': %s\n", dir.c_str(), strerror(errno));
        exit(1);
    }
}

static void prove_work(size_t local_idx) {
    size_t cert_id = g_start_index + local_idx;
    std::string base = g_cert_dir + "/cert" + std::to_string(cert_id);
    std::string out = base + ".out";
    std::string pari = base + ".pari";
    std::string num = prove_nums[local_idx].get_str();
    std::string cmd = "ecpp -n " + num + " -f " + out + " -t";
    int rc = system(cmd.c_str());
    if (rc != 0) {
        fprintf(stderr, "Error: ecpp failed for certificate %zu (exit %d)\n", cert_id, rc);
        return;
    }
    cmd = "echo 'write(\"" + pari + "\",primecertexport(read(\"" + out + "\"),1));quit;' | gp -q -s 1073748124";
    rc = system(cmd.c_str());
    if (rc != 0) {
        fprintf(stderr, "Error: gp export failed for certificate %zu (exit %d)\n", cert_id, rc);
        return;
    }
    cmd = "rm -f " + out + "*";
    rc = system(cmd.c_str());
    (void)rc;
}

static void usage_prove(const char* prog) {
    fprintf(stderr, "Usage: %s prove [-i IN_PATH] [-o CERT_DIR] [--offset N]\n", prog);
}

int prove_main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::string in_path;
    std::string out_dir = ".";
    size_t offset = 0;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-i") == 0 && i + 1 < argc) { in_path = argv[++i]; continue; }
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) { out_dir = argv[++i]; continue; }
        if (strcmp(argv[i], "--offset") == 0 && i + 1 < argc) { offset = strtoull(argv[++i], NULL, 10); continue; }
        if (strcmp(argv[i], "-d") == 0 && i + 1 < argc) { offset = strtoull(argv[++i], NULL, 10); continue; } // backward compat
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) { usage_prove(argv[0]); return 0; }
        fprintf(stderr, "Error: unknown option '%s'\n", argv[i]);
        usage_prove(argv[0]);
        return 1;
    }

    std::istream *in = &std::cin;
    std::ifstream inf;
    if (!in_path.empty()) {
        inf.open(in_path, std::ios_base::in | std::ios::binary);
        if (!inf) { fprintf(stderr, "Error: cannot open input file '%s'\n", in_path.c_str()); return 1; }
        in = &inf;
    }

    ensure_dir(out_dir);
    g_cert_dir = out_dir;
    g_start_index = offset;
    prove_nums.clear();

    ensure_pari_init();

    std::string line;
    while (std::getline(*in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        mpz_class z(0);
        // try decimal first, then pari expression
        if (mpz_set_str(z.get_mpz_t(), line.c_str(), 10) != 0) {
            pari_eval_mpz(z.get_mpz_t(), line.c_str());
        }
        prove_nums.push_back(std::move(z));
        if (prove_nums.size() == 8) {
            std::vector<std::thread> vec;
            for (size_t i = 0; i < 8; i++) vec.emplace_back(prove_work, i);
            for (size_t i = 0; i < 8; i++) vec[i].join();
            g_start_index += 8;
            prove_nums.clear();
        }
    }
    if (!prove_nums.empty()) {
        std::vector<std::thread> vec;
        for (size_t i = 0; i < prove_nums.size(); i++) vec.emplace_back(prove_work, i);
        for (size_t i = 0; i < prove_nums.size(); i++) vec[i].join();
        g_start_index += prove_nums.size();
        prove_nums.clear();
    }

    ensure_pari_close();
    return 0;
}
