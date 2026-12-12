#include "pipeline.h"
#include "batch.h"
#include "gw_utility.new.h"
#include "pari_utils.h"
#include <ecm.h>
#include <omp.h>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <cstring>
#include <signal.h>
#include <unistd.h>

static std::string mpz_to_decimal(const mpz_class &z) {
    return z.get_str(10);
}

static std::string candidate_repr(const Candidate &c, bool out_num) {
    if (out_num) {
        // canonical decimal of the residual/value
        return mpz_to_decimal(c.value);
    }
    if (c.factor == 1) {
        if (!c.original_representation.empty()) return c.original_representation;
        return mpz_to_decimal(c.value);
    }
    std::string base = c.original_representation.empty() ? mpz_to_decimal(c.value) : c.original_representation;
    return base + "/" + c.factor.get_str(10);
}

int write_candidates(std::ostream &out, const CandidateSet &cs, bool out_num) {
    for (const auto &c : cs.items) out << candidate_repr(c, out_num) << '\n';
    out.flush();
    return out.good() ? 0 : 1;
}

int write_candidates_path(const std::string &out_path, const CandidateSet &cs, bool out_num) {
    if (out_path.empty()) return write_candidates(std::cout, cs, out_num);
    std::ofstream out(out_path, std::ios_base::out | std::ios::binary);
    if (!out) { fprintf(stderr, "Error: cannot open output file '%s'\n", out_path.c_str()); return 1; }
    return write_candidates(out, cs, out_num);
}

static void pari_eval_crash(int) {
    fprintf(stderr, "\033[1;31mError: input has non-integer values\nCheck the input\033[0m\n");
    _exit(1);
}

int load_candidates_from_stream(std::istream &in, CandidateSet &cs, bool pure_num, bool out_num_default_repr) {
    std::string line;
    size_t done = 0;
    ensure_pari_init();
    signal(SIGFPE, pari_eval_crash);
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        Candidate c;
        c.factor = 1;
        if (pure_num) {
            if (mpz_set_str(c.value.get_mpz_t(), line.c_str(), 10) != 0) {
                if (mpz_set_str(c.value.get_mpz_t(), line.c_str(), 0) != 0) {
                    fprintf(stderr, "Error: invalid integer: %s\n", line.c_str());
                    signal(SIGFPE, NULL);
                    ensure_pari_close();
                    return 1;
                }
            }
        } else {
            if (mpz_set_str(c.value.get_mpz_t(), line.c_str(), 10) == 0) {
                // ok
            } else {
                pari_eval_mpz(c.value.get_mpz_t(), line.c_str());
            }
        }
        c.original_representation = out_num_default_repr ? mpz_to_decimal(c.value) : line;
        cs.items.push_back(std::move(c));
        if (++done % 1000 == 0) fprintf(stderr, "%lu\r", (unsigned long)done);
    }
    signal(SIGFPE, NULL);
    ensure_pari_close();
    return 0;
}

int load_candidates_from_path(const std::string &path, CandidateSet &cs, bool pure_num, bool out_num_default_repr) {
    std::ifstream in(path, std::ios_base::in | std::ios::binary);
    if (!in) { fprintf(stderr, "Error: cannot open input file '%s'\n", path.c_str()); return 1; }
    return load_candidates_from_stream(in, cs, pure_num, out_num_default_repr);
}

int load_candidates_from_stdin(CandidateSet &cs, bool pure_num, bool out_num_default_repr) {
    return load_candidates_from_stream(std::cin, cs, pure_num, out_num_default_repr);
}

int sort_candidates(CandidateSet &cs) {
    std::vector<size_t> idx(cs.items.size());
    for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
        int c = cmp(cs.items[a].value, cs.items[b].value);
        if (c != 0) return c < 0;
        return cs.items[a].original_representation < cs.items[b].original_representation;
    });
    CandidateSet out;
    out.items.reserve(cs.items.size());
    for (size_t i : idx) out.items.push_back(std::move(cs.items[i]));
    cs.items.swap(out.items);
    return 0;
}

static const char* stat_names[] = {"composite", "prp", "prime"};

int pm1_candidates(CandidateSet &cs, int B1) {
    if (B1 <= 0) return 0;
    size_t nfac = 0;
    size_t done = 0;
    const size_t total = cs.items.size();
#pragma omp parallel for schedule(dynamic) num_threads(8)
    for (size_t i = 0; i < cs.items.size(); i++) {
        mpz_class found = 1;
        bool got = false;
        if (cs.items[i].factor == 1 && cs.items[i].value > 1) {
            int isprp = gw_prp(cs.items[i].value.get_mpz_t());
            if (!isprp) {
                ecm_params param;
                ecm_init(param);
                param->method = ECM_PM1;
                int ret = ecm_factor(found.get_mpz_t(), cs.items[i].value.get_mpz_t(), (double)B1, param);
                if (ret != ECM_NO_FACTOR_FOUND && found > 1 && found < cs.items[i].value) {
                    got = true;
                }
                ecm_clear(param);
            }
        }
        if (got) {
            #pragma omp critical
            {
                if (cs.items[i].factor == 1 && found > 1 && cs.items[i].value % found == 0) {
                    cs.items[i].factor = found;
                    cs.items[i].value = cs.items[i].value / found;
                    nfac++;
                    int st = gw_prp(found.get_mpz_t());
                    gmp_fprintf(stderr, "%s has a %s factor of %d digits: %Zd\n",
                        cs.items[i].original_representation.c_str(), stat_names[st],
                        (int)mpz_sizeinbase(found.get_mpz_t(), 10), found.get_mpz_t());
                }
            }
        }
        size_t d;
        #pragma omp atomic capture
        d = ++done;
        fprintf(stderr, "P-1 %lu/%lu cracked %lu nums\t\t\t\t\r", (unsigned long)d, (unsigned long)total, (unsigned long)nfac);
    }
    fprintf(stderr, "\n");
    return 0;
}

static void ecm_level_run(CandidateSet &cs, double B1, int ncurves, const char *label, size_t &nfac) {
    size_t done = 0;
    const size_t total = cs.items.size();
#pragma omp parallel for schedule(dynamic) num_threads(8)
    for (size_t i = 0; i < cs.items.size(); i++) {
        if (cs.items[i].factor == 1 && cs.items[i].value > 1) {
            int isprp = gw_prp(cs.items[i].value.get_mpz_t());
            if (!isprp) {
                for (int t = 0; t < ncurves; t++) {
                    mpz_class found = 1;
                    ecm_params param;
                    ecm_init(param);
                    param->method = ECM_ECM;
                    int ret = ecm_factor(found.get_mpz_t(), cs.items[i].value.get_mpz_t(), B1, param);
                    ecm_clear(param);
                    if (ret != ECM_NO_FACTOR_FOUND && found > 1 && found < cs.items[i].value && cs.items[i].value % found == 0) {
                        #pragma omp critical
                        {
                            if (cs.items[i].factor == 1) {
                                cs.items[i].factor = found;
                                cs.items[i].value = cs.items[i].value / found;
                                nfac++;
                                int st = gw_prp(found.get_mpz_t());
                                gmp_fprintf(stderr, "%s has a %s factor of %d digits: %Zd\n",
                                    cs.items[i].original_representation.c_str(), stat_names[st],
                                    (int)mpz_sizeinbase(found.get_mpz_t(), 10), found.get_mpz_t());
                            }
                        }
                        break;
                    }
                }
            }
        }
        size_t d;
        #pragma omp atomic capture
        d = ++done;
        fprintf(stderr, "%s %lu/%lu cracked %lu nums\t\t\t\t\r", label, (unsigned long)d, (unsigned long)total, (unsigned long)nfac);
    }
    fprintf(stderr, "\n");
}

int ecm_candidates(CandidateSet &cs, double tlevel) {
    if (tlevel <= 0) return 0;
    size_t nfac = 0;
    if (tlevel >= 10 && tlevel <= 15) {
        ecm_level_run(cs, 2000.0, (int)(30 * (tlevel - 10) / 5.0), "T1", nfac);
    }
    if (tlevel > 15 && tlevel <= 20) {
        ecm_level_run(cs, 11000.0, (int)(74 * (tlevel - 15) / 5.0), "T2", nfac);
    }
    if (tlevel > 20 && tlevel <= 25) {
        ecm_level_run(cs, 50000.0, (int)(214 * (tlevel - 20) / 5.0), "T3", nfac);
    }
    if (tlevel > 25 && tlevel <= 30) {
        ecm_level_run(cs, 250000.0, (int)(430 * (tlevel - 25) / 5.0), "T4", nfac);
    }
    if (tlevel < 10 || tlevel > 30) {
        // fallback: treat as B1-like single pass with default curves
        int curves = (tlevel > 0 && tlevel < 10) ? (int)tlevel : 10;
        ecm_level_run(cs, 11000.0, curves, "ECM", nfac);
    }
    return 0;
}

int test_candidates(CandidateSet &cs) {
    size_t nprp = 0;
    size_t total = cs.items.size();
    // retain only probable primes
    std::vector<char> keep(cs.items.size(), 0);
    size_t done = 0;
#pragma omp parallel for schedule(dynamic) num_threads(8)
    for (size_t i = 0; i < cs.items.size(); i++) {
        int r = gw_prp(cs.items[i].value.get_mpz_t());
        if (r) {
            keep[i] = 1;
            #pragma omp atomic
            nprp++;
        }
        size_t d;
        #pragma omp atomic capture
        d = ++done;
        if (total > 128) fprintf(stderr, "tested %lu numbers, found %lu prps\r", (unsigned long)d, (unsigned long)nprp);
    }
    fprintf(stderr, "tested %lu numbers, found %lu prps\n", (unsigned long)total, (unsigned long)nprp);
    CandidateSet out;
    out.items.reserve(nprp);
    for (size_t i = 0; i < cs.items.size(); i++) if (keep[i]) out.items.push_back(std::move(cs.items[i]));
    cs.items.swap(out.items);
    return 0;
}

int run_pipeline(CandidateSet &cs, const PipelineOptions &opt) {
    if (opt.sort) sort_candidates(cs);
    if (opt.run_pm1) pm1_candidates(cs, opt.pm1_B1);
    if (opt.run_ecm) ecm_candidates(cs, opt.ecm_level);
    if (opt.run_test) test_candidates(cs);
    return 0;
}
