#include "batch.h"
#include "pipeline.h"
#include "pari_utils.h"
#include <iostream>
#include <gmpxx.h>
#include <pari/pari.h>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <cstring>

#define PARALLEL_FOR _Pragma("omp parallel for num_threads(8)")

static inline void mpz_set_u64(mpz_t z, uint64_t v) {
    if (v <= (uint64_t)ULONG_MAX) { mpz_set_ui(z, (unsigned long)v); return; }
    mpz_set_ui(z, (unsigned long)(uint32_t)(v >> 32));
    mpz_mul_2exp(z, z, 32);
    mpz_add_ui(z, z, (unsigned long)(uint32_t)v);
}

static inline uint64_t mpz_get_u64(const mpz_t z) {
    if (mpz_sgn(z) <= 0) return 0;
    unsigned long long out = 0;
    size_t count = 0;
    // export little-endian word
    mpz_export(&out, &count, -1, sizeof(out), 0, 0, z);
    (void)count;
    return (uint64_t)out;
}

struct BatchInfo {
    BatchType type = BATCH_NONE;
    mpz_t k, b, n, c;
    mpz_t k0, c0;
    mpz_t B; // b^n
    bool inited = false;
};
static void batch_info_init(BatchInfo &bi) {
    mpz_inits(bi.k, bi.b, bi.n, bi.c, bi.k0, bi.c0, bi.B, NULL);
    bi.inited = true;
    bi.type = BATCH_NONE;
}
static void batch_info_clear(BatchInfo &bi) {
    if (!bi.inited) return;
    mpz_clears(bi.k, bi.b, bi.n, bi.c, bi.k0, bi.c0, bi.B, NULL);
    bi.inited = false;
}

static std::map<unsigned long, int> mobius_table;
static int mobius_func(unsigned long n) {
    if (n == 0) return 0;
    if (mobius_table.count(n)) return mobius_table[n];
    unsigned long orig_n = n;
    unsigned long count = 0;
    if ((n & 1) == 0) { n >>= 1; count++; if ((n & 1) == 0) { mobius_table[orig_n] = 0; return 0; } }
    for (unsigned long p = 3; p * p <= n; p += 2) {
        if (n % p == 0) { count++; n /= p; if (n % p == 0) { mobius_table[orig_n] = 0; return 0; } }
    }
    if (n > 1) count++;
    mobius_table[orig_n] = ((count & 1) ? -1 : 1);
    return mobius_table[orig_n];
}
static void get_divisors(unsigned long n, std::vector<unsigned long> &divs) {
    divs.clear();
    for (unsigned long d = 1; d * d <= n; d++) { if (n % d == 0) { divs.push_back(d); if (d != n / d) divs.push_back(n / d); } }
    std::sort(divs.begin(), divs.end());
}
static void cyclotomic_eval(mpz_t res, uint64_t n, uint64_t x) {
    if (n == 0) { mpz_set_ui(res, 0); return; }
    if (n == 1) { if (x >= 1) { mpz_set_u64(res, x); mpz_sub_ui(res, res, 1); } else mpz_set_si(res, (long)x - 1); return; }
    if (x == 1) { mpz_set_ui(res, (n == 1) ? 0 : 1); return; }
    std::vector<unsigned long> divs;
    get_divisors((unsigned long)n, divs);
    mpz_t numerator, denominator, term;
    mpz_inits(numerator, denominator, term, NULL);
    mpz_set_ui(numerator, 1);
    mpz_set_ui(denominator, 1);
    for (unsigned long d : divs) {
        int mu = mobius_func((unsigned long)(n / d));
        if (mu == 0) continue;
        mpz_ui_pow_ui(term, (unsigned long)x, d);
        mpz_sub_ui(term, term, 1);
        if (mu > 0) mpz_mul(numerator, numerator, term);
        else mpz_mul(denominator, denominator, term);
    }
    if (mpz_cmp_ui(denominator, 1) == 0) mpz_set(res, numerator);
    else mpz_divexact(res, numerator, denominator);
    mpz_clears(numerator, denominator, term, NULL);
}
static void reduce_cyclotomic_index(uint64_t n, uint64_t &R, uint64_t &power_multiplier) {
    R = 1; uint64_t temp = n;
    if (temp % 2 == 0) { R *= 2; while (temp % 2 == 0) temp /= 2; }
    for (uint64_t p = 3; p * p <= temp; p += 2) { if (temp % p == 0) { R *= p; while (temp % p == 0) temp /= p; } }
    if (temp > 1) R *= temp;
    power_multiplier = n / R;
}
static std::string get_cyclotomic_string(uint64_t n, uint64_t x) {
    if (n == 0) return "0";
    if (n == 1) return std::to_string(x) + "-1";
    if (n == 2) return std::to_string(x) + "+1";
    if (x == 1) return "1";
    uint64_t R, power_multiplier;
    reduce_cyclotomic_index(n, R, power_multiplier);
    if (R == 1) return std::to_string(x) + "-1";
    if (R == 2) return std::to_string(x) + "^" + std::to_string(power_multiplier) + "+1";
    std::vector<unsigned long> divs;
    get_divisors((unsigned long)R, divs);
    std::map<uint64_t, bool> num_exponents;
    std::map<uint64_t, bool> den_exponents;
    for (unsigned long d : divs) {
        int mu = mobius_func((unsigned long)(R / d));
        if (mu == 0) continue;
        uint64_t final_exponent = d * power_multiplier;
        if (mu > 0) num_exponents[final_exponent] = true; else den_exponents[final_exponent] = true;
    }
    std::vector<std::string> simplified_multipliers;
    for (auto it = num_exponents.begin(); it != num_exponents.end(); ) {
        uint64_t exp_2d = it->first;
        if (exp_2d % 2 == 0) {
            uint64_t exp_d = exp_2d / 2;
            auto dit = den_exponents.find(exp_d);
            if (dit != den_exponents.end()) {
                simplified_multipliers.push_back(std::to_string(x) + "^" + std::to_string(exp_d) + "+1");
                den_exponents.erase(dit);
                it = num_exponents.erase(it);
                continue;
            }
        }
        ++it;
    }
    std::vector<std::string> simplified_divisors;
    for (auto it = den_exponents.begin(); it != den_exponents.end(); ) {
        uint64_t exp_2d = it->first;
        if (exp_2d % 2 == 0) {
            uint64_t exp_d = exp_2d / 2;
            auto nit = num_exponents.find(exp_d);
            if (nit != num_exponents.end()) {
                simplified_divisors.push_back(std::to_string(x) + "^" + std::to_string(exp_d) + "+1");
                num_exponents.erase(nit);
                it = den_exponents.erase(it);
                continue;
            }
        }
        ++it;
    }
    std::vector<std::string> numerators, denominators;
    for (auto const& kv : num_exponents) numerators.push_back(std::to_string(x) + "^" + std::to_string(kv.first) + "-1");
    for (auto const& kv : den_exponents) denominators.push_back(std::to_string(x) + "^" + std::to_string(kv.first) + "-1");
    std::string ret = ""; bool first = true;
    if (!numerators.empty()) { ret += "(" + numerators[0] + ")"; for (size_t i = 1; i < numerators.size(); i++) ret += "*(" + numerators[i] + ")"; first = false; }
    for (const std::string& term : simplified_multipliers) { if (first) { ret += "(" + term + ")"; first = false; } else ret += "*(" + term + ")"; }
    if (ret.empty() && (!denominators.empty() || !simplified_divisors.empty())) ret = "1";
    for (const std::string& term : denominators) ret += "/(" + term + ")";
    for (const std::string& term : simplified_divisors) ret += "/(" + term + ")";
    return ret;
}

#define EVALUATE_INIT(V) do { mpz_sub(var, var, V); length = mpz_get_ui(var) + 1; \
    nums = (mpz_t*)malloc(length * sizeof(mpz_t)); \
    strs = (char**)malloc(length * sizeof(char*)); \
    for (size_t i = 0; i < length; i++) strs[i] = (char*)malloc(4096); } while(0)
#define EVALUATE_INIT_INT(V) do { var_int -= (V); length = (size_t)var_int + 1; \
    nums = (mpz_t*)malloc(length * sizeof(mpz_t)); \
    strs = (char**)malloc(length * sizeof(char*)); \
    for (size_t i = 0; i < length; i++) strs[i] = (char*)malloc(4096); } while(0)
#define EVALUATE_CANONICALIZE do { for (size_t i = 0; i < length; i++) { \
    if (strs[i][0] == '1' && strs[i][1] == '*') strcpy(strs[i], strs[i] + 2); } } while(0)

static size_t evaluate(mpz_t*& nums, char**& strs, const char* input_c, BatchInfo &bi) {
    mpz_t k, b, n, c, var, num;
    mpz_inits(k, b, n, c, var, num, NULL);
    size_t length = 0;
    unsigned long k_int = 0, b_int = 0, var_int = 0;
    nums = NULL; strs = NULL;
    char *input = const_cast<char*>(input_c);

    // KBNC_K: (k-var)*b^n+c
    if (gmp_sscanf(input, "(%Zd-%Zd)*%Zd^%Zd%Zd", &k, &var, &b, &n, &c) == 5 && mpz_cmp_ui(c, 0) != 0) {
        mpz_t k_start; mpz_init_set(k_start, var);
        EVALUATE_INIT(k);
        mpz_pow_ui(num, b, mpz_get_ui(n));
        mpz_init(nums[0]);
        mpz_mul(nums[0], num, k_start);
        for (size_t i = 1; i < length; i++) { mpz_init(nums[i]); mpz_add(nums[i], nums[i - 1], num); }
        PARALLEL_FOR for (size_t i = 0; i < length; i++) mpz_add(nums[i], nums[i], c);
        if (mpz_sgn(c) < 0) {
            mpz_t cabs, kn; mpz_init(cabs); mpz_init_set(kn, k_start); mpz_neg(cabs, c);
            for (size_t i = 0; i < length; i++) { gmp_sprintf(strs[i], "%Zd*%Zd^%Zd-%Zd", kn, b, n, cabs); mpz_add_ui(kn, kn, 1); }
            mpz_clears(cabs, kn, NULL);
        } else {
            mpz_t kn; mpz_init_set(kn, k_start);
            for (size_t i = 0; i < length; i++) { gmp_sprintf(strs[i], "%Zd*%Zd^%Zd+%Zd", kn, b, n, c); mpz_add_ui(kn, kn, 1); }
            mpz_clear(kn);
        }
        EVALUATE_CANONICALIZE;
        bi.type = BATCH_KBNC_K;
        mpz_set(bi.k, k); mpz_set(bi.b, b); mpz_set(bi.n, n); mpz_set(bi.c, c); mpz_set(bi.k0, k_start);
        mpz_pow_ui(bi.B, b, mpz_get_ui(n));
        mpz_clear(k_start);
        mpz_clears(k,b,n,c,var,num,NULL);
        return length;
    }

    // KBNC_B: k*(b-var)^n+c
    if (gmp_sscanf(input, "%Zd*(%Zd-%Zd)^%Zd%Zd", &k, &b, &var, &n, &c) == 5 && mpz_cmp_ui(c, 0) != 0) {
        mpz_t b_start; mpz_init_set(b_start, var);
        EVALUATE_INIT(b);
        mpz_t bcur; mpz_init_set(bcur, b_start);
        for (size_t i = 0; i < length; i++) { mpz_init(nums[i]); mpz_pow_ui(nums[i], bcur, mpz_get_ui(n)); mpz_add_ui(bcur, bcur, 1); }
        PARALLEL_FOR for (size_t i = 0; i < length; i++) { mpz_mul(nums[i], nums[i], k); mpz_add(nums[i], nums[i], c); }
        if (mpz_sgn(c) < 0) {
            mpz_t cabs, bn; mpz_init(cabs); mpz_init_set(bn, b_start); mpz_neg(cabs, c);
            for (size_t i = 0; i < length; i++) { gmp_sprintf(strs[i], "%Zd*%Zd^%Zd-%Zd", k, bn, n, cabs); mpz_add_ui(bn, bn, 1); }
            mpz_clears(cabs, bn, NULL);
        } else {
            mpz_t bn; mpz_init_set(bn, b_start);
            for (size_t i = 0; i < length; i++) { gmp_sprintf(strs[i], "%Zd*%Zd^%Zd+%Zd", k, bn, n, c); mpz_add_ui(bn, bn, 1); }
            mpz_clear(bn);
        }
        EVALUATE_CANONICALIZE;
        bi.type = BATCH_KBNC_B;
        mpz_set(bi.k, k); mpz_set(bi.b, b); mpz_set(bi.n, n); mpz_set(bi.c, c); mpz_set(bi.k0, b_start);
        mpz_clears(b_start, bcur, k,b,n,c,var,num,NULL);
        return length;
    }

    // KBNC_N: k*b^(n-var)+c
    if (gmp_sscanf(input, "%Zd*%Zd^(%Zd-%Zd)%Zd", &k, &b, &n, &var, &c) == 5 && mpz_cmp_ui(c, 0) != 0) {
        mpz_t n_start; mpz_init_set(n_start, var);
        EVALUATE_INIT(n);
        mpz_pow_ui(num, b, mpz_get_ui(n_start));
        mpz_mul(num, num, k);
        mpz_init_set(nums[0], num);
        for (size_t i = 1; i < length; i++) { mpz_mul(num, num, b); mpz_init_set(nums[i], num); }
        PARALLEL_FOR for (size_t i = 0; i < length; i++) mpz_add(nums[i], nums[i], c);
        if (mpz_sgn(c) < 0) {
            mpz_t cabs, nn; mpz_init(cabs); mpz_init_set(nn, n_start); mpz_neg(cabs, c);
            for (size_t i = 0; i < length; i++) { gmp_sprintf(strs[i], "%Zd*%Zd^%Zd-%Zd", k, b, nn, cabs); mpz_add_ui(nn, nn, 1); }
            mpz_clears(cabs, nn, NULL);
        } else {
            mpz_t nn; mpz_init_set(nn, n_start);
            for (size_t i = 0; i < length; i++) { gmp_sprintf(strs[i], "%Zd*%Zd^%Zd+%Zd", k, b, nn, c); mpz_add_ui(nn, nn, 1); }
            mpz_clear(nn);
        }
        EVALUATE_CANONICALIZE;
        bi.type = BATCH_KBNC_N;
        mpz_set(bi.k, k); mpz_set(bi.b, b); mpz_set(bi.n, n); mpz_set(bi.c, c); mpz_set(bi.k0, n_start);
        mpz_clear(n_start);
        mpz_clears(k,b,n,c,var,num,NULL);
        return length;
    }

    // KBNC_Ca: k*b^n+(c-var)
    if (gmp_sscanf(input, "%Zd*%Zd^%Zd+(%Zd-%Zd)", &k, &b, &n, &c, &var) == 5 && mpz_cmp_ui(c, 0) != 0) {
        mpz_t c_start; mpz_init_set(c_start, var);
        EVALUATE_INIT(c);
        mpz_pow_ui(num, b, mpz_get_ui(n));
        mpz_mul(num, num, k);
        mpz_add(num, num, c_start);
        mpz_init_set(nums[0], num);
        for (size_t i = 1; i < length; i++) { mpz_add_ui(num, num, 1); mpz_init_set(nums[i], num); }
        mpz_t cn; mpz_init_set(cn, c_start);
        for (size_t i = 0; i < length; i++) { gmp_sprintf(strs[i], "%Zd*%Zd^%Zd+%Zd", k, b, n, cn); mpz_add_ui(cn, cn, 1); }
        mpz_clear(cn);
        EVALUATE_CANONICALIZE;
        bi.type = BATCH_KBNC_CA;
        mpz_set(bi.k, k); mpz_set(bi.b, b); mpz_set(bi.n, n); mpz_set(bi.c, c);
        mpz_set(bi.c0, c_start);
        mpz_pow_ui(bi.B, b, mpz_get_ui(n));
        mpz_clear(c_start);
        mpz_clears(k,b,n,c,var,num,NULL);
        return length;
    }

    // KBNC_Cb: k*b^n-(var-c)
    if (gmp_sscanf(input, "%Zd*%Zd^%Zd-(%Zd-%Zd)", &k, &b, &n, &var, &c) == 5 && mpz_cmp_ui(c, 0) != 0) {
        mpz_neg(c, c); mpz_neg(var, var);
        mpz_t c_start; mpz_init_set(c_start, c); // -orig_c
        EVALUATE_INIT(c);
        mpz_pow_ui(num, b, mpz_get_ui(n));
        mpz_mul(num, num, k);
        mpz_add(num, num, c_start);
        mpz_init_set(nums[0], num);
        for (size_t i = 1; i < length; i++) { mpz_add_ui(num, num, 1); mpz_init_set(nums[i], num); }
        mpz_t cn; mpz_init_set(cn, c_start);
        for (size_t i = 0; i < length; i++) { gmp_sprintf(strs[i], "%Zd*%Zd^%Zd%Zd", k, b, n, cn); mpz_add_ui(cn, cn, 1); }
        mpz_clear(cn);
        EVALUATE_CANONICALIZE;
        bi.type = BATCH_KBNC_CB;
        mpz_set(bi.k, k); mpz_set(bi.b, b); mpz_set(bi.n, n); mpz_set(bi.c, c_start);
        mpz_set(bi.c0, c_start);
        mpz_pow_ui(bi.B, b, mpz_get_ui(n));
        mpz_clear(c_start);
        mpz_clears(k,b,n,c,var,num,NULL);
        return length;
    }

    // Phi(k-var, b)  => k ranges from var_int to k_int
    if (sscanf(input, "Phi(%lu-%lu,%lu)", &k_int, &var_int, &b_int) == 3) {
        unsigned long k_end = k_int;
        unsigned long k_start = var_int;
        if (k_end < k_start) { mpz_clears(k,b,n,c,var,num,NULL); return 0; }
        length = (size_t)(k_end - k_start) + 1;
        nums = (mpz_t*)malloc(length * sizeof(mpz_t));
        strs = (char**)malloc(length * sizeof(char*));
        for (size_t i = 0; i < length; i++) strs[i] = (char*)malloc(4096);
        PARALLEL_FOR for (size_t i = 0; i < length; i++) {
            mpz_init(nums[i]);
            cyclotomic_eval(nums[i], (uint64_t)(k_start + i), b_int);
            std::string tmp = get_cyclotomic_string((uint64_t)(k_start + i), b_int);
            strcpy(strs[i], tmp.c_str());
        }
        bi.type = BATCH_PHI_BASE; // not a KBNC algorithm-A type
        mpz_clears(k,b,n,c,var,num,NULL);
        return length;
    }

    // Phi(k, b-var) => b ranges from var_int to b_int
    if (sscanf(input, "Phi(%lu,%lu-%lu)", &k_int, &b_int, &var_int) == 3) {
        unsigned long b_end = b_int;
        unsigned long b_start = var_int;
        if (b_end < b_start) { mpz_clears(k,b,n,c,var,num,NULL); return 0; }
        length = (size_t)(b_end - b_start) + 1;
        nums = (mpz_t*)malloc(length * sizeof(mpz_t));
        strs = (char**)malloc(length * sizeof(char*));
        for (size_t i = 0; i < length; i++) strs[i] = (char*)malloc(4096);
        PARALLEL_FOR for (size_t i = 0; i < length; i++) {
            mpz_init(nums[i]);
            cyclotomic_eval(nums[i], k_int, (uint64_t)(b_start + i));
            std::string tmp = get_cyclotomic_string(k_int, (uint64_t)(b_start + i));
            strcpy(strs[i], tmp.c_str());
        }
        bi.type = BATCH_PHI_BASE;
        mpz_clears(k,b,n,c,var,num,NULL);
        return length;
    }

    mpz_clears(k,b,n,c,var,num,NULL);
    return 0;
}

static void algorithm_a_trial_divide(mpz_t *nums, mpz_t *denoms, size_t length, const BatchInfo &bi,
                                     uint64_t start_prime, uint64_t end_prime) {
    if (length == 0) return;
    mpz_t pz, rem, inv, tmp, k0mod, c0mod, Bmod, KBmod;
    mpz_inits(pz, rem, inv, tmp, k0mod, c0mod, Bmod, KBmod, NULL);

    PrimeCursor cur;
    prime_cursor_init(cur, start_prime, end_prime);
    uint64_t p;
    uint64_t count_primes = 0;

    while (prime_cursor_next(cur, p)) {
        count_primes++;
        mpz_set_u64(pz, p);

        if (bi.type == BATCH_KBNC_K) {
            // N(i) = (k0 + i) * B + c  == 0 mod p
            mpz_mod(Bmod, bi.B, pz);
            if (mpz_sgn(Bmod) == 0) {
                // p | B, then N(i) ≡ c mod p
                mpz_mod(rem, bi.c, pz);
                if (mpz_sgn(rem) == 0) {
                    // p divides all N(i)
                    for (size_t i = 0; i < length; i++) {
                        while (mpz_divisible_p(nums[i], pz)) {
                            mpz_mul(denoms[i], denoms[i], pz);
                            mpz_divexact(nums[i], nums[i], pz);
                        }
                    }
                }
                continue;
            }
            // invB
            if (mpz_invert(inv, Bmod, pz) == 0) continue;
            mpz_mod(c0mod, bi.c, pz); // c
            // t = (-c mod p) * invB mod p
            mpz_sub(tmp, pz, c0mod); // -c mod p (if c0mod!=0)
            if (mpz_cmp(tmp, pz) == 0) mpz_set_ui(tmp, 0);
            mpz_mul(tmp, tmp, inv);
            mpz_mod(tmp, tmp, pz);
            mpz_mod(k0mod, bi.k0, pz);
            // i0 = (tmp - k0mod) mod p
            mpz_sub(tmp, tmp, k0mod);
            mpz_mod(tmp, tmp, pz);
            uint64_t i0 = mpz_get_u64(tmp);
            for (uint64_t i = i0; i < (uint64_t)length; i += p) {
                if (mpz_divisible_p(nums[(size_t)i], pz)) {
                    do {
                        mpz_mul(denoms[(size_t)i], denoms[(size_t)i], pz);
                        mpz_divexact(nums[(size_t)i], nums[(size_t)i], pz);
                    } while (mpz_divisible_p(nums[(size_t)i], pz));
                }
            }
        } else if (bi.type == BATCH_KBNC_CA || bi.type == BATCH_KBNC_CB) {
            // N(i) = k*B + c0 + i == 0 mod p => i ≡ -(k*B + c0) mod p
            mpz_mod(Bmod, bi.B, pz);
            mpz_mod(tmp, bi.k, pz);
            mpz_mul(KBmod, tmp, Bmod);
            mpz_mod(KBmod, KBmod, pz);
            mpz_mod(c0mod, bi.c0, pz);
            mpz_add(tmp, KBmod, c0mod);
            mpz_mod(tmp, tmp, pz);
            // i0 = (-tmp) mod p
            if (mpz_sgn(tmp) == 0) {
                // i0 = 0
                uint64_t i0 = 0;
                for (uint64_t i = i0; i < (uint64_t)length; i += p) {
                    if (mpz_divisible_p(nums[(size_t)i], pz)) {
                        do {
                            mpz_mul(denoms[(size_t)i], denoms[(size_t)i], pz);
                            mpz_divexact(nums[(size_t)i], nums[(size_t)i], pz);
                        } while (mpz_divisible_p(nums[(size_t)i], pz));
                    }
                }
            } else {
                mpz_sub(tmp, pz, tmp);
                uint64_t i0 = mpz_get_u64(tmp);
                for (uint64_t i = i0; i < (uint64_t)length; i += p) {
                    if (mpz_divisible_p(nums[(size_t)i], pz)) {
                        do {
                            mpz_mul(denoms[(size_t)i], denoms[(size_t)i], pz);
                            mpz_divexact(nums[(size_t)i], nums[(size_t)i], pz);
                        } while (mpz_divisible_p(nums[(size_t)i], pz));
                    }
                }
            }
        }
    }

    fprintf(stderr, "Algorithm A: streamed %" PRIu64 " primes\n", count_primes);
    prime_cursor_clear(cur);
    mpz_clears(pz, rem, inv, tmp, k0mod, c0mod, Bmod, KBmod, NULL);
}

static void tree_gcd(mpz_t *gcd, mpz_srcptr n, mpz_t *m, int no_m, clock_t t_cpu,
    std::chrono::steady_clock::time_point t_wct) {
    mpz_t **tree;
    int *width;
    int levels;
    int i, j;
    if (no_m <= 0) return;
    if (no_m == 1) {
        mpz_t r;
        mpz_init(r);
        mpz_mod(r, n, m[0]);
        mpz_gcd(gcd[0], r, m[0]);
        mpz_clear(r);
        return;
    }
    for (i = no_m, levels = 1; i > 1; i = (i + 1) / 2, levels++);
    tree = (mpz_t **)malloc(levels * sizeof(mpz_t *));
    width = (int *)malloc(levels * sizeof(int));
    width[0] = no_m;
    tree[1] = (mpz_t *)malloc(((no_m + 1) / 2) * sizeof(mpz_t));
    width[1] = (no_m + 1) / 2;
    clock_t original_t_cpu = t_cpu;
    std::chrono::steady_clock::time_point original_t_wct = t_wct;

    PARALLEL_FOR for (j = 0; j < no_m / 2; j++) {
        mpz_init(tree[1][j]);
        mpz_mul(tree[1][j], m[2 * j], m[2 * j + 1]);
    }
    BATCH_TIMING("\t\tmul level 1 (%u fragments)", t_cpu, t_wct, (unsigned)(no_m / 2));
    if (no_m % 2 != 0) mpz_init_set(tree[1][no_m / 2], m[no_m - 1]);

    for (i = 2; i < levels; i++) {
        width[i] = (width[i - 1] + 1) / 2;
        tree[i] = (mpz_t *)malloc(width[i] * sizeof(mpz_t));
        PARALLEL_FOR for (j = 0; j < width[i - 1] / 2; j++) {
            mpz_init(tree[i][j]);
            mpz_mul(tree[i][j], tree[i - 1][2 * j], tree[i - 1][2 * j + 1]);
        }
        j = width[i - 1] / 2;
        if (width[i - 1] % 2 != 0) mpz_init_set(tree[i][j], tree[i - 1][2 * j]);
        BATCH_TIMING("\t\tmul level %d (%u fragments)", t_cpu, t_wct, i, (unsigned)width[i]);
    }
    BATCH_TIMING("\t%s", original_t_cpu, original_t_wct, "mul");

    mpz_mod(tree[levels - 1][0], n, tree[levels - 1][0]);
    BATCH_TIMING("\t%s", t_cpu, t_wct, "main mod");

    for (i = levels - 2; i >= 1; i--) {
        PARALLEL_FOR for (j = 0; j < (width[i] / 2) * 2; j++) {
            mpz_mod(tree[i][j], tree[i + 1][j / 2], tree[i][j]);
        }
        j = (width[i] / 2) * 2;
        if (width[i] % 2 != 0) mpz_set(tree[i][j], tree[i + 1][j / 2]);
        BATCH_TIMING("\t\tmod level %d (%u fragments)", t_cpu, t_wct, i, (unsigned)width[i]);
    }
    BATCH_TIMING("\t%s", original_t_cpu, original_t_wct, "mod");

    PARALLEL_FOR for (j = 0; j < no_m; j++) {
        mpz_mod(gcd[j], tree[1][j / 2], m[j]);
        mpz_gcd(gcd[j], gcd[j], m[j]);
    }
    BATCH_TIMING("\t%s", t_cpu, t_wct, "gcd");

    for (i = 1; i < levels; i++) {
        for (j = 0; j < width[i]; j++) mpz_clear(tree[i][j]);
        free(tree[i]);
    }
    free(tree);
    free(width);
}

static void divide_out_factors(mpz_t *nums, mpz_t *denoms, mpz_t *gcds, size_t length) {
    size_t done_count = 0;
    PARALLEL_FOR for (size_t i = 0; i < length; i++) {
        while (mpz_cmp_ui(gcds[i], 1) != 0) {
            mpz_mul(denoms[i], denoms[i], gcds[i]);
            mpz_divexact(nums[i], nums[i], gcds[i]);
            mpz_gcd(gcds[i], nums[i], gcds[i]);
        }
        // progress
        // (not atomic but just cosmetic)
    }
    (void)done_count;
}

static int run_tree_gcd_on_range(mpz_t *nums, mpz_t *denoms, size_t length,
                                 uint64_t start_prime, uint64_t end_prime) {
    clock_t t_cpu = clock();
    auto t_wct = std::chrono::steady_clock::now();
    mpz_t *gcds_arr = (mpz_t*)malloc(length * sizeof(mpz_t));
    for (size_t i = 0; i < length; i++) mpz_init_set_ui(gcds_arr[i], 1);

    const uint64_t chunk_size = (uint64_t)1 << 32;
    uint64_t chunk_start = start_prime;
    mpz_t prim;
    mpz_init(prim);

    while (chunk_start < end_prime) {
        uint64_t chunk_end = chunk_start + chunk_size;
        if (chunk_end < chunk_start || chunk_end > end_prime) chunk_end = end_prime;

        fprintf(stderr, "Algorithm B: building primorial for [%" PRIu64 ", %" PRIu64 ")\n", chunk_start, chunk_end);
        primorial_range_chunks(chunk_start, chunk_end, prim, NULL);
        BATCH_TIMING("primorial chunk [%" PRIu64 ", %" PRIu64 ")", t_cpu, t_wct, chunk_start, chunk_end);

        tree_gcd(gcds_arr, prim, nums, (int)length, t_cpu, t_wct);
        BATCH_TIMING("tree gcd chunk [%" PRIu64 ", %" PRIu64 ")", t_cpu, t_wct, chunk_start, chunk_end);

        divide_out_factors(nums, denoms, gcds_arr, length);
        BATCH_TIMING("divide out chunk [%" PRIu64 ", %" PRIu64 ")", t_cpu, t_wct, chunk_start, chunk_end);

        for (size_t i = 0; i < length; i++) mpz_set_ui(gcds_arr[i], 1);

        if (chunk_end == end_prime) break;
        chunk_start = chunk_end;
    }

    mpz_clear(prim);
    for (size_t i = 0; i < length; i++) mpz_clear(gcds_arr[i]);
    free(gcds_arr);
    return 0;
}

static int run_tree_gcd_on_file_primorial(mpz_t *nums, mpz_t *denoms, size_t length, const char* prim_path) {
    clock_t t_cpu = clock();
    auto t_wct = std::chrono::steady_clock::now();
    FILE *f = fopen(prim_path, "rb");
    if (!f) {
        fprintf(stderr, "Error: cannot open primorial file '%s'\n", prim_path);
        return 1;
    }
    mpz_t n;
    mpz_init(n);
    size_t res = mpz_inp_raw(n, f);
    fclose(f);
    fprintf(stderr, "loaded primorial (%zu bytes read by mpz_inp_raw)\n", res);
    BATCH_TIMING("loading primorial", t_cpu, t_wct);

    mpz_t *gcds = (mpz_t*)malloc(length * sizeof(mpz_t));
    for (size_t i = 0; i < length; i++) mpz_init_set_ui(gcds[i], 1);
    tree_gcd(gcds, n, nums, (int)length, t_cpu, t_wct);
    BATCH_TIMING("%s", t_cpu, t_wct, "tree gcd");
    divide_out_factors(nums, denoms, gcds, length);
    BATCH_TIMING("%s", t_cpu, t_wct, "trial division");
    for (size_t i = 0; i < length; i++) mpz_clear(gcds[i]);
    free(gcds);
    mpz_clear(n);
    return 0;
}

static bool is_batch_expression(const char *s) {
    if (!s) return false;
    if (strstr(s, "Phi(") != NULL) return true;
    if (strchr(s, '^') != NULL && strchr(s, '-') != NULL) return true;
    return false;
}

static int load_numbers_from_file(const std::string &in_path, mpz_t *&nums, mpz_t *&denoms, char **&strs, size_t &length, bool pure_num) {
    std::ifstream inf(in_path, std::ios_base::in | std::ios::binary);
    if (!inf) { fprintf(stderr, "Error: cannot open %s\n", in_path.c_str()); return 1; }
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(inf, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        lines.push_back(line);
    }
    length = lines.size();
    if (length == 0) { fprintf(stderr, "Error: no input numbers in %s\n", in_path.c_str()); return 1; }
    nums = (mpz_t*)malloc(length * sizeof(mpz_t));
    denoms = (mpz_t*)malloc(length * sizeof(mpz_t));
    strs = (char**)malloc(length * sizeof(char*));
    ensure_pari_init();
    for (size_t i = 0; i < length; i++) {
        mpz_init(nums[i]);
        mpz_init_set_ui(denoms[i], 1);
        strs[i] = (char*)malloc(lines[i].size() + 64);
        if (pure_num) {
            if (mpz_set_str(nums[i], lines[i].c_str(), 10) != 0) mpz_set_str(nums[i], lines[i].c_str(), 0);
        } else {
            if (mpz_set_str(nums[i], lines[i].c_str(), 10) != 0) {
                pari_eval_mpz(nums[i], lines[i].c_str());
            }
        }
        strcpy(strs[i], lines[i].c_str());
    }
    ensure_pari_close();
    return 0;
}

static void to_candidateset(mpz_t *nums, mpz_t *denoms, char **strs, size_t length, CandidateSet &out) {
    out.items.clear();
    out.items.resize(length);
    for (size_t i = 0; i < length; i++) {
        mpz_set(out.items[i].value.get_mpz_t(), nums[i]);
        mpz_set(out.items[i].factor.get_mpz_t(), denoms[i]);
        out.items[i].original_representation = strs[i] ? std::string(strs[i]) : std::string();
        // keep residual as value and factor as factor (cofactor removed by trial division)
        // pipeline expects value to be the current candidate number; factor 1 or known factor
        // For factorized result from trial division: nums[i] is residual, denoms[i] is product of found factors.
        // We represent this as value = residual, factor = denoms[i] if !=1.
    }
}

static int factor_core(mpz_t *bnums, mpz_t *bdenoms, char **bstrs, size_t length, const BatchInfo &bi,
                       bool has_start, uint64_t start_prime, uint64_t end_prime,
                       const std::string &prim_path, CandidateSet &out) {
    clock_t t_cpu = clock();
    auto t_wct = std::chrono::steady_clock::now();
    (void)has_start;

    if (!prim_path.empty()) {
        int rc = run_tree_gcd_on_file_primorial(bnums, bdenoms, length, prim_path.c_str());
        if (rc != 0) return rc;
    } else {
        if (end_prime <= start_prime) { fprintf(stderr, "Error: --end must be > --start\n"); return 1; }
        if (bi.type == BATCH_KBNC_K || bi.type == BATCH_KBNC_CA || bi.type == BATCH_KBNC_CB) {
            fprintf(stderr, "Using Algorithm A (streamed primes) for KBNC batch type\n");
            algorithm_a_trial_divide(bnums, bdenoms, length, bi, start_prime, end_prime);
            BATCH_TIMING("Algorithm A", t_cpu, t_wct);
        } else {
            fprintf(stderr, "Using Algorithm B + tree GCD for batch type\n");
            run_tree_gcd_on_range(bnums, bdenoms, length, start_prime, end_prime);
            BATCH_TIMING("Algorithm B+tree_gcd", t_cpu, t_wct);
        }
    }

    to_candidateset(bnums, bdenoms, bstrs, length, out);
    return 0;
}

int factor_run_formula(const std::string &formula, bool has_start, uint64_t start, uint64_t end,
                       const std::string &prim_path, CandidateSet &out) {
    mpz_t *bnums = NULL;
    mpz_t *bdenoms = NULL;
    char **bstrs = NULL;
    size_t length = 0;
    BatchInfo bi;
    batch_info_init(bi);
    clock_t t_cpu = clock();
    auto t_wct = std::chrono::steady_clock::now();

    length = evaluate(bnums, bstrs, formula.c_str(), bi);
    if (length > 0) {
        bdenoms = (mpz_t*)malloc(length * sizeof(mpz_t));
        for (size_t i = 0; i < length; i++) mpz_init_set_ui(bdenoms[i], 1);
        BATCH_TIMING("evaluation (%zu numbers)", t_cpu, t_wct, length);
    } else {
        // single arbitrary number / expression
        bnums = (mpz_t*)malloc(sizeof(mpz_t));
        bdenoms = (mpz_t*)malloc(sizeof(mpz_t));
        bstrs = (char**)malloc(sizeof(char*));
        mpz_init(bnums[0]);
        mpz_init_set_ui(bdenoms[0], 1);
        bstrs[0] = (char*)malloc(formula.size() + 64);
        strcpy(bstrs[0], formula.c_str());
        if (mpz_set_str(bnums[0], formula.c_str(), 10) != 0) {
            ensure_pari_init();
            pari_eval_mpz(bnums[0], formula.c_str());
            ensure_pari_close();
        }
        bi.type = BATCH_ARBITRARY;
        length = 1;
    }

    int rc = factor_core(bnums, bdenoms, bstrs, length, bi, has_start, start, end, prim_path, out);
    for (size_t i = 0; i < length; i++) { mpz_clear(bnums[i]); mpz_clear(bdenoms[i]); free(bstrs[i]); }
    free(bnums); free(bdenoms); free(bstrs);
    batch_info_clear(bi);
    return rc;
}

int factor_run_file(const std::string &in_path, bool has_start, uint64_t start, uint64_t end,
                    const std::string &prim_path, CandidateSet &out) {
    mpz_t *bnums = NULL;
    mpz_t *bdenoms = NULL;
    char **bstrs = NULL;
    size_t length = 0;
    BatchInfo bi;
    batch_info_init(bi);
    bi.type = BATCH_ARBITRARY;

    int rc = load_numbers_from_file(in_path, bnums, bdenoms, bstrs, length, false);
    if (rc != 0) { batch_info_clear(bi); return rc; }
    rc = factor_core(bnums, bdenoms, bstrs, length, bi, has_start, start, end, prim_path, out);
    for (size_t i = 0; i < length; i++) { mpz_clear(bnums[i]); mpz_clear(bdenoms[i]); free(bstrs[i]); }
    free(bnums); free(bdenoms); free(bstrs);
    batch_info_clear(bi);
    return rc;
}

