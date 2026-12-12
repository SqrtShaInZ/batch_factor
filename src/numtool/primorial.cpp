#include "batch.h"
#include <cstring>
#include <string>

#if __has_include(<primesieve.h>)
#include <primesieve.h>
#endif
#if __has_include(<primecount.h>)
#include <primecount.h>
#endif

static inline void mark_bit(uint64_t* s, int o) { s[o >> 6] |= 1ull << (o & 63); }
static inline bool test_bit(const uint64_t* s, int o) { return (s[o >> 6] & (1ull << (o & 63))) != 0; }

struct PrimeCursorImpl {
    uint64_t start = 0;
    uint64_t end = 0;
    uint64_t base = 0;
    int sieve_span = 1 << 22;
    int sieve_words = (1 << 22) >> 7;
    int wheel_size = 3 * 5 * 7 * 11;
    std::vector<uint64_t> sieve;
    std::vector<uint64_t> pattern;
    std::vector<int> primes_small;
    int mcnt = 0;
    std::vector<uint64_t> buf;
    size_t buf_pos = 0;
    bool finished = false;
    bool emitted_two = false;
};

static void pc_update_sieve(PrimeCursorImpl &c) {
    uint64_t o = c.base % (uint64_t)c.wheel_size;
    o = (o + ((o * 85) & 127) * (uint64_t)c.wheel_size) >> 7;
    for (int i = 0, k; i < c.sieve_words; i += k, o = 0) {
        k = std::min(c.wheel_size - (int)o, c.sieve_words - i);
        memcpy(c.sieve.data() + i, c.pattern.data() + o, (size_t)k * sizeof(uint64_t));
    }
    if (c.base == 0) {
        c.sieve[0] |= 1ull;
        c.sieve[0] &= ~46ull;
    }
    for (int i = 0; i < c.mcnt; ++i) {
        int p = c.primes_small[i];
        uint64_t j = (uint64_t)p * (uint64_t)p;
        uint64_t seg_end = c.base + (uint64_t)c.sieve_span - 1;
        if (j > seg_end) break;
        uint64_t start_idx;
        if (j > c.base) start_idx = (j - c.base) >> 1;
        else {
            uint64_t r = c.base % (uint64_t)p;
            uint64_t j2 = (r == 0) ? 0 : (uint64_t)p - r;
            if ((j2 & 1) == 0) j2 += p;
            start_idx = j2 >> 1;
        }
        uint64_t limit = (uint64_t)c.sieve_span >> 1;
        while (start_idx < limit) {
            mark_bit(c.sieve.data(), (int)start_idx);
            start_idx += (uint64_t)p;
        }
    }
}

static void pc_pre_sieve(PrimeCursorImpl &c) {
    c.sieve.assign((size_t)c.sieve_words, 0);
    c.pattern.assign((size_t)c.wheel_size, 0);

    // small holds odd numbers up to 2*1048576+1; index = n>>1
    const int small_limit = 1048576;
    std::vector<uint64_t> small(((small_limit + 64) >> 6) + 2, 0);
    for (int i = 3; i < 2048; i += 2) {
        if (!test_bit(small.data(), i >> 1)) {
            int start = (i * i) >> 1;
            for (int j = start; j <= small_limit; j += i) mark_bit(small.data(), j);
        }
    }
    c.primes_small.clear();
    for (int i = 6; i <= small_limit; ++i) {
        if (!test_bit(small.data(), i)) c.primes_small.push_back((i << 1) + 1);
    }
    c.mcnt = (int)c.primes_small.size();

    int pattern_bits = c.wheel_size * 64;
    for (int i = 1; i < pattern_bits; i += 3) mark_bit(c.pattern.data(), i);
    for (int i = 2; i < pattern_bits; i += 5) mark_bit(c.pattern.data(), i);
    for (int i = 3; i < pattern_bits; i += 7) mark_bit(c.pattern.data(), i);
    for (int i = 5; i < pattern_bits; i += 11) mark_bit(c.pattern.data(), i);
}

static void pc_fill_buffer(PrimeCursorImpl &c) {
    c.buf.clear();
    c.buf_pos = 0;
    while (c.buf.empty()) {
        if (c.base >= c.end) { c.finished = true; return; }
        pc_update_sieve(c);
        for (int wi = 0; wi < c.sieve_words; ++wi) {
            uint64_t w = ~c.sieve[wi];
            while (w) {
                int pbit = __builtin_ctzll(w);
                w &= w - 1;
                uint64_t val = c.base + ((uint64_t)wi << 7) + ((uint64_t)pbit << 1) + 1;
                if (val >= c.end) { c.base = c.end; return; }
                if (val < c.start) continue;
                if (val < 2) continue;
                c.buf.push_back(val);
            }
        }
        c.base += (uint64_t)c.sieve_span;
        if (c.buf.empty() && c.base >= c.end) { c.finished = true; return; }
    }
}

void prime_cursor_init(PrimeCursor &c, uint64_t start, uint64_t end) {
    PrimeCursorImpl *impl = new PrimeCursorImpl();
    impl->start = start;
    impl->end = end;
    impl->finished = (start >= end);
    impl->emitted_two = false;
    pc_pre_sieve(*impl);
    impl->base = (start / (uint64_t)impl->sieve_span) * (uint64_t)impl->sieve_span;
    c.impl = impl;
}

bool prime_cursor_next(PrimeCursor &c, uint64_t &out) {
    PrimeCursorImpl &impl = *reinterpret_cast<PrimeCursorImpl*>(c.impl);
    if (impl.finished) return false;
    if (!impl.emitted_two) {
        impl.emitted_two = true;
        if (impl.start <= 2 && 2 < impl.end) { out = 2; return true; }
    }
    if (impl.buf_pos >= impl.buf.size()) {
        pc_fill_buffer(impl);
        if (impl.finished || impl.buf_pos >= impl.buf.size()) return false;
    }
    out = impl.buf[impl.buf_pos++];
    return true;
}

void prime_cursor_clear(PrimeCursor &c) {
    if (!c.impl) return;
    delete reinterpret_cast<PrimeCursorImpl*>(c.impl);
    c.impl = NULL;
}

static void multiply_prime_buffer(mpz_t ret, const uint64_t *primes, size_t left, size_t right) {
    if (right - left == 0) { mpz_set_ui(ret, 1); return; }
    if (right - left < 64) {
        mpz_set_ui(ret, 1);
        for (size_t i = left; i < right; i++) mpz_mul_ui(ret, ret, (unsigned long)primes[i]);
        return;
    }
    size_t mid = left + (right - left) / 2;
    mpz_t a;
    mpz_init(a);
    multiply_prime_buffer(ret, primes, left, mid);
    multiply_prime_buffer(a, primes, mid, right);
    mpz_mul(ret, ret, a);
    mpz_clear(a);
}

static void multiply_small_buffer_parallel(mpz_t ret, const uint64_t *primes, size_t count) {
    if (count == 0) { mpz_set_ui(ret, 1); return; }
    const int parts = 8;
    mpz_t parts_mpz[8];
    size_t bounds[9];
    for (int i = 0; i <= parts; i++) bounds[i] = count * (size_t)i / (size_t)parts;
    for (int i = 0; i < parts; i++) mpz_init(parts_mpz[i]);
#pragma omp parallel for num_threads(8) schedule(static)
    for (int i = 0; i < parts; i++) {
        multiply_prime_buffer(parts_mpz[i], primes, bounds[i], bounds[i + 1]);
    }
    mpz_set(ret, parts_mpz[0]);
    for (int i = 1; i < parts; i++) mpz_mul(ret, ret, parts_mpz[i]);
    for (int i = 0; i < parts; i++) mpz_clear(parts_mpz[i]);
}

void primorial_range_chunks(uint64_t start, uint64_t end, mpz_t result, const char* out_path) {
    mpz_set_ui(result, 1);
    if (start >= end) {
        if (out_path) {
            FILE *f = fopen(out_path, "wb");
            if (f) { mpz_out_raw(f, result); fclose(f); }
        }
        return;
    }
    clock_t t_cpu = clock();
    auto t_wct = std::chrono::steady_clock::now();

    const uint64_t chunk_size = (uint64_t)1 << 32; // 2^32 value chunks
    uint64_t chunk_start = start;
    mpz_t chunk_prod, block_prod;
    mpz_init(chunk_prod);
    mpz_init(block_prod);

    std::vector<uint64_t> buf;
    buf.reserve(1 << 20);

    while (chunk_start < end) {
        uint64_t chunk_end = chunk_start + chunk_size;
        if (chunk_end < chunk_start || chunk_end > end) chunk_end = end;
        fprintf(stderr, "Algorithm B: chunk [%" PRIu64 ", %" PRIu64 ")\n", chunk_start, chunk_end);

        mpz_set_ui(chunk_prod, 1);
        PrimeCursor cur;
        prime_cursor_init(cur, chunk_start, chunk_end);
        uint64_t p;
        buf.clear();
        uint64_t count = 0;
        while (prime_cursor_next(cur, p)) {
            buf.push_back(p);
            count++;
            if (buf.size() >= (size_t)1 << 20) {
                multiply_small_buffer_parallel(block_prod, buf.data(), buf.size());
                mpz_mul(chunk_prod, chunk_prod, block_prod);
                buf.clear();
            }
        }
        if (!buf.empty()) {
            multiply_small_buffer_parallel(block_prod, buf.data(), buf.size());
            mpz_mul(chunk_prod, chunk_prod, block_prod);
            buf.clear();
        }
        prime_cursor_clear(cur);

        fprintf(stderr, "  chunk primes: %" PRIu64 "\n", count);
        mpz_mul(result, result, chunk_prod);
        BATCH_TIMING("  chunk [%" PRIu64 ", %" PRIu64 ")", t_cpu, t_wct, chunk_start, chunk_end);

        if (chunk_end == end) break;
        chunk_start = chunk_end;
    }

    mpz_clear(chunk_prod);
    mpz_clear(block_prod);

    if (out_path) {
        FILE *f = fopen(out_path, "wb");
        if (!f) { fprintf(stderr, "Error: cannot open %s for writing\n", out_path); return; }
        mpz_out_raw(f, result);
        fclose(f);
        fprintf(stderr, "Wrote primorial to %s\n", out_path);
    }
}

static void usage_primorial(const char* prog) {
    fprintf(stderr, "Usage: %s primorial --start START --end END -o OUT_PATH\n", prog);
}

int primorial_main(int argc, char** argv) {
    uint64_t start = 0;
    uint64_t end = 0;
    bool has_start = false;
    bool has_end = false;
    std::string out_path;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "--start") == 0 && i + 1 < argc) { start = strtoull(argv[++i], NULL, 10); has_start = true; continue; }
        if (strcmp(argv[i], "--end") == 0 && i + 1 < argc) { end = strtoull(argv[++i], NULL, 10); has_end = true; continue; }
        if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) { out_path = argv[++i]; continue; }
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) { usage_primorial(argv[0]); return 0; }
        fprintf(stderr, "Error: unknown option '%s'\n", argv[i]);
        usage_primorial(argv[0]);
        return 1;
    }
    if (!has_start || !has_end || out_path.empty()) {
        fprintf(stderr, "Error: --start, --end, and -o are required\n");
        usage_primorial(argv[0]);
        return 1;
    }
    if (start >= end) {
        fprintf(stderr, "Error: --start must be less than --end\n");
        return 1;
    }

    mpz_t result;
    mpz_init(result);
    primorial_range_chunks(start, end, result, out_path.c_str());
    mpz_clear(result);
    return 0;
}
