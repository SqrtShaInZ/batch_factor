#include "pari_utils.h"
#include <pari/pari.h>
#include <climits>
#include <cstdlib>

static bool g_pari_inited = false;

static void Z_get_mpz (mpz_ptr z, GEN x) {
    const long l = lgefint (x) - 2;
    z->_mp_size = (signe (x) > 0 ? l : -l);
    _mpz_realloc (z, l);
    for (long i = 0; i < l; i++)
        (z->_mp_d) [i] = *int_W (x, i);
}

void pari_eval_mpz (mpz_ptr n, const char *e) {
    ensure_pari_init();
    pari_sp av = avma;
    GEN z = gp_read_str ((char*)e);
    Z_get_mpz (n, z);
    avma = av;
}

void ensure_pari_init() {
    if (g_pari_inited) return;
    pari_init_opts (1ul<<23, 0, INIT_JMPm | INIT_DFTm | INIT_noIMTm);
    paristack_setsize (1ul<<23, 1ul<<31);
    if (sizeof (long int) * CHAR_BIT >= 64)
        sd_threadsizemax ((char*)"1G", d_SILENT);
    pari_mt_init ();
    g_pari_inited = true;
}

void ensure_pari_close() {
    if (!g_pari_inited) return;
    pari_close();
    g_pari_inited = false;
}
