#ifndef PARI_UTILS_H
#define PARI_UTILS_H

#include <gmp.h>

void pari_eval_mpz(mpz_ptr out, const char *expr);
void ensure_pari_init();
void ensure_pari_close();

#endif
