#ifndef CANDIDATE_H
#define CANDIDATE_H

#include <gmpxx.h>
#include <string>
#include <vector>

struct Candidate {
    mpz_class value;
    mpz_class factor; // 1 if none / unknown
    std::string original_representation;
};

struct CandidateSet {
    std::vector<Candidate> items;
};

#endif
