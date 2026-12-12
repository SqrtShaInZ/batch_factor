#ifndef PIPELINE_H
#define PIPELINE_H

#include "candidate.h"
#include <iosfwd>
#include <string>

struct PipelineOptions {
    bool sort = false;
    bool run_ecm = false;
    double ecm_level = 0.0;
    bool run_pm1 = false;
    int pm1_B1 = 0;
    bool run_test = false;
    bool out_num = false;
};

int sort_candidates(CandidateSet &cs);
int test_candidates(CandidateSet &cs);
int pm1_candidates(CandidateSet &cs, int B1);
int ecm_candidates(CandidateSet &cs, double level);
int run_pipeline(CandidateSet &cs, const PipelineOptions &opt);

int write_candidates(std::ostream &out, const CandidateSet &cs, bool out_num);
int write_candidates_path(const std::string &out_path, const CandidateSet &cs, bool out_num);

int load_candidates_from_stream(std::istream &in, CandidateSet &cs, bool pure_num, bool out_num_default_repr);
int load_candidates_from_path(const std::string &path, CandidateSet &cs, bool pure_num, bool out_num_default_repr);
int load_candidates_from_stdin(CandidateSet &cs, bool pure_num, bool out_num_default_repr);

#endif
