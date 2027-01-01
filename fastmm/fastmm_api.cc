// C entry point over OST 2.8.0's WrappedMMAlign (the position-based overload), for ctypes.
// Chains are given as concatenated arrays: len[i] residues each, xyz as 3 doubles a residue,
// seq as one character a residue, rna[i] 0/1, names separated by '\n'.
#include "fastmm_core.cc"
#include <cstring>
namespace {
void unpack(int n, const int* len, const double* xyz, const char* seq, const int* rna, const char* names,
            std::vector<geom::Vec3List>& pos, ost::seq::SequenceList& sl, std::vector<bool>& rv) {
  pos.resize(n); rv.resize(n);
  std::vector<std::string> nm; std::string cur;
  for (const char* p = names; *p; ++p) { if (*p == '\n') { nm.push_back(cur); cur.clear(); } else cur += *p; }
  nm.push_back(cur);
  size_t o = 0;
  for (int i = 0; i < n; ++i) {
    pos[i].resize(len[i]);
    for (int j = 0; j < len[i]; ++j) for (int k = 0; k < 3; ++k) pos[i][j].v[k] = xyz[3 * (o + j) + k];
    sl.AddSequence(ost::seq::CreateSequence(nm[i], std::string(seq + o, seq + o + len[i])));
    rv[i] = rna[i] != 0;
    o += len[i];
  }
}
thread_local std::string last_error;
}
extern "C" {
const char* fastmm_error() { return last_error.c_str(); }
// out: tm[0] tm_score, tm[1] tm_score_swapped, tm[2] rmsd; alen aligned length;
// assign1[i] = index of the chain of complex 2 mapped to chain i of complex 1, or -1. Returns 0, or -1 on error.
int fastmm(int n1, const int* len1, const double* xyz1, const char* seq1, const int* rna1, const char* names1,
           int n2, const int* len2, const double* xyz2, const char* seq2, const int* rna2, const char* names2,
           int fast, double* tm, int* alen, int* assign1) {
  try {
    std::vector<geom::Vec3List> p1, p2; ost::seq::SequenceList s1, s2; std::vector<bool> r1, r2;
    unpack(n1, len1, xyz1, seq1, rna1, names1, p1, s1, r1);
    unpack(n2, len2, xyz2, seq2, rna2, names2, p2, s2, r2);
    std::map<int, int> none;
    ost::bindings::MMAlignResult r = ost::bindings::WrappedMMAlign(p1, p2, s1, s2, r1, r2, fast != 0, none);
    tm[0] = r.tm_score; tm[1] = r.tm_score_swapped; tm[2] = r.rmsd; *alen = r.aligned_length;
    for (int i = 0; i < n1; ++i) assign1[i] = -1;
    for (size_t k = 0; k < r.ent1_mapped_chains.size(); ++k) {
      int a = -1, b = -1;
      for (int i = 0; i < n1; ++i) if (s1[i].GetName() == r.ent1_mapped_chains[k]) { a = i; break; }
      for (int j = 0; j < n2; ++j) if (s2[j].GetName() == r.ent2_mapped_chains[k]) { b = j; break; }
      if (a >= 0) assign1[a] = b;
    }
    return 0;
  } catch (const std::exception& e) { last_error = e.what(); return -1; }
}
}
