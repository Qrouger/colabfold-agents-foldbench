// Minimal stand-ins for the OpenStructure types used by wrap_tmalign.cc, so its
// US-align code (OST 2.8.0, modules/bindings/src) compiles unchanged outside OST.
#pragma once
#include <string>
#include <vector>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
typedef std::string String;
typedef double Real;   // results are returned as double; the Python side applies OST's own Real width
namespace geom {
struct Vec3 { double v[3]; double operator[](int i) const { return v[i]; } };
typedef std::vector<Vec3> Vec3List;
struct Mat4 { Mat4() {} Mat4(double,double,double,double,double,double,double,double,
                             double,double,double,double,double,double,double,double) {} };
}
namespace ost {
struct Error : std::runtime_error { Error(const std::string& s) : std::runtime_error(s) {} };
namespace seq {
struct SequenceHandle {
  std::string name, s;
  const std::string& GetName() const { return name; }
  const std::string& GetString() const { return s; }
  int GetLength() const { return (int)s.size(); }
  char operator[](int i) const { return s[i]; }
};
struct SequenceList {
  std::vector<SequenceHandle> v;
  int GetCount() const { return (int)v.size(); }
  const SequenceHandle& operator[](int i) const { return v[i]; }
  void AddSequence(const SequenceHandle& s) { v.push_back(s); }
};
struct AlignmentHandle { void AddSequence(const SequenceHandle&) {} };
typedef std::vector<AlignmentHandle> AlignmentList;
inline AlignmentHandle CreateAlignment() { return AlignmentHandle(); }
inline SequenceHandle CreateSequence(const std::string& n, const std::string& s) { SequenceHandle h; h.name = n; h.s = s; return h; }
inline SequenceList CreateSequenceList() { return SequenceList(); }
}
namespace bindings {
struct TMAlignResult {
  TMAlignResult() {}
  Real rmsd = 0, tm_score = 0, tm_score_swapped = 0; int aligned_length = 0;
  geom::Mat4 transform; seq::AlignmentHandle alignment;
};
struct MMAlignResult {
  MMAlignResult() {}
  MMAlignResult(Real rm, Real tm, Real tm_swp, int al, const geom::Mat4& t, const seq::AlignmentList& alns,
                const std::vector<String>& e1, const std::vector<String>& e2)
    : rmsd(rm), tm_score(tm), tm_score_swapped(tm_swp), aligned_length(al), transform(t), alignments(alns),
      ent1_mapped_chains(e1), ent2_mapped_chains(e2) {}
  Real rmsd = 0, tm_score = 0, tm_score_swapped = 0; int aligned_length = 0;
  geom::Mat4 transform; seq::AlignmentList alignments;
  std::vector<String> ent1_mapped_chains, ent2_mapped_chains;
};
}
}
