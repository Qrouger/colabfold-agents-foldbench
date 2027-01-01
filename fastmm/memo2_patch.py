#!/usr/bin/env python3
"""Chained step memo for US-align's TMscore8_search and TMscore8_search_standard.

Within one call, the refinement step  aligned set S -> (Kabsch, rotate, score) -> (t, u, score, S')
is a pure function of S (xtm, ytm, d and the score parameters are fixed for the call).
82% of steps repeat an earlier S, so each S is computed once and kept. Entries are chained
(S's entry points at S''s entry), so a repeated path costs a pointer load per step.

What the original leaves behind is kept exactly:
  * xt: rotated again at return with the last step's (t, u) when the last step was a hit;
  * r1/r2: every step is logged (set, length); at return the log is replayed backwards so
    that index k holds what the most recent step reaching past k wrote.
Usage: memo2_patch.py TMalign.h   (edits in place; applies to the unmodified file)
"""
import re, sys

path = sys.argv[1]
src = open(path).read()
assert "FASTMM_STEPMEMO2_" not in src, "already patched"

MEMO = r'''
#ifndef FASTMM_STEPMEMO2_
#define FASTMM_STEPMEMO2_
#include <unordered_map>
#include <vector>
#include <cstring>
#include <cstdint>
struct StepMemo {
    struct Entry { std::vector<int> key, next; double t[3], u[3][3], score; Entry* nx; bool fixed; };
    std::unordered_multimap<uint64_t, Entry> m;
    static uint64_t hash(const int* a, int n) {
        uint64_t h = 1469598103934665603ULL ^ (uint64_t)n;
        for (int i = 0; i < n; i++) { h ^= (uint64_t)(uint32_t)a[i]; h *= 1099511628211ULL; }
        return h;
    }
    Entry* find(const int* a, int n) {
        auto r = m.equal_range(hash(a, n));
        for (auto it = r.first; it != r.second; ++it)
            if ((int)it->second.key.size() == n && (n == 0 || !memcmp(it->second.key.data(), a, n * sizeof(int))))
                return &it->second;
        return nullptr;
    }
    Entry* put(const int* a, int n, const double t[3], double u[3][3], double score, const int* nx, int nn) {
        Entry e; e.key.assign(a, a + n); e.next.assign(nx, nx + nn); e.score = score; e.nx = nullptr;
        e.fixed = (nn == n) && (n == 0 || !memcmp(a, nx, n * sizeof(int)));
        for (int k = 0; k < 3; k++) { e.t[k] = t[k]; for (int c = 0; c < 3; c++) e.u[k][c] = u[k][c]; }
        return &m.emplace(hash(a, n), std::move(e))->second;
    }
};
struct StepLog { const int* p; int n, i0; };
static inline void steplog_replay(const std::vector<StepLog>& lg, int maxn, double** r1, double** r2,
                                  double** xtm, double** ytm) {
    int cov = 0;
    for (size_t s = lg.size(); s-- > 0 && cov < maxn;) {
        const StepLog& e = lg[s];
        if (e.n <= cov) continue;
        for (int k = cov; k < e.n; k++) {
            int m = e.p ? e.p[k] : e.i0 + k;
            r1[k][0] = xtm[m][0]; r1[k][1] = xtm[m][1]; r1[k][2] = xtm[m][2];
            r2[k][0] = ytm[m][0]; r2[k][1] = ytm[m][1]; r2[k][2] = ytm[m][2];
        }
        cov = e.n;
    }
}
#endif
'''

EXT = r'''//try to extend the alignment iteratively (chained step memo)
            d = local_d0_search + 1;
            { StepMemo::Entry* pe_ = nullptr;
            for(int it=0; it<n_it; it++)
            {
                StepMemo::Entry* e_;
                bool fresh_ = false;
                if (pe_ && pe_->nx) e_ = pe_->nx;
                else {
                    const int* kp_ = pe_ ? pe_->next.data() : i_ali;
                    int kn_ = pe_ ? (int)pe_->next.size() : n_cut;
                    e_ = memo_.find(kp_, kn_);
                    if (!e_) {
                        for(k=0; k<kn_; k++)
                        {
                            m=kp_[k];
                            r1[k][0]=xtm[m][0]; r1[k][1]=xtm[m][1]; r1[k][2]=xtm[m][2];
                            r2[k][0]=ytm[m][0]; r2[k][1]=ytm[m][1]; r2[k][2]=ytm[m][2];
                        }
                        Kabsch(r1, r2, kn_, 1, &rmsd, t, u);
                        do_rotation(xtm, xt, Lali, t, u);
                        int nn_=@SCORE@;
                        e_ = memo_.put(kp_, kn_, t, u, score, k_ali, nn_);
                        fresh_ = true;
                    }
                    if (pe_) pe_->nx = e_;
                }
                xt_stale_ = !fresh_;
                for(k=0; k<3; k++) { t[k]=e_->t[k]; u[k][0]=e_->u[k][0]; u[k][1]=e_->u[k][1]; u[k][2]=e_->u[k][2]; }
                score = e_->score;
                { int n_=(int)e_->key.size(); log_.push_back(StepLog{e_->key.data(), n_, 0}); if (n_>logmax_) logmax_=n_; }
                if(score>score_max)
                {
                    score_max=score;
                    for(k=0; k<3; k++)
                    {
                        t0[k]=t[k];
                        u0[k][0]=u[k][0];
                        u0[k][1]=u[k][1];
                        u0[k][2]=u[k][2];
                    }
                }
                if (e_->fixed) break;
                pe_ = e_;
            } //for iteration
            }'''

def nospace(s):
    return re.sub(r"\s+", "", s)

def patch_fn(src, name):
    m = re.search(r"\ndouble " + re.escape(name) + r"\s*\(", src)
    assert m, name
    start = m.start() + 1
    end = src.index("\n}\n", start) + 3
    body = src[start:end]
    # 1. state after i_ali
    decl = re.search(r"int i_ali\[kmax\],\s*n_cut;", body)
    assert decl
    body = (body[:decl.end()] + "\n    StepMemo memo_; bool xt_stale_ = false; std::vector<StepLog> log_; int logmax_ = 0;"
            + body[decl.end():])
    # 2. fragment step: first do_rotation in the body
    fr = re.search(r"do_rotation\(xtm, xt, Lali, t, u\);", body)
    assert fr
    body = (body[:fr.end()] + "\n            xt_stale_ = false; log_.push_back(StepLog{nullptr, L_frag, i}); if (L_frag > logmax_) logmax_ = L_frag;"
            + body[fr.end():])
    # 3. extension loop
    a = body.index("//try to extend the alignment iteratively")
    b = body.index("} //for iteration", a) + len("} //for iteration")
    seg = body[a:b]
    ns = nospace(seg)
    for need in ["Kabsch(r1,r2,n_cut,1,&rmsd,t,u);do_rotation(xtm,xt,Lali,t,u);n_cut=score_fun8",
                 "if(n_cut==ka){for(k=0;k<n_cut;k++){if(i_ali[k]!=k_ali[k])break;}if(k==n_cut)break;}",
                 "for(intit=0;it<n_it;it++)", "d=local_d0_search+1;"]:
        assert need in ns, (name, need)
    sc = re.search(r"n_cut\s*=\s*(score_fun8\w*\(.*?\));", seg, re.S)
    call = re.sub(r"\s+", " ", sc.group(1)).replace("i_ali", "k_ali")
    # the segment starts after "d = local_d0_search + 1;"? no: d is set inside it; take from the comment
    body = body[:a] + EXT.replace("@SCORE@", call) + body[b:]
    # the original "d = local_d0_search + 1;" sits between the comment and the loop and is now duplicated
    # inside EXT only if it was inside seg: it was (seg starts at the comment), so nothing to remove.
    # 4. return
    r = body.rindex("return score_max;")
    body = (body[:r] + "steplog_replay(log_, logmax_, r1, r2, xtm, ytm);\n    if (xt_stale_) do_rotation(xtm, xt, Lali, t, u);\n    "
            + body[r:])
    return src[:start] + body + src[end:]

first = re.search(r"\ndouble TMscore8_search\s*\(", src).start() + 1
src = src[:first] + MEMO.lstrip("\n") + src[first:]
src = patch_fn(src, "TMscore8_search")
src = patch_fn(src, "TMscore8_search_standard")
open(path, "w").write(src)
print("patched", path)
