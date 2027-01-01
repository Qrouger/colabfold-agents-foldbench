#!/bin/bash
# build.sh [OUT]: builds libfastmm.so (default: scorer/fastmm/libfastmm.so), the TM-score that OpenStructure 2.8.0's
# compare-structures computes (bindings.WrappedMMAlign), from OpenStructure 2.8.0's own wrap_tmalign.cc and USalign/ sources,
# with the chained step memo (memo2_patch.py). score.py uses it when it exists; FOLDBENCH_FASTMM=0 turns it off.
# Needs git and g++ (C++17). The sources are fetched at the commit of the 2.8.0 release and checked against their sha256.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-$here/../scorer/fastmm/libfastmm.so}
commit=ed9b822890afbcf898b3d3c485ac96e7350df8bd      # openstructure 2.8.0
work=$(mktemp -d); trap 'rm -rf "$work"' EXIT
git -C "$work" init -q ost
git -C "$work/ost" remote add origin https://github.com/xrobin/openstructure
git -C "$work/ost" sparse-checkout set modules/bindings/src
git -C "$work/ost" fetch -q --depth 1 --filter=blob:none origin "$commit"
git -C "$work/ost" checkout -q FETCH_HEAD
src=$work/ost/modules/bindings/src
(cd "$src" && sha256sum -c --quiet) <<'SUMS'
d28fa52576e06e6a9e1514d9dc70a53d808a4979ad745d73b5e39f20839301c6  wrap_tmalign.cc
9738de91863a233f08a4ae062a3a67fe0f8cbf853a207627944490a5445492c5  USalign/TMalign.h
0892f7b9a645da402cd27e9241c94b19adc940c48477067ed8e2d37a41d5bd91  USalign/MMalign.h
SUMS
mkdir -p "$work/src"
cp -r "$src/USalign" "$src/wrap_tmalign.cc" "$work/src/"
python3 "$here/memo2_patch.py" "$work/src/USalign/TMalign.h"
(cd "$work" && bash "$here/mkcore.sh" src fastmm_core.cc)
mkdir -p "$(dirname "$out")"
# No FMA contraction and no fast-math: every floating-point operation is the one the source writes, in its order.
g++ -std=c++17 -O3 -march=x86-64-v3 -ffp-contract=off -fno-math-errno -fPIC -shared -static-libstdc++ -static-libgcc \
    -I"$work" -I"$here" -o "$out.tmp" "$here/fastmm_api.cc"
mv "$out.tmp" "$out"
echo "built $out"
