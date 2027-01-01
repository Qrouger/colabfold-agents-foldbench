#!/bin/bash
# mkcore.sh SRC_DIR OUT: wrap_tmalign.cc (OST 2.8.0) with its OST includes replaced by ost_shim.hh,
# cut before the EntityView overloads (ExtractChainInfo onward), namespace closed.
src=$1; out=$2
n=$(grep -n '^void ExtractChainInfo' $src/wrap_tmalign.cc | cut -d: -f1)
{ echo '#include "ost_shim.hh"'
  head -n $((n-1)) $src/wrap_tmalign.cc | grep -v '#include <ost/' | sed 's|#include "USalign/|#include "'$src'/USalign/|'
  echo '}} // ns'; } > $out
