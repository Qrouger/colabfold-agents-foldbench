"""Swap OpenStructure's bindings.WrappedMMAlign (US-align, OST 2.8.0) for the same code built as libfastmm.so.

ExtractChainInfo below is wrap_tmalign.cc's, line for line. FASTMM_CHECK=1 runs both and logs any difference to
FASTMM_LOG; it then returns the built-in result."""
import ctypes, os, struct, sys

_lib = None
_orig = None


class _Res:
    pass


def _real(x):
    """OpenStructure's Real is a 32-bit float: its result structs round US-align's doubles to it."""
    return struct.unpack("f", struct.pack("f", x))[0]


def _extract(chain):
    pos, olcs, rna = [], [], False
    for r in chain.residues:
        olc = r.one_letter_code
        if olc == '?':
            continue
        if r.IsPeptideLinking():
            ca = r.FindAtom("CA")
            if not ca.IsValid():
                continue
            if rna:
                raise RuntimeError("fastmm: peptide and RNA residues in chain " + chain.GetName())
            olcs.append(olc)
            p = ca.GetPos()
            pos.append((p[0], p[1], p[2]))
        elif r.IsNucleotideLinking():
            c3 = r.FindAtom("C3'")
            if not c3.IsValid():
                continue
            if not rna and pos:
                raise RuntimeError("fastmm: peptide and RNA residues in chain " + chain.GetName())
            rna = True
            olcs.append(olc.lower())
            p = c3.GetPos()
            pos.append((p[0], p[1], p[2]))
    return pos, "".join(olcs), rna


def _pack(ent):
    chains = list(ent.chains)
    lens, xyz, seq, rna, names = [], [], [], [], []
    for ch in chains:
        p, s, r = _extract(ch)
        lens.append(len(p))
        for q in p:
            xyz.extend(q)
        seq.append(s)
        rna.append(1 if r else 0)
        names.append(ch.GetName())
    n = len(chains)
    return (n, (ctypes.c_int * n)(*lens), (ctypes.c_double * len(xyz))(*xyz), "".join(seq).encode(),
            (ctypes.c_int * n)(*rna), "\n".join(names).encode()), names


def fast_mmalign(ent1, ent2, fast=False, mapping=None):
    if mapping:
        return _orig(ent1, ent2, fast, mapping)
    a, n1 = _pack(ent1)
    b, n2 = _pack(ent2)
    tm = (ctypes.c_double * 3)()
    alen = ctypes.c_int()
    assign = (ctypes.c_int * max(1, a[0]))()
    if a[0] == 0 or b[0] == 0 or _lib.fastmm(*a, *b, int(bool(fast)), tm, ctypes.byref(alen), assign) != 0:
        return _orig(ent1, ent2, fast) if not mapping else _orig(ent1, ent2, fast, mapping)
    r = _Res()
    r.tm_score, r.tm_score_swapped, r.rmsd = _real(tm[0]), _real(tm[1]), _real(tm[2])
    r.aligned_length = alen.value
    r.ent1_mapped_chains = [n1[i] for i in range(a[0]) if assign[i] >= 0]
    r.ent2_mapped_chains = [n2[assign[i]] for i in range(a[0]) if assign[i] >= 0]
    return r


def checked(ent1, ent2, fast=False, mapping=None):
    ref = _orig(ent1, ent2, fast, mapping) if mapping else _orig(ent1, ent2, fast)
    try:
        got = fast_mmalign(ent1, ent2, fast, mapping)
        same = (got.tm_score == ref.tm_score and got.tm_score_swapped == ref.tm_score_swapped
                and got.rmsd == ref.rmsd and got.aligned_length == ref.aligned_length
                and list(got.ent1_mapped_chains) == list(ref.ent1_mapped_chains)
                and list(got.ent2_mapped_chains) == list(ref.ent2_mapped_chains))
        line = "%s %r %r %s %s" % ("SAME" if same else "DIFF", ref.tm_score, got.tm_score,
                                  ",".join(ref.ent1_mapped_chains) + ":" + ",".join(ref.ent2_mapped_chains),
                                  ",".join(got.ent1_mapped_chains) + ":" + ",".join(got.ent2_mapped_chains))
    except Exception as e:
        line = "ERR %r %r" % (ref.tm_score, e)
    with open(os.environ.get("FASTMM_LOG", "/tmp/fastmm.log"), "a") as f:
        f.write(line + " " + " ".join(sys.argv[1:4]) + "\n")
    return ref


def install(bindings):
    global _lib, _orig
    _orig = bindings.WrappedMMAlign
    _lib = ctypes.CDLL(os.environ["FASTMM_LIB"])
    _lib.fastmm.restype = ctypes.c_int
    bindings.WrappedMMAlign = checked if os.environ.get("FASTMM_CHECK") == "1" else fast_mmalign
