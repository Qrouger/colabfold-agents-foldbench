#!/usr/bin/env python3
"""Backbone bond lengths of predicted structures: a check DockQ does not make.

    python3 bonds.py runs/base runs/arm [runs/more.tgz ...] [--spread] [--csv=out.csv]

    python3 bonds.py --pool runs/base-s*.csv [--csv=base.csv]

For --pool, give one complete --csv report per seed from one arm, with distinct run names.
The name "pooled" is reserved for the result.
Pool individual bonds across seeds, including the variation between run means. Check target and seed coverage separately.

Without --pool, each argument is a run folder of run.py (or a .tgz of one, or any folder of .cif files). For the three backbone bonds it prints the mean
length, its standard deviation (SD) and how many are off by more than 0.15 A. Broken bonds are counted but left out of the mean and the SD,
so that one bad loop does not hide a small change of all the others. Count a named sample once, including when cf-af3 also writes
the winning sample under the target name. Exclude targets marked unsuccessful in run.py's status.csv. Skip score.py's evaluation copies in eval/post.

With --spread, also print the quartiles of each bond's length and their distance apart (IQR). A mean and an SD cannot tell a wider
bulk from a heavier tail, and the two want different explanations: noise added almost everywhere widens the quartiles and leaves
the broken count alone, while a failure that fires occasionally does the reverse. --spread needs the structures, so it is not
available with --pool, whose CSV reports carry only a mean and an SD.

Compare folds of the same targets, seeds and settings only. Low-precision arithmetic in the diffusion module can widen the SD while mean
DockQ stays level: rounding in the last, low-noise steps moves atoms by a few hundredths of an angstrom.
"""
import csv
import hashlib
import io
import math
import os
import posixpath
import re
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

IDEAL = {"C-N": 1.329, "N-CA": 1.458, "CA-C": 1.525}      # Engh and Huber
LIMIT = 0.15
# A histogram over the kept range, so --spread costs fixed memory however many bonds
# arrive. 6000 bins across +/-0.15 A is 0.00005 A a bin, far finer than the quartile
# differences worth reading, which run to thousandths.
BINS = 6000


def atoms(text):
    """{(chain, residue number, N/CA/C): xyz} of an mmCIF's polymer residues, the first model's."""
    lines, out, i = text.splitlines(), {}, 0
    while i < len(lines):
        if lines[i].strip() != "loop_" or i + 1 >= len(lines) or not lines[i + 1].strip().startswith("_atom_site."):
            i += 1
            continue
        i += 1
        names = []
        while i < len(lines) and lines[i].strip().startswith("_atom_site."):
            names.append(lines[i].strip()[11:])
            i += 1
        c = {k: names.index(k) for k in ("label_atom_id", "label_asym_id", "label_seq_id", "Cartn_x", "Cartn_y", "Cartn_z")}
        model_col = names.index("pdbx_PDB_model_num") if "pdbx_PDB_model_num" in names else None
        first_model = None
        while i < len(lines) and lines[i].startswith(("ATOM", "HETATM")):
            f = lines[i].split()
            i += 1
            if len(f) != len(names):
                continue
            if model_col is not None:
                model = f[model_col].strip("'\"")
                if model not in ("", ".", "?"):
                    if first_model is None:
                        first_model = model
                    elif model != first_model:
                        continue
            if f[c["label_atom_id"]] not in ("N", "CA", "C") or f[c["label_seq_id"]] in (".", "?"):
                continue
            key = f[c["label_asym_id"]], int(f[c["label_seq_id"]]), f[c["label_atom_id"]]
            out.setdefault(key, tuple(float(f[c[k]]) for k in ("Cartn_x", "Cartn_y", "Cartn_z")))
        break
    return out


def bonds(at):
    for (chain, res, name), x in at.items():
        for kind, start, end, step in (("C-N", "C", "N", 1), ("N-CA", "N", "CA", 0), ("CA-C", "CA", "C", 0)):
            y = at.get((chain, res + step, end)) if name == start else None
            if y is not None:
                yield kind, math.dist(x, y)


def _is_eval_cif(name):
    parts = [p for p in posixpath.normpath(name.replace("\\", "/")).split("/") if p not in ("", ".")]
    dirs = parts[:-1]
    return any(pair in (("eval", "post"), ("eval-self", "post"), ("eval-self", "crystal")) for pair in zip(dirs, dirs[1:]))


def files(path):
    if os.path.isdir(path):
        root = Path(path)
        if (root / "pred").is_dir():
            if (root / "status.csv").is_file():
                yield Path("status.csv"), (root / "status.csv").read_bytes()
            root /= "pred"
        for d, _, names in sorted(os.walk(root)):
            for n in sorted(names):
                if n.endswith(".cif") or n == "status.csv":
                    fn = Path(d, n)
                    rel = fn.relative_to(path)
                    if not _is_eval_cif(str(rel)):
                        yield rel, fn.read_bytes()
    else:
        with tarfile.open(path, "r|*") as t:
            for m in t:
                p = PurePosixPath(m.name)
                if m.isfile() and (p.name.endswith(".cif") or p.name == "status.csv") and not _is_eval_cif(m.name):
                    with t.extractfile(m) as f:
                        yield p, f.read()


# cpp/structure.h writes the output stem into both fields when rendering a
# winner again. Restrict normalization to that header and match the entire
# remaining file within one folder. Keep two equal samples with different IDs.
CF_HEADER = re.compile(rb"data_([^\r\n]+)\r?\n#\r?\n_entry\.id '\1'\r?\n#\r?\n")
SAMPLE = re.compile(rb"(?:_seed[0-9]+)?_sample[0-9]+$")


def unique_structures(path, failed):
    seen, sampled = set(), set()
    for p, data in files(path):
        where = p.parent
        if p.name == "status.csv":
            rows = csv.DictReader(io.StringIO(data.decode()))
            if not {"pdb_id", "exit"}.issubset(rows.fieldnames or []):
                continue  # Raw CIF folders may contain unrelated CSV files.
            for row in rows:
                if row["exit"] != "0":
                    failed.add(where / "pred" / row["pdb_id"])
            continue
        if where in failed:
            continue
        header = CF_HEADER.match(data)
        name = header[1] if header else None
        body = memoryview(data)[header.end():] if header else data
        key = where, name, hashlib.sha256(body).digest()
        if key in seen:
            continue
        seen.add(key)
        if name is not None:
            target = where, SAMPLE.sub(b"", name), key[2]
            if target == key:
                if target in sampled:
                    continue
            elif target not in sampled:
                sampled.add(target)
                if target in seen:
                    # The winner arrived first. It already accounts for one
                    # sample. Count any further matching samples as usual.
                    continue
        yield where, data


def measure(path, spread=False):
    def empty():
        return {k: [0, 0.0, 0.0, 0] for k in IDEAL}  # kept, sum, sum of squares, broken

    def empty_bins():
        return {k: [0] * BINS for k in IDEAL}

    # A tar stream may put status.csv last. Keep per-folder sums and defer
    # errors from partial files until we know which folds succeeded.
    failed, errors = set(), {}
    counts, parts = Counter(), defaultdict(empty)
    # Binned the same way as the sums, per folder, so a failed fold leaves the
    # quartiles exactly as it leaves the mean. A shared histogram would keep its
    # bonds while the sums dropped them, and the two columns of one row would
    # then describe different populations.
    hparts = defaultdict(empty_bins) if spread else None
    for where, data in unique_structures(path, failed):
        try:
            at = atoms(data.decode("utf-8", "replace"))
        except ValueError as exc:
            errors[where] = str(exc)
            continue
        counts[where] += 1
        total = parts[where]
        for kind, d in bonds(at):
            v, e = total[kind], d - IDEAL[kind]
            if not math.isfinite(d) or abs(e) > LIMIT:
                v[3] += 1
            else:
                v[0] += 1
                v[1] += e
                v[2] += e * e
                if hparts is not None:
                    hparts[where][kind][bin_of(e)] += 1
    for where, message in errors.items():
        if where not in failed:
            raise ValueError(f"{where}: {message}")
    count, total = 0, empty()
    hist = empty_bins() if spread else None
    for where, sums in parts.items():
        if where in failed:
            continue
        count += counts[where]
        for kind, values in sums.items():
            total[kind] = [a + b for a, b in zip(total[kind], values)]
        if hist is not None:
            for kind, counted in hparts[where].items():
                row = hist[kind]
                for i, c in enumerate(counted):
                    if c:
                        row[i] += c
    return summary(os.path.basename(path.rstrip("/")), count, total, hist)


def bin_of(e):
    """Index in [0, BINS) for a deviation in [-LIMIT, +LIMIT]."""
    i = int((e + LIMIT) / (2 * LIMIT) * BINS)
    return 0 if i < 0 else BINS - 1 if i >= BINS else i


def quantile(counts, n, p):
    """The p-quantile of the binned deviations, at the centre of the bin it lands in."""
    if n <= 0:
        return math.nan      # with nothing counted, "seen >= want" is true at the first bin
    want, seen = p * n, 0
    for i, c in enumerate(counts):
        seen += c
        if seen >= want:
            return (i + 0.5) / BINS * (2 * LIMIT) - LIMIT
    return math.nan


def summary(name, count, total, hist=None):
    rows = []
    for kind, (n, s, q, broken) in total.items():
        if not (n or broken):
            continue
        if n:
            mean = s / n
            var = q / n - mean * mean
            mean_len = IDEAL[kind] + mean
            sd = math.sqrt(0.0 if var < 0.0 else var)
        else:
            mean_len = math.nan
            sd = math.nan
        row = dict(run=name, structures=count, bond=kind, bonds=n + broken,
                   mean=mean_len, sd=sd, broken=broken / (n + broken))
        if hist is not None:
            base = IDEAL[kind]
            qs = [base + quantile(hist[kind], n, p) if n else math.nan for p in (0.25, 0.5, 0.75)]
            row.update(p25=qs[0], p50=qs[1], p75=qs[2], iqr=qs[2] - qs[0])
        rows.append(row)
    return rows


def pool(paths):
    total = {k: [0, 0.0, 0.0, 0] for k in IDEAL}
    runs = set()
    count = 0
    for path in paths:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        try:
            if len(rows) != len(IDEAL) or {r["bond"] for r in rows} != set(IDEAL):
                sys.exit(f"{path}: expected one row for each of the three backbone bonds")
            name = rows[0]["run"]
            structures = int(rows[0]["structures"])
            if not name or name == "pooled" or name in runs or structures <= 0:
                sys.exit(f"{path}: invalid or duplicate run {name!r}")
            runs.add(name)
            count += structures
            for r in rows:
                kind, size = r["bond"], int(r["bonds"])
                fraction = float(r["broken"])
                broken = round(size * fraction)
                if (r["run"] != name or int(r["structures"]) != structures or size <= 0
                        or not 0 <= fraction <= 1 or broken / size != fraction):
                    sys.exit(f"{path}: inconsistent counts for {kind}")
                # Recover the two sums in measure() from the population SD and
                # mean. All-broken rows contribute only to the broken count.
                v = total[kind]
                v[3] += broken
                n = size - broken
                mean, sd = float(r["mean"]) - IDEAL[kind], float(r["sd"])
                if not n and math.isnan(mean) and math.isnan(sd):
                    continue
                if not n or not (abs(mean) <= LIMIT + 1e-12 and 0 <= sd <= LIMIT + 1e-12):
                    sys.exit(f"{path}: invalid mean or SD for {kind}")
                v[0] += n
                v[1] += n * mean
                v[2] += n * (sd * sd + mean * mean)
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            sys.exit(f"{path}: invalid bond report ({exc})")
    return summary("pooled", count, total)


def main(argv):
    paths = [a for a in argv if not a.startswith("--")]
    out = next((a[6:] for a in argv if a.startswith("--csv=")), None)
    pooled = "--pool" in argv
    spread = "--spread" in argv
    known = ("--pool", "--spread")
    if not paths or any(a.startswith("--") and a not in known and not a.startswith("--csv=") for a in argv):
        sys.exit(__doc__)
    if pooled and spread:
        # The reports --pool reads carry a mean and an SD, from which no quantile follows.
        sys.exit("--spread needs the structures: run it on the run folders, not on --pool reports")
    rows = []
    head = f"{'run':32s} {'files':>6s} {'bond':5s} {'bonds':>8s} {'mean A':>8s} {'SD A':>8s} {'off by >0.15 A':>15s}"
    if spread:
        head += f" {'p25 A':>8s} {'p50 A':>8s} {'p75 A':>8s} {'IQR A':>8s}"
    print(head)
    if pooled and out and os.path.exists(out) and any(os.path.samefile(out, p) for p in paths):
        sys.exit("choose a different --csv output to preserve the input reports")
    reports = [("pooled", pool(paths))] if pooled else ((p, measure(p, spread)) for p in paths)
    for path, got in reports:
        if not got:
            sys.exit(f"{path}: no predicted backbone found")
        for r in got:
            line = f"{r['run'][:32]:32s} {r['structures']:6d} {r['bond']:5s} {r['bonds']:8d} {r['mean']:8.4f} {r['sd']:8.4f} {100 * r['broken']:14.3f}%"
            if spread:
                line += f" {r['p25']:8.4f} {r['p50']:8.4f} {r['p75']:8.4f} {r['iqr']:8.4f}"
            print(line, flush=True)
        rows += got
    if out:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1:])
