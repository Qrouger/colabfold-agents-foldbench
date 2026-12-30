"""Fold the FoldBench subset with one AF3-family model of colabfold-cuda.

    python3 run.py --data=data --subset=subset.txt --model=openbind0 --run=runs/mine-s60 --seeds=60 --binary=/path/to/cf-af3
           [--settings="--recycles=10 --samples=5 --steps=200"] [-- <more cf-af3 flags, such as --fp8 --approx>]

--settings: 10 recycles, 5 samples and 200 steps unless given, the preprint's settings for OpenBind-0. --settings=--defaults takes the
model's own. Environment variables reach cf-af3 as they are, and those that start with AF3_ or LF_ are written to run.json.
--seeds: these seeds alone; without it, the input's own five.

Writes <run>/pred/<pdb_id>/<pdb_id>.cif and its samples and JSONs, <run>/pred/<pdb_id>/fold.log, and <run>/status.csv (a row a target:
exit status, seconds, tokens). A run skips successful folds and retries the rest; a folder that holds another build or
other settings is refused. The status is "running" until the fold finishes,
"timeout" on timeout, "binary-changed" on a rebuild during a fold and "empty" for exit 0 without a non-empty .cif.
<run>/run.json records the settings, the binary's sha256, the checkout at the start of the run, and the GPU.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time


def _to_text(x):
    if x is None:
        return ""
    return x.decode(errors="replace") if isinstance(x, bytes) else x


def _sh(repo, *c):
    try:
        r = subprocess.run(c, capture_output=True, text=True, cwd=repo)
    except OSError:
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _gpu(repo):
    import ctypes
    import uuid

    # CUDA ordinals need not match nvidia-smi indices. Use the UUID only
    # to look up the same memory total that existing runs record.
    try:
        driver = ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        device = ctypes.c_int()
        if driver.cuInit(0) or driver.cuDeviceGet(ctypes.byref(device), 0):
            return None
        raw = ctypes.create_string_buffer(16)
        if hasattr(driver, "cuDeviceGetUuid_v2") and not driver.cuDeviceGetUuid_v2(raw, device):
            card = _sh(repo, "nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader",
                       "-i", "GPU-" + str(uuid.UUID(bytes=raw.raw)))
            if card:
                return card

        # A MIG instance has its own UUID and shares its parent's PCI address.
        name = ctypes.create_string_buffer(256)
        total = ctypes.c_size_t()
        if driver.cuDeviceGetName(name, len(name), device):
            return None
        if driver.cuDeviceTotalMem_v2(ctypes.pointer(total), device):
            return None
    except (OSError, AttributeError):
        return None
    return f"{name.value.decode(errors='replace')}, {total.value // (1024 * 1024)} MiB"


def has_output(out):
    return os.path.isfile(out) and os.path.getsize(out) > 0


def clear_stale_outputs(out_dir, pdb_id):
    # Only the generated sample patterns are globs. A run such as run[1] must never match run1.
    out_dir = glob.escape(os.fspath(out_dir))
    pdb_id = glob.escape(pdb_id)
    patterns = (
        f"{pdb_id}.cif",
        f"{pdb_id}_ranking_scores.csv",
        f"{pdb_id}_sample*.cif",
        f"{pdb_id}_seed*_sample*.cif",
        f"{pdb_id}_confidences.json",
        f"{pdb_id}_summary_confidences.json",
        f"{pdb_id}_*_confidences.json",
        f"{pdb_id}_*_summary_confidences.json",
    )
    for pat in patterns:
        for path in glob.glob(os.path.join(out_dir, pat)):
            if os.path.isfile(path):
                os.remove(path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--subset", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--binary", required=True, help="the cf-af3 to test")
    ap.add_argument("--settings", default="--recycles=10 --samples=5 --steps=200")
    ap.add_argument("--seeds", default="", help="these seeds alone (comma-separated), not the input's five")
    ap.add_argument("--timeout", type=int, default=7200, help="seconds a target may take")
    args, extra = ap.parse_known_args(argv)
    extra = [a for a in extra if a != "--"]

    binary = os.path.abspath(args.binary)
    repo = os.path.dirname(binary)
    os.makedirs(os.path.join(args.run, "pred"), exist_ok=True)
    with open(binary, "rb") as f:
        original = os.fstat(f.fileno())
        sha = hashlib.sha256(f.read()).hexdigest()

    # Check the file we hashed without reading the whole binary per target.
    def version(st):
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    def check_binary(target=None):
        try:
            if version(os.stat(binary)) == version(original):
                return
        except OSError:
            pass
        if target is not None:
            record(target, "binary-changed", "")
        sys.exit(f"{binary}: binary changed during the run")

    check_binary()
    git_status = _sh(repo, "git", "status", "--porcelain", "--untracked-files=no")
    run_meta = {
        "model": args.model,
        "binary": os.path.basename(binary),      # (names alone, no folders: people post this file)
        "binary_sha256": sha,
        "commit": _sh(repo, "git", "rev-parse", "HEAD"),
        "dirty": None if git_status is None else bool(git_status),
        "gpu": _gpu(repo),
        "seeds": args.seeds or "the input's",
        "settings": args.settings,
        "extra": extra,
        "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith(("AF3_", "LF_"))},
        "subset": os.path.basename(args.subset),
    }
    with open(args.subset) as f:
        targets = list(dict.fromkeys(f.read().split()))
    if not targets:
        sys.exit(f"{args.subset}: no targets in it")
    with open(os.path.join(args.data, "manifest.csv"), newline="") as f:
        tokens = {r["pdb_id"]: int(r.get("model_tokens") or r["tokens"]) for r in csv.DictReader(f)}
    missing = set(targets) - tokens.keys()
    if missing:
        sys.exit(f"{args.subset}: targets absent from manifest.csv: {sorted(missing)[:4]}")
    old = {}
    run_json = os.path.join(args.run, "run.json")
    run_meta["targets"] = targets
    if os.path.exists(run_json):      # (a run folder holds one build, one setting: a second one would pass for the first)
        with open(run_json, encoding="utf-8") as f:
            old = json.load(f)
        changed = [k for k in ("model", "binary_sha256", "gpu", "seeds", "settings", "extra", "env") if old.get(k) != run_meta[k]]
        if changed:
            sys.exit(f"{args.run} holds another run (different " + ", ".join(changed) + "): give this one its own --run folder")
        # The same binary can outlive its checkout. A retry or extension still belongs to the original run.
        run_meta["commit"] = old.get("commit")
        run_meta["dirty"] = old.get("dirty")
        run_meta["targets"] = list(dict.fromkeys(old.get("targets", []) + targets))      # (the smoke list first, then all)
    status_path = os.path.join(args.run, "status.csv")
    if os.path.exists(status_path):
        with open(status_path, newline="") as f:
            status = {r["pdb_id"]: r for r in csv.DictReader(f)}
    else:
        status = {}
    def folded_ok(t):
        out = os.path.join(args.run, "pred", t, f"{t}.cif")
        return has_output(out) and (t not in status or str(status[t]["exit"]) == "0")

    # A no-op must not relabel existing predictions with a later checkout.
    if old.get("targets") == run_meta["targets"] and all(folded_ok(t) for t in targets):
        print(f"{len(targets)} of {len(targets)} targets folded")
        sys.exit(0)

    # A previous score may cover a smaller list or an earlier attempt.
    # Mark it pending before exposing any new requests or changing a fold.
    ev = os.path.join(args.run, "eval")
    # Both comparison tools reject an empty marker. Keep run.py standalone.
    if os.path.isdir(ev):
        lookup = os.path.join(ev, "lookup.txt")
        with open(lookup + ".part", "w"):
            pass
        os.replace(lookup + ".part", lookup)
    with open(run_json + ".part", "w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=1)
    os.replace(run_json + ".part", run_json)

    def record(pdb_id, code, seconds):
        status[pdb_id] = {"pdb_id": pdb_id, "exit": code, "seconds": seconds, "tokens": tokens[pdb_id]}
        target_set = set(targets)
        with open(status_path + ".part", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["pdb_id", "exit", "seconds", "tokens"])
            w.writeheader()
            w.writerows(status[t] for t in dict.fromkeys(targets) if t in status)
            w.writerows(r for t, r in status.items() if t not in target_set)
        os.replace(status_path + ".part", status_path)

    for n, pdb_id in enumerate(targets, 1):
        out_dir = os.path.join(args.run, "pred", pdb_id)
        out = os.path.join(out_dir, f"{pdb_id}.cif")
        if folded_ok(pdb_id):
            continue
        check_binary()
        os.makedirs(out_dir, exist_ok=True)
        # A fold can write outputs before failing. None may stand in for the next attempt.
        record(pdb_id, "running", "")
        clear_stale_outputs(out_dir, pdb_id)
        cmd = [binary, f"--model={args.model}", f"--job={os.path.join(args.data, 'inputs', pdb_id + '.json')}",
               *shlex.split(args.settings), f"--out={out}"] + ([f"--seeds={args.seeds}"] if args.seeds else []) + extra
        t0 = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            code, log = r.returncode, r.stdout + r.stderr
        except subprocess.TimeoutExpired as e:
            code, log = "timeout", _to_text(e.stdout) + _to_text(e.stderr)
        secs = time.time() - t0
        with open(os.path.join(out_dir, "fold.log"), "w", encoding="utf-8") as f:
            f.write(" ".join(cmd) + "\n\n" + log)
        check_binary(pdb_id)
        if code == 0 and not has_output(out):
            code = "empty"
        last = log.strip().splitlines()[-1] if log.strip() else ""
        print(f"[{n}/{len(targets)}] {pdb_id} ({tokens[pdb_id]} tokens): exit {code} in {secs:.0f} s"
              + ("" if code == 0 else f"  {last[:200]}"), flush=True)
        record(pdb_id, code, f"{secs:.1f}")
    done = sum(1 for t in targets if folded_ok(t))
    print(f"{done} of {len(targets)} targets folded")
    sys.exit(0 if done == len(targets) else 1)


if __name__ == "__main__":
    main()
