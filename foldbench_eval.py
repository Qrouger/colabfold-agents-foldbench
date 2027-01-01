"""FoldBench's evaluate.py with one correction: which DockQ belongs to an interface. Started by score.py, inside FoldBench's folder.

OpenStructure lists an interface as (reference chain, reference chain, model chain, model chain). FoldBench at 4273f68 looked for the two
reference chains among all four names and kept the last hit, so in a complex of several chains an interface could be given another one's
score. FoldBench corrected it on December 7, 2026 (commit 9eb9e9a1, its issue #21); this is that correction alone, so that the rest of
the evaluation stays what the older scores were made with. LOOKUP is written beside the tables, and compare.py and pool.py refuse to
set runs scored with and without it side by side. The optional interface screen uses the same lookup with a
separate marker and omits structure metrics that are not needed for DockQ."""
from decimal import Decimal, InvalidOperation
from functools import partial
import importlib
import json
import math
import os
import runpy
import sys

LOOKUP = "reference pair (FoldBench 9eb9e9a1)"
PENDING = "scoring in progress"
SCREEN = "dockq-screen-v1"
DOCKQ_TASKS = ("interface_protein_dna", "interface_protein_rna")


def interface_key(x):
    return (x["pdb_id"], x.get("interface_chain_id_1", x.get("native_chain_id_1", x.get("chain_id", ""))),
            x.get("interface_chain_id_2", x.get("native_chain_id_2", x.get("chain_id", ""))))


def _score_key(raw):
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return math.inf
    return -v if math.isfinite(v) else math.inf


def integer_id(row, field):
    # Keep the CSV number syntax and finite range, but check and convert the original
    # digits. Rounding through float can merge distinct IDs even before truncation.
    raw = row[field]
    try:
        value = Decimal(raw)
        if math.isfinite(float(raw)) and value == value.to_integral_value():
            return int(value)
    except (InvalidOperation, TypeError, ValueError):
        pass
    raise ValueError(f"{row['pdb_id']}: expected an integer {field}, got {raw!r}")


def sample_id(row):
    return integer_id(row, "seed"), integer_id(row, "sample")


def top_samples(rows):
    """Choose once per target, before any missing interface or metric can remove a sample."""
    best, rankings = {}, {}
    for r in rows:
        target = r["pdb_id"]
        seed, sample = sample_id(r)
        score = _score_key(r["ranking_score"])
        key = (target, seed, sample)
        if key in rankings and rankings[key] != score:
            raise ValueError(f"conflicting ranking_score for {key}")
        rankings[key] = score
        rank = score, seed, sample
        if target not in best or rank < best[target]:
            best[target] = rank
    unranked = sorted(t for t, rank in best.items() if rank[0] == math.inf)
    for t in unranked:
        del best[t]
    return {t: rank[1:] for t, rank in best.items()}, unranked


def top_rows(rows, best):
    for row in rows:
        if row["pdb_id"] in best and sample_id(row) == best[row["pdb_id"]]:
            yield row


def get_structure_value(output_path, native_chain_id_1, native_chain_id_2, *, screen=False):
    dockq = irmsd = lrmsd = None
    try:
        with open(output_path) as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"FileNotFoundError: {output_path}")
        return (None,) * 8
    for i, names in enumerate(data["dockq_interfaces"]):
        if set(names[:2]) == {native_chain_id_1, native_chain_id_2}:
            dockq, irmsd, lrmsd = data["dockq"][i], data["irmsd"][i], data["lrmsd"][i]
            break
    if screen:
        return dockq, irmsd, lrmsd, len(data["dockq"]), None, None, None, None
    return dockq, irmsd, lrmsd, len(data["dockq"]), data["lddt"], data["tm_score"], data["oligo_gdtts"], data["rmsd"]


def screen_command(command):
    """Only the structure command of FoldBench 4273f68. Leave the ligand command alone."""
    expected = ("ost compare-structures -m {model_file} -r {reference_file} -o {output_path} "
                "--fault-tolerant --min-pep-length 4 --min-nuc-length 4 --lddt --rigid-scores --tm-score --dockq")
    if not isinstance(command, str) or command.replace("\\\n", " ").split() != expected.split():
        sys.exit("unrecognized FoldBench OST_COMPARE_STRUCTURE for --screen")
    return command.replace("--lddt", "").replace("--rigid-scores", "").replace("--tm-score", "")


def comparisons_first(ost, workers, skip_ost=()):
    """Make every OpenStructure comparison evaluate.py will ask for, each once, before it runs.

    evaluate.py takes the target types one after another, each in its own pool, and submits a comparison for every interface of
    every sample: a complex with three interfaces runs the same comparison three times at once, into the same file, and each type
    waits for its slowest target before the next starts. Here evaluate.py runs first with a stand-in for eval_by_ost that only
    collects what it would be given (the same rows, so the same file names); each distinct comparison then runs once, the largest
    first, in one pool, through FoldBench's own ost_evaluation (the same command). evaluate.py itself then runs as before and finds
    them made: ost_evaluation skips a comparison whose file exists, as it does for a run scored before."""
    import concurrent.futures
    import evaluation      # (the package: its eval_by_ost and eval_by_dockqv2 are the functions evaluate.py imports)
    real = evaluation.eval_by_ost, evaluation.eval_by_dockqv2
    jobs = {}

    def collect(target_df, target_type, evaluation_dir, ground_truth_dir, max_workers=64):
        detail = os.path.join(evaluation_dir, "detail")
        os.makedirs(detail, exist_ok=True)
        mode = "ligand" if target_type == "interface_protein_ligand" else "structure"      # (eval_by_ost's own choice)
        for _, row in target_df.iterrows():
            out = f'{detail}/{row["pdb_id"]}_{row["seed"]}_{row["sample"]}_{mode}_ost.json'
            jobs.setdefault(out, (row, ground_truth_dir, detail, mode))

    evaluation.eval_by_ost, evaluation.eval_by_dockqv2 = capped(collect, workers, skip_ost), lambda *a, **k: None
    try:
        runpy.run_path("evaluate.py", run_name="__main__")
    finally:
        evaluation.eval_by_ost, evaluation.eval_by_dockqv2 = real

    def size(job):
        try:
            return os.path.getsize(job[0]["prediction_path"])
        except (OSError, TypeError, ValueError):
            return 0
    todo = sorted(((out, j) for out, j in jobs.items() if not os.path.exists(out)), key=lambda oj: size(oj[1]), reverse=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        for f in [pool.submit(ost.ost_evaluation, j) for _, j in todo]:
            try:
                f.result()
            except Exception:      # (evaluate.py meets the same input next and reports it its own way)
                pass
    made = sum(os.path.exists(out) for out, _ in todo)
    print(f"comparisons made first: {made} of {len(jobs)} ({len(jobs) - len(todo)} made before, {len(todo)} attempted, "
          f"{len(todo) - made} without output: evaluate.py tries those again)", flush=True)


def capped(fn, workers, skip=()):
    """FoldBench's eval_by_ost or eval_by_dockqv2 with FOLDBENCH_WORKERS (or one per CPU) as its pool size, in place of its own
    default of 64 or 32: a comparison the first pass could not make is tried again there, and every one of those at once."""
    def call(target_df, target_type, evaluation_dir, ground_truth_dir, max_workers=None):
        if target_type in skip:
            return
        return fn(target_df, target_type, evaluation_dir, ground_truth_dir, max_workers=workers)
    return call


if __name__ == "__main__":
    sys.path[0] = os.getcwd()
    ost = importlib.import_module("evaluation.eval_by_ost")      # (the module: the package names a function the same)
    if not callable(getattr(ost, "get_structure_value", None)):
        sys.exit("evaluation/eval_by_ost.py has no get_structure_value: not the FoldBench this kit was made for")
    screen = sys.argv[1:2] == ["--screen"]
    skip_ost = DOCKQ_TASKS if screen else ()
    if screen:
        sys.argv.pop(1)
        # A hand invocation must not leave reduced detail files in the full algorithm's cache.
        algorithms = [v for k, v in zip(sys.argv, sys.argv[1:]) if k == "--algorithm_name"]
        if algorithms != ["screen"] or any(s.startswith("--algorithm_name=") for s in sys.argv):
            sys.exit("--screen requires a separate --algorithm_name screen")
        ost.OST_COMPARE_STRUCTURE = screen_command(getattr(ost, "OST_COMPARE_STRUCTURE", None))
        ost.get_structure_value = partial(get_structure_value, screen=True)
    else:
        ost.get_structure_value = get_structure_value
    sys.argv = ["evaluate.py", *sys.argv[1:]]
    workers = int(os.environ.get("FOLDBENCH_WORKERS", "0")) or \
        (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    evaluation = sys.modules.get("evaluation")
    if callable(getattr(evaluation, "eval_by_ost", None)) and callable(getattr(evaluation, "eval_by_dockqv2", None)):
        if os.environ.get("FOLDBENCH_COMPARISONS_FIRST", "1") != "0" and callable(getattr(ost, "ost_evaluation", None)):
            comparisons_first(ost, workers, skip_ost)
        evaluation.eval_by_ost = capped(evaluation.eval_by_ost, workers, skip_ost)
        evaluation.eval_by_dockqv2 = capped(evaluation.eval_by_dockqv2, workers)
    elif screen:
        sys.exit("--screen requires FoldBench's eval_by_ost and eval_by_dockqv2")
    runpy.run_path("evaluate.py", run_name="__main__")
