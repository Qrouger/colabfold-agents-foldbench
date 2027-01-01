"""foldbench_eval.py makes each distinct comparison once, then FoldBench's own evaluate.py reads it."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent

# A stand-in FoldBench, shaped like 4273f68: evaluate.py calls eval_by_ost once per task with one row per interface and sample;
# ost_evaluation skips a detail file that exists and otherwise "runs OpenStructure" (counted in runs.txt).
OST = '''
import os, json, threading
log_lock = threading.Lock()
def get_structure_value(*a):
    return (None,) * 8
def ost_evaluation(args):
    row, truth, detail, mode = args
    out = f'{detail}/{row["pdb_id"]}_{row["seed"]}_{row["sample"]}_{mode}_ost.json'
    if os.path.exists(out):
        return "exist"
    if os.environ.get("NO_OUTPUT") == row["pdb_id"]:      # (OpenStructure failed: no file, so evaluate.py tries it again)
        return None
    # Parallel workers can otherwise overwrite a log entry on Windows.
    with log_lock, open(os.path.join(os.path.dirname(detail), "runs.txt"), "a") as f:
        f.write(os.path.basename(out) + "\\n")
    json.dump({"made": True}, open(out, "w"))
def eval_by_ost(target_df, target_type, evaluation_dir, ground_truth_dir, max_workers=64):
    with open(os.path.join(evaluation_dir, "workers.txt"), "a") as f:
        f.write(f"{max_workers}\\n")
    detail = os.path.join(evaluation_dir, "detail")
    os.makedirs(detail, exist_ok=True)
    mode = "ligand" if target_type == "interface_protein_ligand" else "structure"
    for _, row in target_df.iterrows():
        ost_evaluation((row, ground_truth_dir, detail, mode))
'''
EVALUATE = '''
import argparse, os, pandas as pd
from evaluation import eval_by_dockqv2, eval_by_ost
ap = argparse.ArgumentParser()
for k in ("--targets_dir", "--evaluation_dir", "--algorithm_name", "--ground_truth_dir"):
    ap.add_argument(k)
ap.add_argument("--targets", nargs="+")
a = ap.parse_args()
ev = os.path.join(a.evaluation_dir, a.algorithm_name)
refs = pd.read_csv(f"{ev}/prediction_reference.csv")
for t in a.targets:
    df = pd.merge(pd.read_csv(f"{a.targets_dir}/{t}.csv"), refs, on="pdb_id", how="left")
    eval_by_ost(df, t, ev, a.ground_truth_dir)
    if t == "interface_protein_dna":
        eval_by_dockqv2(df, t, ev, a.ground_truth_dir)
'''


class ComparisonsFirstTests(unittest.TestCase):
    def test_each_comparison_runs_once_and_evaluate_reuses_it(self):
        try:
            import pandas  # noqa: F401
        except ImportError:
            self.skipTest("needs pandas, as FoldBench does")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fb = root / "fb"
            (fb / "evaluation").mkdir(parents=True)
            (fb / "evaluation" / "__init__.py").write_text(
                "from .eval_by_ost import eval_by_ost\nfrom .eval_by_dockqv2 import eval_by_dockqv2\n")
            (fb / "evaluation" / "eval_by_ost.py").write_text(OST)
            (fb / "evaluation" / "eval_by_dockqv2.py").write_text("def eval_by_dockqv2(*a, **k):\n    pass\n")
            (fb / "evaluate.py").write_text(EVALUATE)
            ev = root / "eval"
            (ev / "run").mkdir(parents=True)
            pred = root / "p.cif"
            pred.write_text("x")
            (ev / "run" / "prediction_reference.csv").write_text(
                "pdb_id,seed,sample,ranking_score,prediction_path\n"
                + "".join(f"{p},1,{s},0.5,{pred}\n" for p in ("A", "B") for s in (0, 1)))
            tdir = root / "targets"
            tdir.mkdir()
            # (A has two interfaces in one task and is in a second task too; B is a ligand target)
            (tdir / "interface_protein_protein.csv").write_text("pdb_id,interface_chain_id_1,interface_chain_id_2\nA,X,Y\nA,X,Z\n")
            (tdir / "interface_protein_dna.csv").write_text("pdb_id,interface_chain_id_1,interface_chain_id_2\nA,X,D\n")
            (tdir / "interface_protein_ligand.csv").write_text("pdb_id,interface_chain_id_1,interface_chain_id_2\nB,X,L\n")
            cmd = [sys.executable, str(HERE / "foldbench_eval.py"), "--targets_dir", str(tdir), "--evaluation_dir", str(ev),
                   "--algorithm_name", "run", "--ground_truth_dir", str(root), "--targets",
                   "interface_protein_protein", "interface_protein_dna", "interface_protein_ligand"]
            for first, expect in (("1", "comparisons made first: 4 of 4"), ("0", None)):
                for f in (ev / "run" / "detail").glob("*") if (ev / "run" / "detail").exists() else []:
                    f.unlink()
                (ev / "run" / "runs.txt").unlink(missing_ok=True)
                r = subprocess.run(cmd, cwd=fb, capture_output=True, text=True,
                                   env={**os.environ, "FOLDBENCH_COMPARISONS_FIRST": first, "FOLDBENCH_WORKERS": "4"})
                self.assertEqual(r.returncode, 0, r.stderr)
                made = sorted((ev / "run" / "runs.txt").read_text().split())
                self.assertEqual(sorted(p.name for p in (ev / "run" / "detail").glob("*.json")), sorted(set(made)))
                if expect:
                    self.assertIn(expect, r.stdout)
                    self.assertEqual(made, sorted(set(made)))      # (each once)
                    self.assertEqual(len(made), 4)
                else:
                    self.assertEqual(len(made), 4)                 # (the stand-in's own loop is serial, so it repeats none either)
                # (evaluate.py's own pass, which retries what has no output, runs under the same cap as the first pass)
                self.assertEqual(set((ev / "run" / "workers.txt").read_text().split()), {"4"})
                (ev / "run" / "workers.txt").unlink()

            # A comparison that makes no file is counted as attempted, not made.
            for f in (ev / "run" / "detail").glob("*"):
                f.unlink()
            r = subprocess.run(cmd, cwd=fb, capture_output=True, text=True,
                               env={**os.environ, "FOLDBENCH_WORKERS": "2", "NO_OUTPUT": "B"})
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("comparisons made first: 2 of 4 (0 made before, 4 attempted, 2 without output", r.stdout)
            self.assertEqual(set((ev / "run" / "workers.txt").read_text().split()), {"2"})


if __name__ == "__main__":
    unittest.main()
