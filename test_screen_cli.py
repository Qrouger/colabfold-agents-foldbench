"""Exercise score.py end to end using temporary, synthetic evaluator tables."""
import csv
from pathlib import Path
import subprocess
import tempfile
import unittest

if __package__:
    from . import test_score
    from .foldbench_eval import LOOKUP, PENDING
    from .test_comparisons_first import OST
    from .test_screen_eval import COMMAND
else:
    import test_score
    from foldbench_eval import LOOKUP, PENDING
    from test_comparisons_first import OST
    from test_screen_eval import COMMAND


PROTEIN, DNA, RNA = ("interface_protein_" + t for t in ("protein", "dna", "rna"))

# Follow evaluate.py's call order without pandas. As in FoldBench, v2 can omit
# a row entirely. The OST stand-in from test_comparisons_first caches details.
EVALUATE = '''
import argparse, csv
from pathlib import Path
from evaluation import eval_by_ost, eval_by_dockqv2
parser = argparse.ArgumentParser()
for flag in ("--targets_dir", "--evaluation_dir", "--algorithm_name", "--ground_truth_dir"):
    parser.add_argument(flag)
parser.add_argument("--targets", nargs="+")
a = parser.parse_args()
dest = Path(a.evaluation_dir) / a.algorithm_name
(dest / "raw").mkdir(exist_ok=True)
with (dest / "prediction_reference.csv").open() as f:
    refs = list(csv.DictReader(f))
class Rows(list):
    def iterrows(self):
        return enumerate(self)
for task in a.targets:
    with (Path(a.targets_dir) / (task + ".csv")).open() as f:
        data = Rows(dict(t, **r) for t in csv.DictReader(f) for r in refs if t["pdb_id"] == r["pdb_id"])
    eval_by_ost(data, task, dest, a.ground_truth_dir)
    if task in ("interface_protein_dna", "interface_protein_rna"):
        eval_by_dockqv2(data, task, dest, a.ground_truth_dir)
'''

TABLES = '''
import csv
from pathlib import Path
cached = eval_by_ost
def table(df, task, dest, suffix, full=False):
    with (dest / "raw" / (task + "_" + suffix + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[*df[0], "dockq_score", "lddt"])
        w.writeheader()
        for row in df:
            score = Path(row["prediction_path"]).read_text().strip()
            if score != "missing":
                w.writerow(dict(row, dockq_score=score, lddt=.8 if full else ""))
def eval_by_ost(df, task, dest, truth, max_workers):
    cached(df, task, dest, truth, max_workers)
    table(df, task, dest, "ost", "--lddt" in OST_COMPARE_STRUCTURE)
def eval_by_dockqv2(df, task, dest, truth, max_workers):
    table(df, task, dest, "dockqv2")
'''


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class ScreenCliTests(unittest.TestCase):
    def fixture(self, *tasks):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.run_dir, self.cmd, self.env = test_score.ScoreSafetyTests()._setup_fixture(root, "42")
        self.env.update(FOLDBENCH_WORKERS="1", FOLDBENCH_COMPARISONS_FIRST="1")
        self.screen = self.run_dir / "screen"
        self.marker = self.screen / "eval/lookup.txt"
        self.truth = root / "truth/T1.cif"
        self.truth.write_text("1.0")
        fb = root / "fb"
        (fb / "evaluation/__init__.py").write_text("from .eval_by_ost import eval_by_ost, eval_by_dockqv2\n")
        (fb / "evaluation/eval_by_ost.py").write_text(OST + f"\nOST_COMPARE_STRUCTURE = {COMMAND!r}\n" + TABLES)
        (fb / "evaluate.py").write_text(EVALUATE)
        (fb / "targets/monomer_protein.csv").write_text("pdb_id,chain_id\n")
        for task in tasks:
            (fb / "targets" / (task + ".csv")).write_text("pdb_id,interface_chain_id_1,interface_chain_id_2\nT1,A,B\n")
        pred = self.run_dir / "pred/T1"
        (pred / "T1_ranking_scores.csv").write_text("seed,sample,ranking_score\n" +
                                                    "".join(f"42,{s},{s}\n" for s in range(5)))
        for s in range(5):
            (pred / f"T1_sample{s}.cif").write_text("0.5")
        self.winner = pred / "T1_sample4.cif"

    def score(self, screen=True, fail=False):
        result = subprocess.run(self.cmd + (["--screen"] if screen else []), env=self.env, capture_output=True, text=True)
        logs = "".join(p.read_text() for p in self.run_dir.rglob("evaluate.log")) if result.returncode else ""
        self.assertEqual(result.returncode == 0, not fail, result.stdout + result.stderr + logs)
        if screen:
            label = self.marker.read_text().strip()
            if fail:
                self.assertEqual(label, PENDING)
            else:
                self.assertTrue(label.startswith("dockq-screen-v1"), label)

    def test_one_task_at_a_time(self):
        for task in (DNA, RNA, PROTEIN):
            with self.subTest(task=task):
                self.fixture(task)
                self.score()
                ev = self.screen / "eval/screen"
                suffix = "ost" if task == PROTEIN else "dockqv2"
                self.assertEqual([p.name for p in (ev / "raw").glob("*.csv")], [f"{task}_{suffix}.csv"])
                self.assertEqual(len(read(self.screen / "samples.csv")), 5)
                self.assertEqual(read(self.screen / "coverage.csv")[0]["scored"], "1")
                row, = read(self.screen / "screen.csv")
                self.assertEqual((row["task"], row["ranked_scored"], row["all_scored"]), (task, "1", "5"))
                self.assertFalse((self.run_dir / "eval").exists())
                self.assertFalse((self.run_dir / "summary.csv").exists())

    def test_full_screen_full(self):
        self.fixture(PROTEIN, DNA, RNA)
        self.score(screen=False)
        full = self.run_dir / "eval/run"
        expected = {p: p.read_bytes() for p in self.run_dir.rglob("*") if p.is_file()}
        self.score()
        self.assertTrue(all(p.read_bytes() == data for p, data in expected.items()))
        self.assertEqual((self.run_dir / "coverage.csv").read_bytes(), (self.screen / "coverage.csv").read_bytes())
        self.assertEqual(len(read(self.screen / "samples.csv")), 15)
        second = self.screen / "eval/screen"
        self.assertEqual(len(list((second / "detail").glob("*.json"))), 5)
        self.assertEqual(read(second / "raw" / (PROTEIN + "_ost.csv"))[0]["lddt"], "")
        self.score(screen=False)
        self.assertEqual((self.run_dir / "eval/lookup.txt").read_text().strip(), LOOKUP)
        self.assertEqual(len((full / "runs.txt").read_text().splitlines()), 5)
        self.assertEqual(read(full / "raw" / (PROTEIN + "_ost.csv"))[0]["lddt"], "0.8")

    def test_screen_first_cannot_prime_a_full_report(self):
        self.fixture(PROTEIN, DNA, RNA)
        self.score()
        private = {p: p.read_bytes() for p in self.screen.rglob("*") if p.is_file()}
        self.score(screen=False)
        self.assertTrue(all(p.read_bytes() == data for p, data in private.items()))
        full = self.run_dir / "eval/run"
        self.assertEqual(len((full / "runs.txt").read_text().splitlines()), 5)
        self.assertEqual(read(full / "raw" / (PROTEIN + "_ost.csv"))[0]["lddt"], "0.8")
        self.assertTrue((full / "raw" / (DNA + "_ost.csv")).exists())

    def test_monomer_only_is_rejected_and_mixed_is_labeled(self):
        self.fixture()
        targets = self.run_dir.parent / "fb/targets"
        (targets / "monomer_dna.csv").write_text("pdb_id,chain_id\nT1,A\n")
        self.score(fail=True)
        (targets / (DNA + ".csv")).write_text("pdb_id,interface_chain_id_1,interface_chain_id_2\nT1,A,B\n")
        self.score()
        task, omitted = read(self.screen / "screen.csv")
        self.assertEqual((task["task"], omitted["unavailable"]), (DNA, "monomer lDDT"))
        self.assertEqual(omitted["ranked_scored"], "")

    def test_missing_winner_self_check_and_retry(self):
        self.fixture(DNA)
        self.winner.write_text("missing")
        self.truth.write_text("missing")
        self.score()
        row, = read(self.screen / "coverage.csv")
        self.assertEqual((row["scored"], row["unscorable"]), ("0", "1"))
        samples = read(self.screen / "samples.csv")
        self.assertEqual(len(samples), 5)
        top, = [r for r in samples if r["selected"] == "1"]
        self.assertEqual((top["sample"], top["status"], top["dockq_score"]), ("4", "missing", ""))
        raw = self.screen / "eval-self/screen/raw"
        self.assertTrue((raw / (DNA + "_dockqv2.csv")).exists())
        self.assertFalse((raw / (DNA + "_ost.csv")).exists())
        self.assertFalse((self.run_dir / "eval-self").exists())
        self.winner.unlink()
        self.score(fail=True)
        self.winner.write_text("0.6")
        self.score()
        row, = read(self.screen / "coverage.csv")
        self.assertEqual((row["scored"], row["unscorable"]), ("1", "0"))
        top, = [r for r in read(self.screen / "samples.csv") if r["selected"] == "1"]
        self.assertEqual((top["sample"], top["status"], top["dockq_score"]), ("4", "scored", "0.6"))


if __name__ == "__main__":
    unittest.main()
