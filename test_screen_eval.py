"""Exercise the kit wrapper against synthetic FoldBench calls, with no scoring dependencies."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import foldbench_eval as fb
    from .test_comparisons_first import OST
else:
    import foldbench_eval as fb
    from test_comparisons_first import OST


COMMAND = r"""
    ost compare-structures \
        -m {model_file} -r {reference_file} -o {output_path} \
        --fault-tolerant --min-pep-length 4 --min-nuc-length 4 \
        --lddt --rigid-scores --tm-score --dockq \
"""
EVALUATE = '''
import importlib, json, sys
from pathlib import Path
from evaluation import eval_by_ost, eval_by_dockqv2
ost = importlib.import_module("evaluation.eval_by_ost")
if sys.argv[1:3] == ["--algorithm_name", "screen"]:
    del sys.argv[1:3]
ev = Path(sys.argv[1])
(ev / "command").write_text(ost.OST_COMPARE_STRUCTURE)
(ev / "read").write_text(json.dumps(ost.get_structure_value("pair.json", "B", "A")))

class Rows:
    def iterrows(self):
        yield 0, dict(pdb_id=task, seed=1, sample=0, prediction_path="pair.json")

for task in sys.argv[2:]:
    eval_by_ost(Rows(), task, ev, "truth")
    if task in ("interface_protein_dna", "interface_protein_rna"):
        eval_by_dockqv2(Rows(), task, ev, "truth")
'''
V2 = '''
def eval_by_dockqv2(df, task, ev, truth, max_workers):
    with (ev / "v2").open("a") as f:
        print(task, max_workers, file=f)
'''


class ScreenEvaluatorTests(unittest.TestCase):
    def test_template_guard(self):
        expected = [flag for flag in COMMAND.split() if flag not in ("--lddt", "--rigid-scores", "--tm-score")]
        self.assertEqual(fb.screen_command(COMMAND).split(), expected)
        for other in (None, COMMAND.replace("--dockq", ""), COMMAND.replace("--min-pep-length 4", "--min-pep-length 1")):
            with self.assertRaisesRegex(SystemExit, "OST_COMPARE_STRUCTURE"):
                fb.screen_command(other)

    def test_screen_and_full_lookup(self):
        # The second match is on model chains only. Neither reader should take it.
        pair = dict(dockq_interfaces=[["A", "B", "X", "Y"], ["C", "D", "A", "B"]], dockq=[.4, .9], irmsd=[1, 2], lrmsd=[3, 4])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pair.json"
            path.write_text(json.dumps(pair))
            self.assertEqual(fb.get_structure_value(path, "B", "A", screen=True), (.4, 1, 3, 2, None, None, None, None))
            self.assertEqual(fb.get_structure_value(path, "X", "Y", screen=True), (None, None, None, 2, None, None, None, None))
            with self.assertRaises(KeyError):
                fb.get_structure_value(path, "A", "B")
            path.unlink()
            with contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(fb.get_structure_value(path, "B", "A", screen=True), (None,) * 8)
            self.assertIn("FileNotFoundError", output.getvalue())

    def test_both_passes_including_self_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "evaluation"
            package.mkdir()
            (package / "__init__.py").write_text(
                "from .eval_by_ost import eval_by_ost\nfrom .eval_by_dockqv2 import eval_by_dockqv2\n")
            (package / "eval_by_ost.py").write_text(OST + f"\nOST_COMPARE_STRUCTURE = {COMMAND!r}\n")
            (package / "eval_by_dockqv2.py").write_text(V2)
            (root / "evaluate.py").write_text(EVALUATE)
            (root / "pair.json").write_text(json.dumps(dict(dockq_interfaces=[["A", "B"]], dockq=[.4], irmsd=[1],
                                                           lrmsd=[3], lddt=.8, tm_score=.7, oligo_gdtts=.6, rmsd=2)))

            def run(label, tasks, screen, first):
                dest = root / label
                dest.mkdir()
                options = ["--screen", "--algorithm_name", "screen"] if screen else []
                result = subprocess.run([sys.executable, fb.__file__, *options, str(dest), *tasks],
                                        cwd=root, capture_output=True, text=True,
                                        env={**os.environ, "FOLDBENCH_WORKERS": "2", "FOLDBENCH_COMPARISONS_FIRST": first})
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual("comparisons made first" in result.stdout, first == "1")
                flags = (dest / "command").read_text().split()
                self.assertEqual(flags, fb.screen_command(COMMAND).split() if screen else COMMAND.split())
                metrics = json.loads((dest / "read").read_text())
                self.assertEqual(metrics, [.4, 1, 3, 1] + ([None] * 4 if screen else [.8, .7, .6, 2]))
                calls = [t for t in tasks if not screen or t not in fb.DOCKQ_TASKS]
                expected = [f"{t}_1_0_{'ligand' if t.endswith('ligand') else 'structure'}_ost.json" for t in calls]
                self.assertCountEqual([p.name for p in (dest / "detail").glob("*.json")], expected)
                workers = dest / "workers.txt"
                self.assertEqual(workers.read_text().split() if workers.exists() else [], ["2"] * len(calls))
                self.assertEqual((dest / "v2").read_text().splitlines(), [t + " 2" for t in tasks if t in fb.DOCKQ_TASKS])

            mixed = ["interface_protein_protein", *fb.DOCKQ_TASKS, "interface_protein_ligand"]
            wrong = subprocess.run([sys.executable, fb.__file__, "--screen", "--algorithm_name", "run"],
                                   cwd=root, capture_output=True, text=True)
            self.assertNotEqual(wrong.returncode, 0)
            self.assertIn("--algorithm_name screen", wrong.stderr)
            for first in ("0", "1"):
                run("screen" + first, mixed, True, first)
                run("self" + first, fb.DOCKQ_TASKS, True, first)
                run("full" + first, mixed, False, first)


if __name__ == "__main__":
    unittest.main()
