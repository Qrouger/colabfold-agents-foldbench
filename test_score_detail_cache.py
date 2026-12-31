"""Regression test for score.py detail-cache invalidation when a sample is refolded."""
import csv
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCORE_PY = HERE / "score.py"
def _make_ost_python(bin_dir: Path) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    py = bin_dir / "python"
    py.write_text(f"#!/bin/sh\nexec {sys.executable!r} \"$@\"\n", encoding="utf-8")
    py.chmod(py.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return py


class ScoreDetailCacheTests(unittest.TestCase):
    def test_refold_invalidates_only_refolded_sample_detail_cache(self):
        if os.name == "nt":
            self.skipTest("POSIX sh wrapper required for --ost/python")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ost_dir = root / "ost" / "bin"
            _make_ost_python(ost_dir)

            stub = root / "stub"
            pkg = stub / "biotite" / "structure" / "io"
            pkg.mkdir(parents=True)
            for p in (stub / "biotite", stub / "biotite" / "structure", pkg):
                (p / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "pdbx.py").write_text(
                "class _Arr:\n"
                "    def __init__(self, vals): self._vals = list(vals)\n"
                "    def tolist(self): return list(self._vals)\n"
                "    def __len__(self): return len(self._vals)\n"
                "    def __eq__(self, other): return _Arr(x == other for x in self._vals)\n"
                "    def any(self): return any(self._vals)\n"
                "class CIFData:\n"
                "    def __init__(self, vals): self.vals = list(vals)\n"
                "class CIFColumn:\n"
                "    def __init__(self, data): self.data = data\n"
                "    def as_array(self): return _Arr(self.data.vals)\n"
                "    def __len__(self): return len(self.data.vals)\n"
                "class CIFCategory(dict): pass\n"
                "class CIFFile:\n"
                "    def __init__(self, txt):\n"
                "        self.txt = txt\n"
                "        self.block = {'atom_site': {\n"
                "            'group_PDB': CIFColumn(CIFData(['ATOM'])),\n"
                "            'label_entity_id': CIFColumn(CIFData(['1'])),\n"
                "            'label_comp_id': CIFColumn(CIFData(['ALA'])),\n"
                "        }}\n"
                "    @classmethod\n"
                "    def read(cls, p): return cls(open(p, encoding='utf-8').read())\n"
                "    def write(self, p): open(p, 'w', encoding='utf-8').write(self.txt)\n",
                encoding="utf-8",
            )

            fb = root / "fb"
            (fb / "evaluation").mkdir(parents=True)
            (fb / "targets").mkdir(parents=True)
            (fb / "evaluation" / "__init__.py").write_text("", encoding="utf-8")
            (fb / "evaluation" / "eval_by_ost.py").write_text(
                "def get_structure_value(*a, **k): return (None,) * 8\n",
                encoding="utf-8",
            )
            # Mimic FoldBench eval_by_ost.py caching: skip recompute if detail/{pdb}_{seed}_{sample}_structure_ost.json exists.
            (fb / "evaluate.py").write_text(
                "import argparse, csv, json, pathlib\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--evaluation_dir', required=True)\n"
                "ap.add_argument('--algorithm_name', required=True)\n"
                "args, _ = ap.parse_known_args()\n"
                "ev = pathlib.Path(args.evaluation_dir) / args.algorithm_name\n"
                "detail = ev / 'detail'\n"
                "raw = ev / 'raw'\n"
                "detail.mkdir(parents=True, exist_ok=True)\n"
                "raw.mkdir(parents=True, exist_ok=True)\n"
                "refs = list(csv.DictReader((ev / 'prediction_reference.csv').open()))\n"
                "out_rows = []\n"
                "for r in refs:\n"
                "    dpath = detail / f\"{r['pdb_id']}_{r['seed']}_{r['sample']}_structure_ost.json\"\n"
                "    if not dpath.exists():\n"
                "        score = float(pathlib.Path(r['prediction_path']).read_text().strip())\n"
                "        dpath.write_text(json.dumps({'dockq': score, 'runs': 1}))\n"
                "    cached = json.loads(dpath.read_text())\n"
                "    out_rows.append({'pdb_id': r['pdb_id'], 'interface_chain_id_1': 'A', 'interface_chain_id_2': 'B',\n"
                "                     'seed': r['seed'], 'sample': r['sample'], 'dockq_score': cached['dockq']})\n"
                "with (raw / 'interface_protein_protein_ost.csv').open('w', newline='') as f:\n"
                "    w = csv.DictWriter(f, fieldnames=['pdb_id','interface_chain_id_1','interface_chain_id_2','seed','sample','dockq_score'])\n"
                "    w.writeheader(); w.writerows(out_rows)\n",
                encoding="utf-8",
            )
            (fb / "task_score_summary.py").write_text(
                "import argparse, pathlib\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--output_path', required=True)\n"
                "args, _ = ap.parse_known_args()\n"
                "pathlib.Path(args.output_path).write_text('task,score\\ninterface_protein_protein,1.0\\n')\n",
                encoding="utf-8",
            )
            with (fb / "targets" / "interface_protein_protein.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["pdb_id", "interface_chain_id_1", "interface_chain_id_2"])
                w.writeheader()
                w.writerow({"pdb_id": "T1", "interface_chain_id_1": "A", "interface_chain_id_2": "B"})
                w.writerow({"pdb_id": "T2", "interface_chain_id_1": "A", "interface_chain_id_2": "B"})
            for task in ("interface_antibody_antigen", "interface_protein_ligand", "interface_protein_peptide",
                         "interface_protein_dna", "interface_protein_rna", "monomer_protein", "monomer_dna", "monomer_rna"):
                (fb / "targets" / f"{task}.csv").write_text("pdb_id,chain_id\n", encoding="utf-8")

            truth = root / "truth"
            truth.mkdir()
            run = root / "run"
            (run / "pred" / "T1").mkdir(parents=True)
            (run / "pred" / "T2").mkdir(parents=True)
            (run / "run.json").write_text(json.dumps({"targets": ["T1", "T2"], "seeds": "42"}), encoding="utf-8")
            (run / "pred" / "T1" / "T1_sample0.cif").write_text("0.90\n", encoding="utf-8")
            (run / "pred" / "T2" / "T2_sample0.cif").write_text("0.75\n", encoding="utf-8")
            for tid in ("T1", "T2"):
                with (run / "pred" / tid / f"{tid}_ranking_scores.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["seed", "sample", "ranking_score"])
                    w.writeheader()
                    w.writerow({"seed": "42", "sample": "0", "ranking_score": "0.9"})

            env = {**os.environ, "PYTHONPATH": str(stub)}
            cmd = [sys.executable, str(SCORE_PY), "--run", str(run), "--foldbench", str(fb),
                   "--truth", str(truth), "--ost", str(ost_dir)]

            r1 = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            # Also plant a DockQ v2 detail file AND pandas float-upcast detail files
            # (e.g. T1_42.0_0.0_structure_ost.json when a partial run leaves NaN in merge) for T1,
            # plus a sibling sample (T1_42.0_1.0_*) and T2 detail file that must stay cached.
            t1_dq = run / "eval" / "run" / "detail" / "T1_42_0_A_B__dockqv2.json"
            t1_dq.write_text("{}", encoding="utf-8")
            t1_flt_ost = run / "eval" / "run" / "detail" / "T1_42.0_0.0_structure_ost.json"
            t1_flt_ost.write_text(json.dumps({"dockq": 0.90}), encoding="utf-8")
            t1_flt_dq = run / "eval" / "run" / "detail" / "T1_42.0_0.0_A_B_interface_dockqv2.json"
            t1_flt_dq.write_text("{}", encoding="utf-8")
            t1_other_sample = run / "eval" / "run" / "detail" / "T1_42.0_1.0_structure_ost.json"
            t1_other_sample.write_text(json.dumps({"preserved": True}), encoding="utf-8")
            t2_detail = run / "eval" / "run" / "detail" / "T2_42_0_structure_ost.json"
            t2_detail.write_text(json.dumps({"dockq": 0.75, "preserved": True}), encoding="utf-8")

            # Refold ONLY T1 with a newer mtime -> T1's detail JSONs must be invalidated while T2's stays cached.
            time.sleep(0.05)
            t1_pred = run / "pred" / "T1" / "T1_sample0.cif"
            t1_pred.write_text("0.10\n", encoding="utf-8")
            os.utime(t1_pred, (time.time() + 5, time.time() + 5))

            r2 = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertFalse(t1_dq.exists(), "stale DockQ v2 detail cache for refolded T1 was not removed")
            self.assertFalse(t1_flt_ost.exists(), "stale float-upcast OST detail cache for refolded T1 was not removed")
            self.assertFalse(t1_flt_dq.exists(), "stale float-upcast DockQ v2 detail cache for refolded T1 was not removed")
            self.assertTrue(t1_other_sample.exists(), "sibling sample T1_42.0_1.0 detail cache was unexpectedly deleted")
            self.assertTrue(json.loads(t2_detail.read_text()).get("preserved"), "unchanged T2 detail cache was unexpectedly deleted")

            with (run / "eval" / "run" / "raw" / "interface_protein_protein_ost.csv").open() as f:
                scores = {row["pdb_id"]: float(row["dockq_score"]) for row in csv.DictReader(f)}
            self.assertAlmostEqual(scores["T1"], 0.10)
            self.assertAlmostEqual(scores["T2"], 0.75)

            # Restore one prediction with an older timestamp.
            t1_pred.write_text("0.80\n", encoding="utf-8")
            os.utime(t1_pred, (1, 1))
            r3 = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(r3.returncode, 0, r3.stdout + r3.stderr)
            with (run / "eval/run/raw/interface_protein_protein_ost.csv").open() as f:
                scores = {row["pdb_id"]: float(row["dockq_score"]) for row in csv.DictReader(f)}
            self.assertEqual(scores, {"T1": 0.80, "T2": 0.75})
            self.assertTrue(json.loads(t2_detail.read_text()).get("preserved"))

            # Upgrading a run without hashes preserves matching details.
            (run / "eval/post-sha256.json").unlink()
            r4 = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(r4.returncode, 0, r4.stdout + r4.stderr)
            self.assertTrue(json.loads(t2_detail.read_text()).get("preserved"))

            # A float-spelled detail next to a cache from this kit was written after the prediction it names: kept.
            cache = run / "eval/post-sha256.json"
            marker = "(kit) detail aliases checked"
            self.assertIs(json.loads(cache.read_text()).get(marker), True)
            alias = run / "eval/run/detail/T1_42.0_0.0_structure_ost.json"
            alias.write_text(json.dumps({"dockq": 0.80}), encoding="utf-8")
            r5 = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(r5.returncode, 0, r5.stdout + r5.stderr)
            self.assertTrue(alias.exists(), "a float-spelled detail verified by this kit was removed")
            # Upgrading from a kit that removed only the integer spelling on refold (402cf22, WARP's report): its cache can
            # vouch for a new prediction beside an old float-spelled detail. The first run drops those, and only those.
            alias.write_text(json.dumps({"dockq": 0.90}), encoding="utf-8")
            old = json.loads(cache.read_text())
            del old[marker]
            cache.write_text(json.dumps(old), encoding="utf-8")
            r6 = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertEqual(r6.returncode, 0, r6.stdout + r6.stderr)
            self.assertFalse(alias.exists(), "a float-spelled detail cached by an older kit survived the upgrade")
            self.assertTrue(json.loads(t2_detail.read_text()).get("preserved"), "an integer-spelled detail was removed")
            self.assertIs(json.loads(cache.read_text()).get(marker), True)
            t1_pred.unlink()
            failed = subprocess.run(cmd, env=env, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertEqual((run / "eval/lookup.txt").read_text().strip(), "scoring in progress")

    def test_out_of_range_dockq_not_counted_as_scored_in_coverage(self):
        if os.name == "nt":
            self.skipTest("POSIX sh wrapper required for --ost/python")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ost_dir = root / "ost" / "bin"
            _make_ost_python(ost_dir)
            stub = root / "stub"
            pkg = stub / "biotite" / "structure" / "io"
            pkg.mkdir(parents=True)
            for p in (stub / "biotite", stub / "biotite" / "structure", pkg):
                (p / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "pdbx.py").write_text(
                "class _Arr:\n"
                "    def __init__(self, vals): self._vals = list(vals)\n"
                "    def tolist(self): return list(self._vals)\n"
                "    def __len__(self): return len(self._vals)\n"
                "    def __eq__(self, other): return _Arr(x == other for x in self._vals)\n"
                "    def any(self): return any(self._vals)\n"
                "class CIFData:\n"
                "    def __init__(self, vals): self.vals = list(vals)\n"
                "class CIFColumn:\n"
                "    def __init__(self, data): self.data = data\n"
                "    def __len__(self): return len(self.data.vals)\n"
                "    def as_array(self): return _Arr(self.data.vals)\n"
                "class CIFCategory(dict): pass\n"
                "class _Block(dict):\n"
                "    def __init__(self, payload):\n"
                "        super().__init__()\n"
                "        self.payload = payload\n"
                "        self['atom_site'] = {\n"
                "            'group_PDB': CIFColumn(CIFData(['ATOM'])),\n"
                "            'label_entity_id': CIFColumn(CIFData(['1'])),\n"
                "            'label_comp_id': CIFColumn(CIFData(['ALA'])),\n"
                "        }\n"
                "class CIFFile:\n"
                "    def __init__(self, payload): self.block = _Block(payload)\n"
                "    @classmethod\n"
                "    def read(cls, path): return cls(open(path).read().strip())\n"
                "    def write(self, path):\n"
                "        with open(path, 'w') as f: f.write(self.block.payload)\n",
                encoding="utf-8",
            )
            fb = root / "FoldBench"
            (fb / "evaluation").mkdir(parents=True)
            (fb / "targets").mkdir(parents=True)
            (fb / "evaluation" / "__init__.py").write_text("", encoding="utf-8")
            (fb / "evaluation" / "eval_by_ost.py").write_text(
                "def get_structure_value(*a, **k): return (None,) * 8\n",
                encoding="utf-8",
            )
            (fb / "evaluate.py").write_text(
                "import argparse, csv, pathlib\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--targets_dir'); ap.add_argument('--evaluation_dir')\n"
                "ap.add_argument('--algorithm_name'); ap.add_argument('--ground_truth_dir')\n"
                "ap.add_argument('--targets', nargs='+')\n"
                "a = ap.parse_args()\n"
                "ev = pathlib.Path(a.evaluation_dir) / a.algorithm_name\n"
                "(ev / 'raw').mkdir(parents=True, exist_ok=True)\n"
                "refs = list(csv.DictReader((ev / 'prediction_reference.csv').open()))\n"
                "with (ev / 'raw' / 'interface_protein_protein_ost.csv').open('w', newline='') as f:\n"
                "    w = csv.DictWriter(f, fieldnames=['pdb_id','seed','sample','interface_chain_id_1','interface_chain_id_2','dockq_score'])\n"
                "    w.writeheader()\n"
                "    for r in refs:\n"
                "        val = pathlib.Path(r['prediction_path']).read_text().strip()\n"
                "        w.writerow({'pdb_id': r['pdb_id'], 'seed': r['seed'], 'sample': r['sample'],\n"
                "                    'interface_chain_id_1': 'A', 'interface_chain_id_2': 'B', 'dockq_score': val})\n",
                encoding="utf-8",
            )
            (fb / "task_score_summary.py").write_text(
                "import argparse, pathlib\n"
                "ap = argparse.ArgumentParser()\n"
                "ap.add_argument('--output_path', required=True)\n"
                "a, _ = ap.parse_known_args()\n"
                "pathlib.Path(a.output_path).write_text('task,score\\ninterface_protein_protein,1.0\\n')\n",
                encoding="utf-8",
            )
            with (fb / "targets" / "interface_protein_protein.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["pdb_id", "interface_chain_id_1", "interface_chain_id_2"])
                w.writeheader()
                for tid in ("T_OK", "T_NEG", "T_HI"):
                    w.writerow({"pdb_id": tid, "interface_chain_id_1": "A", "interface_chain_id_2": "B"})
            for task in ("interface_antibody_antigen", "interface_protein_ligand", "interface_protein_peptide",
                         "interface_protein_dna", "interface_protein_rna", "monomer_protein", "monomer_dna", "monomer_rna"):
                (fb / "targets" / f"{task}.csv").write_text("pdb_id,chain_id\n", encoding="utf-8")

            truth = root / "truth"
            truth.mkdir()
            run = root / "run"
            run.mkdir()
            (run / "run.json").write_text(json.dumps({"targets": ["T_OK", "T_NEG", "T_HI"], "seeds": "1"}), encoding="utf-8")
            for tid, val in (("T_OK", "0.75"), ("T_NEG", "-1.0"), ("T_HI", "1.5")):
                (run / "pred" / tid).mkdir(parents=True)
                (run / "pred" / tid / f"{tid}_sample0.cif").write_text(val + "\n", encoding="utf-8")
                (truth / f"{tid}.cif").write_text("0.5\n", encoding="utf-8")
                with (run / "pred" / tid / f"{tid}_ranking_scores.csv").open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["seed", "sample", "ranking_score"])
                    w.writeheader()
                    w.writerow({"seed": "1", "sample": "0", "ranking_score": "0.9"})

            env = {**os.environ, "PYTHONPATH": str(stub)}
            r = subprocess.run([sys.executable, str(SCORE_PY), "--run", str(run), "--foldbench", str(fb),
                                "--truth", str(truth), "--ost", str(ost_dir)],
                               env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            with (run / "coverage.csv").open(newline="") as f:
                cov = {row["task"]: row for row in csv.DictReader(f)}
            self.assertEqual(cov["interface_protein_protein"]["asked"], "3")
            self.assertEqual(cov["interface_protein_protein"]["scored"], "1")


if __name__ == "__main__":
    unittest.main()
