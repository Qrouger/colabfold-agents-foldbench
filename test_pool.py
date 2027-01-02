import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pool


def write_run(root: Path, name: str, raw_rows, ref_rows=None):
    run = root / name
    raw_dir = run / "eval" / "run" / "raw"
    raw_dir.mkdir(parents=True)
    if ref_rows is None:
        ref_rows = [{"pdb_id": "t1", "seed": "1", "sample": "0", "ranking_score": "0.9"}]
    with open(run / "eval" / "run" / "prediction_reference.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["pdb_id", "seed", "sample", "ranking_score"])
        w.writeheader()
        w.writerows(ref_rows)
    with open(raw_dir / "interface_protein_protein_ost.csv", "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=["pdb_id", "seed", "sample", "interface_chain_id_1", "interface_chain_id_2", "dockq_score"])
        w.writeheader()
        w.writerows(raw_rows)
    (run / "run.json").write_text(json.dumps({"targets": ["t1"], "seeds": ["1"]}), encoding="utf-8")
    return str(run)


class PoolTopValidationTests(unittest.TestCase):
    def test_duplicate_score_and_seed_columns(self):
        with tempfile.TemporaryDirectory() as td:
            run = write_run(Path(td), "r1", [])
            root = Path(run) / "eval/run"
            raw = root / "raw/interface_protein_protein_ost.csv"
            raw.write_text(raw.read_text().strip() + ",dockq_score\nt1,1,0,A,B,0.1,0.9\n")
            with self.assertRaisesRegex(ValueError, "duplicate column dockq_score"):
                pool.top(run)
            ref = root / "prediction_reference.csv"
            ref.write_text("pdb_id,seed,sample,ranking_score,seed\nt1,2,0,0.9,1\n")
            with self.assertRaisesRegex(ValueError, "duplicate column seed"):
                pool.seed_ids(run, None)
            with self.assertRaisesRegex(ValueError, "duplicate column seed"):
                pool.top(run)

    def test_valid_vs_missing_or_invalid_duplicate_rows_raise_in_either_order(self):
        for bad in ("", "   ", "NA", "nan", "inf", "-inf", "-0.1", "1.5"):
            for order in (
                [
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": "0.8"},
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": bad},
                ],
                [
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": bad},
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": "0.8"},
                ],
            ):
                with tempfile.TemporaryDirectory() as td:
                    run = write_run(Path(td), "r1", order)
                    with self.assertRaisesRegex(ValueError, "conflicting DockQ"):
                        pool.top(run)

    def test_whitespace_or_non_numeric_single_row_is_unscored_and_identical_dups_allowed(self):
        for bad in ("", "   ", "NA", "nan", "-0.1", "1.5"):
            with tempfile.TemporaryDirectory() as td:
                rows = [
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": bad},
                    {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": bad},
                ]
                run = write_run(Path(td), "r1", rows)
                with mock.patch("builtins.print"):
                    self.assertEqual(pool.top(run), {})
        with tempfile.TemporaryDirectory() as td:
            rows = [
                {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": "0.0"},
                {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "B", "dockq_score": "0.0"},
                {"pdb_id": "t1", "seed": "1", "sample": "0", "interface_chain_id_1": "A", "interface_chain_id_2": "C", "dockq_score": "1.0"},
            ]
            run = write_run(Path(td), "r1", rows)
            self.assertEqual(pool.top(run), {("t1", "A", "B"): 0.0, ("t1", "A", "C"): 1.0})


class CheckedPairsValidationTests(unittest.TestCase):
    def test_rejects_empty_run_paths_and_malformed_specs(self):
        with tempfile.TemporaryDirectory() as td:
            r1 = write_run(Path(td), "r1", [])
            for bad_spec in (f"{r1},:{r1},{r1}", f",{r1}:{r1},{r1}", f"{r1}:{r1},", f":{r1}", f"{r1}:", f"{r1}:   "):
                with self.assertRaises(SystemExit) as ctx:
                    pool.checked_pairs([bad_spec], same_count=False)
                self.assertIn("empty run path", str(ctx.exception))
            for malformed in (r1, f"{r1}:{r1}:{r1}"):
                with self.assertRaises(SystemExit) as ctx:
                    pool.checked_pairs([malformed])
                self.assertIn("expected reference:mode", str(ctx.exception))
            # Control: valid pair passes cleanly
            res = pool.checked_pairs([f"{r1}:{r1}"])
            self.assertEqual(len(res), 1)
            self.assertEqual(res[0][1], [r1])
            self.assertEqual(res[0][2], [r1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
