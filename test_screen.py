"""Screen report tests. The public checks use only the CSV files included in this repository."""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest

if __package__:
    from . import foldbench_eval as fb, pool, screen_summary as screen
else:
    import foldbench_eval as fb
    import pool
    import screen_summary as screen


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class ScreenTests(unittest.TestCase):
    def test_public_s50_including_incomplete_case(self):
        root = Path(__file__).resolve().parent / "reference/stock-28175e1d-openbind0-s50"
        data = root / "eval/run"
        refs = read(data / "prediction_reference.csv")
        best, _ = fb.top_samples(refs)
        with contextlib.redirect_stdout(io.StringIO()):
            expected = pool.top(root)
        # Use the keys present in the published tables. A wholly absent key
        # needs the target list, which the CLI supplies separately.
        tables = {file.rsplit("_", 1)[0]: read(data / "raw" / file) for file in pool.FILES}
        want = {t: {fb.interface_key(r) for r in rows} for t, rows in tables.items()}
        scored = {t: keys.intersection(expected) for t, keys in want.items()}
        with tempfile.TemporaryDirectory() as tmp:
            screen.write_screen(tmp, refs, best, want, tables, scored, {t: set() for t in tables}, set(), {})
            samples = read(Path(tmp) / "samples.csv")
        selected = [r for r in samples if r["selected"] == "1"]
        self.assertEqual((len(samples), len(selected)), (670, 134))
        self.assertEqual({fb.interface_key(r): float(r["dockq_score"]) for r in selected
                          if r["status"] == "scored"}, expected)
        self.assertEqual(len(expected), 132)
        partial = [r for r in samples if r["pdb_id"] == "8f60-assembly1"]
        self.assertEqual(len(partial), 10)
        self.assertTrue(all(r["status"] == "invalid" and not r["hit"] for r in partial))
        self.assertEqual([fb.sample_id(r) for r in partial if r["selected"] == "1"], [(50, 3)] * 2)

    def test_rank_before_missing_and_keep_failures(self):
        task = "interface_protein_rna"
        pair = ("a", "X", "Y")
        other = [("b", "X", "Y"), ("c", "X", "Y"), ("d", "X", "Y")]
        refs = [dict(pdb_id="a", seed=s, sample=i, ranking_score=.9) for s, i in [(2, 0), (1, 1), (1, 0)]]
        refs.append(dict(pdb_id="b", seed=1, sample=0, ranking_score="nan"))
        raw = [dict(r, native_chain_id_1="X", native_chain_id_2="Y", dockq_score=".23") for r in refs]
        del raw[2]  # The tie winner is absent. Neither the alternate sample nor the other seed can replace it.
        best, _ = fb.top_samples(refs)
        with tempfile.TemporaryDirectory() as tmp:
            screen.write_screen(tmp, refs, best, {task: {pair, *other}}, {task: raw}, {task: set()},
                                {task: {pair}}, {"c"}, {"monomer_dna": 1})
            rows = read(Path(tmp) / "samples.csv")
            summary, omitted = read(Path(tmp) / "screen.csv")
        self.assertEqual([r["status"] for r in rows], ["missing", "scored", "scored", "scored", "failed", "no_prediction"])
        self.assertEqual([fb.sample_id(r) for r in rows if r["selected"] == "1"], [(1, 0)])
        self.assertEqual([r["ranked"] for r in rows], ["1"] * 3 + ["0"] * 3)
        self.assertEqual([r["self_check_failed"] for r in rows], ["1"] * 3 + ["0"] * 3)
        self.assertEqual((summary["asked"], summary["ranked_scored"], summary["all_hits"]), ("4", "0", "3"))
        self.assertEqual((summary["ranked_mean_dockq"], omitted["unavailable"]), ("", "monomer lDDT"))

    def test_ligand_values_stay_on_one_sample(self):
        pair = ("a", "A", "C")
        raw = [dict(pdb_id="a", seed=1, sample=i, native_chain_id_1="A", native_chain_id_2="C",
                    ligand_id="X", rmsd=d, lddt_pli=p) for i, (d, p) in
               enumerate([(1, .8), (2, .9), (1, .9), (None, .9), (1, "nan")])]
        def collect():
            return list(screen.sample_rows("interface_protein_ligand", {pair}, raw,
                                           {"a": {(1, i): i for i in range(5)}}, {"a": (1, 4)}, set(), set()))
        rows = collect()
        self.assertEqual([r["hit"] for r in rows], [0, 0, 1, None, None])
        self.assertTrue(all(r["dockq_score"] is None and r["ligand_id"] == "X" for r in rows))
        raw.append(dict(raw[0], rmsd=4))
        with self.assertRaisesRegex(ValueError, "conflicting"):
            collect()

    def test_even_two_screens_cannot_enter_full_comparisons(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "eval").mkdir()
            (Path(tmp) / "eval/lookup.txt").write_text(fb.SCREEN + " " + fb.LOOKUP + "\n")
            with self.assertRaisesRegex(SystemExit, "screen"):
                pool.same_lookup([tmp, tmp])
            screen_dir = Path(tmp) / "screen"
            screen_dir.mkdir()
            (Path(tmp) / "eval").rename(screen_dir / "eval")
            with self.assertRaisesRegex(SystemExit, "only a screen"):
                pool.same_lookup([tmp])


if __name__ == "__main__":
    unittest.main()
