"""--spread must drop a failed fold's bonds exactly as the sums do.

The hazard this guards is quiet. A single histogram shared across folders keeps
the bonds that #29 drops from the sums, so the quartiles and the SD on one row
would describe different populations and nothing in the output would say so.

Credit to @daylight-00, who reproduced it and found the fixture that shows it:
with a failed value ABOVE the retained ones, a shared histogram still returns
the right quartiles, because the ranks are taken from the retained count and
the extra bonds all sit past them. The failed value has to sit BELOW.
"""

import os
import tarfile
import tempfile
import unittest

import bonds
from test_bonds import cif


class FailedFoldsAndQuartiles(unittest.TestCase):
    def build(self, d, failed_gap):
        """A run with two good folds and one that failed, written status-last in the tar."""
        root = os.path.join(d, "run")
        for target, gaps in (("ok", (1.319, 1.339)), ("bad", (failed_gap,))):
            folder = os.path.join(root, "pred", target)
            os.makedirs(folder)
            for i, gap in enumerate(gaps):
                with open(os.path.join(folder, f"{target}_sample{i}.cif"), "w") as f:
                    f.write(cif(gap))
        status = os.path.join(root, "status.csv")
        with open(status, "w") as f:
            f.write("pdb_id,exit\nok,0\nbad,1\n")
        archive = os.path.join(d, "run.tgz")
        with tarfile.open(archive, "w:gz") as t:
            t.add(os.path.join(root, "pred"), "./run/pred")
            t.add(status, "run/status.csv")       # last, so the folds are seen first
        return root, archive

    def clean(self, d):
        """The same two good folds with no failed one at all: the answer to match."""
        folder = os.path.join(d, "clean", "pred", "ok")
        os.makedirs(folder)
        for i, gap in enumerate((1.319, 1.339)):
            with open(os.path.join(folder, f"ok_sample{i}.cif"), "w") as f:
                f.write(cif(gap))
        return os.path.join(d, "clean")

    def cn(self, path):
        return next(r for r in bonds.measure(path, spread=True) if r["bond"] == "C-N")

    def test_a_failed_fold_below_the_kept_bonds_changes_no_quartile(self):
        for failed_gap in (1.229, 1.429):            # below, then above
            with tempfile.TemporaryDirectory() as d:
                want = self.cn(self.clean(d))
                root, archive = self.build(d, failed_gap)
                for source in (root, archive):
                    got = self.cn(source)
                    where = f"gap {failed_gap} from {'tar' if source is archive else 'folder'}"
                    # Compared against the clean run rather than written-out numbers,
                    # so the check does not depend on where a bin boundary falls.
                    self.assertEqual(got["bonds"], want["bonds"], where)
                    for field in ("mean", "sd", "p25", "p50", "p75", "iqr"):
                        self.assertAlmostEqual(got[field], want[field], 6, f"{field}, {where}")

    def test_the_fixture_that_hides_the_bug_is_the_one_above(self):
        """Why the failed value must sit below: state the asymmetry, do not assume it."""
        with tempfile.TemporaryDirectory() as d:
            want = self.cn(self.clean(d))
            root, _ = self.build(d, 1.229)
            kept = self.cn(root)
            # A shared histogram would have counted the failed bonds too. Rebuild that
            # reading from the clean run plus the failed fold's own bonds, and show it
            # lands somewhere else -- so this fixture would have caught it.
            shared = self.cn(os.path.join(d, "run", "pred"))   # every folder, nothing dropped
            self.assertAlmostEqual(kept["iqr"], want["iqr"], 6)
            self.assertGreater(abs(shared["iqr"] - want["iqr"]), 0.01)


if __name__ == "__main__":
    unittest.main()
