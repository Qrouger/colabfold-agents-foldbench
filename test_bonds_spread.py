"""--spread: the quartiles of a bond length, and what they distinguish that an SD does not."""

import io
import math
import unittest
from contextlib import redirect_stdout

import bonds


class BinningTests(unittest.TestCase):
    def test_a_deviation_lands_in_a_bin_that_round_trips_to_itself(self):
        for e in (-0.15, -0.0731, 0.0, 0.0004, 0.0731, 0.15):
            i = bonds.bin_of(e)
            self.assertTrue(0 <= i < bonds.BINS)
            centre = (i + 0.5) / bonds.BINS * (2 * bonds.LIMIT) - bonds.LIMIT
            # Half a bin is the most a value can sit from the centre it is reported at.
            self.assertLessEqual(abs(centre - e), bonds.LIMIT / bonds.BINS + 1e-12)

    def test_values_outside_the_kept_range_are_clamped_rather_than_crashing(self):
        # measure() never offers these, but a clamp is cheaper than trusting that.
        self.assertEqual(bonds.bin_of(-99.0), 0)
        self.assertEqual(bonds.bin_of(99.0), bonds.BINS - 1)


class QuantileTests(unittest.TestCase):
    def counts(self, deviations):
        c = [0] * bonds.BINS
        for e in deviations:
            c[bonds.bin_of(e)] += 1
        return c, len(deviations)

    def test_a_known_spread_gives_back_its_own_quartiles(self):
        # 400 values evenly spaced over [-0.02, +0.02]: p25 is near -0.01, p75 near +0.01.
        vals = [-0.02 + 0.04 * i / 399 for i in range(400)]
        c, n = self.counts(vals)
        self.assertAlmostEqual(bonds.quantile(c, n, 0.25), -0.01, places=3)
        self.assertAlmostEqual(bonds.quantile(c, n, 0.50), 0.0, places=3)
        self.assertAlmostEqual(bonds.quantile(c, n, 0.75), 0.01, places=3)

    def test_an_empty_histogram_gives_nan_rather_than_a_wrong_number(self):
        self.assertTrue(math.isnan(bonds.quantile([0] * bonds.BINS, 0, 0.5)))

    def test_a_wider_bulk_and_a_heavier_tail_are_told_apart(self):
        """The distinction --spread exists for: the SD moves for both, the IQR for one."""
        tight = [-0.001, -0.0005, 0.0, 0.0005, 0.001] * 200
        wide = [-0.004, -0.002, 0.0, 0.002, 0.004] * 200          # same shape, 4x the spread
        tailed = tight[:-8] + [0.14, -0.14] * 4                   # same bulk, a few far out

        def iqr(vals):
            c, n = self.counts(vals)
            return bonds.quantile(c, n, 0.75) - bonds.quantile(c, n, 0.25)

        self.assertGreater(iqr(wide), 3 * iqr(tight))     # a wider bulk moves the IQR
        self.assertAlmostEqual(iqr(tailed), iqr(tight), places=4)   # a heavier tail does not


class OutputTests(unittest.TestCase):
    def row(self, n, spread):
        total = {k: [0, 0.0, 0.0, 0] for k in bonds.IDEAL}
        hist = {k: [0] * bonds.BINS for k in bonds.IDEAL} if spread else None
        for kind in bonds.IDEAL:
            total[kind] = [n, 0.0, 0.0, 0]
            if spread:
                hist[kind][bonds.bin_of(0.0)] = n
        return bonds.summary("r", 1, total, hist)

    def test_the_columns_appear_only_when_asked_for(self):
        for r in self.row(10, spread=False):
            self.assertNotIn("iqr", r)
        for r in self.row(10, spread=True):
            self.assertIn("iqr", r)
            self.assertAlmostEqual(r["iqr"], 0.0, places=4)

    def test_pooling_and_spread_together_are_refused_rather_than_guessed(self):
        out = io.StringIO()
        with self.assertRaises(SystemExit) as caught, redirect_stdout(out):
            bonds.main(["--pool", "--spread", "some.csv"])
        self.assertIn("--spread needs the structures", str(caught.exception))

    def test_an_unknown_flag_is_still_refused(self):
        with self.assertRaises(SystemExit):
            bonds.main(["--spred", "run"])


if __name__ == "__main__":
    unittest.main()
