"""Preserve the exact paired bootstrap used by pool, compare and ligands."""
import unittest
import numpy as np

if __package__:
    from . import pool
else:
    import pool


class BootstrapTests(unittest.TestCase):
    def test_draws_and_next_model_are_unchanged(self):
        old = np.random.default_rng(0)
        new = np.random.default_rng(0)
        for n, width in ((1, 2), (150, 2), (151, 3), (1025, 2)):
            with self.subTest(targets=n, columns=width):
                rows = np.random.default_rng(42).normal(size=(n, width))
                expected = np.concatenate([
                    rows[old.integers(n, size=(1000, n))].sum(1) for _ in range(2)
                ])
                actual = pool.bootstrap_sums(rows, new, 2000)
                self.assertEqual(expected.shape, actual.shape)
                self.assertTrue(expected.tobytes() == actual.tobytes())
                self.assertEqual(old.bit_generator.state, new.bit_generator.state)
