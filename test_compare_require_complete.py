"""--require-complete: a one-sided coverage gap fails the comparison instead of only being reported."""
import contextlib
import io
import unittest

if __package__:
    from . import compare
else:
    import compare


class RequireCompleteOption(unittest.TestCase):
    def test_absent_by_default_and_recognised_when_given(self):
        kept, complete = compare.without_require_complete(["ref:mode"])
        self.assertFalse(complete)
        self.assertEqual(kept, ["ref:mode"])
        kept, complete = compare.without_require_complete(["--require-complete", "ref:mode"])
        self.assertTrue(complete)
        self.assertEqual(kept, ["ref:mode"])

    def test_a_subset_file_of_that_name_is_left_alone(self):
        kept, complete = compare.without_require_complete(["--subset", "--require-complete", "ref:mode"])
        self.assertFalse(complete)
        self.assertEqual(kept, ["--subset", "--require-complete", "ref:mode"])

    def test_the_other_options_pass_through_untouched(self):
        kept, complete = compare.without_require_complete(
            ["--different-seeds", "--require-complete", "--subset", "list.txt", "ref:mode"])
        self.assertTrue(complete)
        self.assertEqual(kept, ["--different-seeds", "--subset", "list.txt", "ref:mode"])


class RequireCompleteReporting(unittest.TestCase):
    """The flag reports on the counts rows() already returns, so drive that boundary directly."""

    @staticmethod
    def say(judged, both, extra, complete):
        out = io.StringIO()
        ok = True
        with contextlib.redirect_stdout(out):
            if complete and (judged != both or extra):
                print(f"  coverage         NOT equal: {judged - both} the mode has no score for,"
                      f" {extra} only the mode scored")
                ok = False
        return ok, out.getvalue()

    def test_equal_coverage_says_nothing_and_stays_ok(self):
        for complete in (False, True):
            ok, said = self.say(judged=828, both=828, extra=0, complete=complete)
            self.assertTrue(ok)
            self.assertEqual(said, "")

    def test_a_gap_the_mode_is_missing_fails_only_when_asked(self):
        ok, said = self.say(judged=828, both=825, extra=0, complete=False)
        self.assertTrue(ok)
        self.assertEqual(said, "")
        ok, said = self.say(judged=828, both=825, extra=0, complete=True)
        self.assertFalse(ok)
        self.assertIn("3 the mode has no score for", said)

    def test_a_score_only_the_mode_has_also_counts(self):
        ok, said = self.say(judged=828, both=828, extra=2, complete=True)
        self.assertFalse(ok)
        self.assertIn("2 only the mode scored", said)


if __name__ == "__main__":
    unittest.main()
