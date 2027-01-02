"""distogram.py on made-up arrays and a made-up program: no GPU."""
import contextlib
import io
import os
import shlex
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import weakref

import numpy as np

import distogram as dg

# The suite may run via an absolute venv Python without activating it on PATH.
FAKE = """#!/bin/sh
exec %s - "$@" <<'PYTHON'
import sys
import numpy as np
a = dict(x[2:].split("=", 1) for x in sys.argv[1:] if "=" in x)
for i, line in enumerate(open(a["batch"])):
    p = np.full((4, 4, 2), 0.5); d = (0.1 if "--fp8" in sys.argv else 0.0) + 0.01 * (int(a["seed"]) - 1)
    d = 0.0 if i == 0 and a["seed"] == "1" else d            # (the first target does not change)
    p[..., 0] += d; p[..., 1] -= d
    if "--partial" in sys.argv and not i:
        continue
    if "--nan" in sys.argv and i:
        p[0, 0, 0] = np.nan
    np.save(line.split()[0].replace(".cif", "_distogram.npy"), p)
if "--failed" in sys.argv:
    sys.exit(1)
PYTHON
""" % shlex.quote(sys.executable)


class DistogramTests(unittest.TestCase):
    def test_distance(self):
        a = np.zeros((2, 2, 3)); a[..., 0] = 1
        b = np.zeros((2, 2, 3)); b[..., 1] = 1
        self.assertEqual(dg.distance(a, a), 0)
        self.assertEqual(dg.distance(a, b), 1)
        with self.assertRaises(ValueError):
            dg.distance(a, np.zeros((3, 3, 3)))

    def test_partial_last_slab(self):
        a = np.zeros((65, 65, 2), np.float32); a[..., 0] = 1
        b = a.copy(); b[-1, -1] = (0, 1)
        self.assertEqual(dg.distance(a, b), 1 / (65 * 65))
        b[-1, -1, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "rows 64 to 64"):
            dg.distance(a, b)
        for shape in [(0, 0, 2), (1, 1, 0), (2, 1, 2), (2, 2)]:
            with self.assertRaises(ValueError):
                dg.distance(np.zeros(shape), np.zeros(shape))

    def test_summary_leaves_out_identical_targets(self):
        m, lo, hi, n = dg.summary({"a": 2.0, "b": 4.0, "c": 0.0}, {"a": 1.0, "b": 2.0, "c": 1.0})
        self.assertEqual((round(m, 6), round(lo, 6), round(hi, 6), n), (2, 2, 2, 2))

    def test_whole_run(self):
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "cf-af3")
            with open(exe, "w") as f:
                f.write(FAKE)
            os.chmod(exe, os.stat(exe).st_mode | stat.S_IXUSR)
            r = subprocess.run([sys.executable, dg.__file__, f"--data={d}", f"--ref={exe} --no-fp8", f"--arm={exe} --fp8",
                                f"--arm={exe} --no-fp8", "--targets=aaaa,bbbb,cccc"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("mean 0.06667, median 0.10000 over 3 targets (1 identical)", r.stdout)
            self.assertIn("(3 identical)", r.stdout)

    def test_incomplete_batch(self):
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "cf-af3")
            with open(exe, "w") as f:
                f.write(FAKE)
            os.chmod(exe, os.stat(exe).st_mode | stat.S_IXUSR)
            for flag, message in [("--partial", "Missing distograms for aaaa"),
                                  ("--failed", "exit 1, 2 of 2 distograms"),
                                  ("--nan", "bbbb: nonfinite distance"),
                                  ("--seeds=3,4", "set --seed on distogram.py")]:
                with self.subTest(flag=flag):
                    r = subprocess.run([sys.executable, dg.__file__, f"--data={d}", f"--ref={exe}",
                                        f"--arm={exe} {flag}", "--targets=aaaa,bbbb"], capture_output=True, text=True)
                    self.assertNotEqual(r.returncode, 0)
                    self.assertIn(message, r.stderr)
                    if flag == "--partial":
                        self.assertIn("exit 0, 1 of 2 distograms", r.stderr)
                    self.assertNotIn("distance to the reference", r.stdout)

    def test_mmaps_closed_before_cleanup(self):
        """Every memmap loaded inside a temp folder must be closed before rmtree / TemporaryDirectory.__exit__
        (prevents NFS silly-rename OSError: Directory not empty and Windows PermissionError)."""
        opened = []  # list of (path, memmap)
        real_load = np.load
        real_rmtree = dg.shutil.rmtree
        real_td = dg.tempfile.TemporaryDirectory

        def tracked_load(path, *args, **kwargs):
            arr = real_load(path, *args, **kwargs)
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                opened.append((os.path.abspath(str(path)), weakref.ref(mm)))
            return arr

        def assert_no_open_under(root_dir):
            root_abs = os.path.abspath(str(root_dir))
            still_open = []
            for p, w in opened:
                mm = w()
                if mm is not None and not mm.closed and os.path.commonpath([root_abs, p]) == root_abs:
                    still_open.append(p)
            self.assertEqual(still_open, [], f"open memmaps remain under {root_abs} during cleanup")

        def checked_rmtree(path, *args, **kwargs):
            assert_no_open_under(path)
            return real_rmtree(path, *args, **kwargs)

        class CheckedTemporaryDirectory(real_td):
            def __exit__(self, exc, value, tb):
                assert_no_open_under(self.name)
                return super().__exit__(exc, value, tb)

        def fake_run(cmd, cwd=None, stdout=None, stderr=None, text=None):
            a = dict(x[2:].split("=", 1) for x in cmd[1:] if x.startswith("--") and "=" in x)
            with open(a["batch"]) as f:
                lines = list(f)
            for i, line in enumerate(lines):
                p = np.full((4, 4, 2), 0.5, dtype=np.float32)
                d = (0.1 if "--fp8" in cmd else 0.0) + 0.01 * (int(a["seed"]) - 1)
                p[..., 0] += d; p[..., 1] -= d
                if "--partial" in cmd and not i:
                    continue
                if "--nan" in cmd and i:
                    p[0, 0, 0] = np.nan
                path = line.split()[0].replace(".cif", "_distogram.npy")
                if "--corrupt" in cmd and i:
                    with open(path, "wb") as f:
                        f.write(b"invalid")
                else:
                    np.save(path, p)
            rc = 1 if "--failed" in cmd else 0
            return subprocess.CompletedProcess(cmd, rc, stdout="")

        with tempfile.TemporaryDirectory() as d:
            csv_path = os.path.join(d, "out.csv")
            with mock.patch.object(dg.np, "load", side_effect=tracked_load), \
                 mock.patch.object(dg.shutil, "rmtree", side_effect=checked_rmtree), \
                 mock.patch.object(dg.tempfile, "TemporaryDirectory", CheckedTemporaryDirectory), \
                 mock.patch.object(dg.subprocess, "run", side_effect=fake_run):
                # 1. Normal completion: both per-arm rmtree and final TemporaryDirectory.__exit__
                opened.clear()
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    dg.main([f"--data={d}", "--ref=cf-af3 --no-fp8", "--arm=cf-af3 --fp8",
                             "--targets=aaaa,bbbb", f"--csv={csv_path}"])
                self.assertIn("distance to the reference", buf.getvalue())
                self.assertTrue(os.path.isfile(csv_path))
                # 2. Failure during comparison, missing output, or a bad file after the first map opened.
                for flag, error in (("--nan", SystemExit), ("--partial", SystemExit), ("--corrupt", SystemExit)):
                    with self.subTest(flag=flag):
                        opened.clear()
                        with contextlib.redirect_stdout(io.StringIO()), \
                             contextlib.redirect_stderr(io.StringIO()):
                            with self.assertRaises(error):
                                dg.main([f"--data={d}", "--ref=cf-af3", f"--arm=cf-af3 {flag}",
                                         "--targets=aaaa,bbbb"])


class RetryWarning(unittest.TestCase):
    def test_a_fold_run_again_is_reported(self):
        for text, want in (("warning: seed 1: half-precision accumulators overflowed; running this seed again\n" * 2, "WARNING: 2 of 2"), ("fine\n", "")):
            with tempfile.TemporaryDirectory() as d:
                def fake_run(cmd, **kw):
                    for t in ("aaaa", "bbbb"):
                        np.save(os.path.join(d, f"{t}_distogram.npy"), np.zeros((2, 2, 64), np.float32))
                    return subprocess.CompletedProcess(cmd, 0, stdout=text)
                err = io.StringIO()
                dg.args = types.SimpleNamespace(targets=["aaaa", "bbbb"], data=d, model="openbind0", settings="")
                with mock.patch.object(dg.subprocess, "run", side_effect=fake_run), contextlib.redirect_stderr(err):
                    dg.close_maps(dg.fold("/bin/true", dg.args, 1, d))
                self.assertIn(want, err.getvalue())
                if not want:
                    self.assertEqual(err.getvalue(), "")

    def test_nonzero_exit_reports_exit_code_before_loading_corrupt_npy(self):
        with tempfile.TemporaryDirectory() as d:
            def fake_run(cmd, **kw):
                with open(os.path.join(d, "aaaa_distogram.npy"), "wb") as f:
                    f.write(b"truncated-garbage")
                np.save(os.path.join(d, "bbbb_distogram.npy"), np.zeros((2, 2, 2), np.float32))
                return subprocess.CompletedProcess(cmd, 2, stdout="CUDA OOM on target aaaa\n")

            args = types.SimpleNamespace(targets=["aaaa", "bbbb"], data=d, model="openbind0", settings="")
            err = io.StringIO()
            with mock.patch.object(dg.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(dg.np, "load", side_effect=AssertionError("np.load called on nonzero exit")), \
                 contextlib.redirect_stderr(err):
                with self.assertRaises(SystemExit) as cm:
                    dg.fold("cf-af3", args, 1, d)
            self.assertEqual(cm.exception.code, 1)
            self.assertIn("exit 2, 2 of 2 distograms", err.getvalue())
            self.assertIn("CUDA OOM on target aaaa", err.getvalue())

    def test_corrupt_or_empty_npy_closes_opened_mmaps_and_exits_cleanly(self):
        for payload in (b"not-a-npy", b""):
            with self.subTest(payload=payload), tempfile.TemporaryDirectory() as d:
                opened = []
                real_load = np.load

                def tracked_load(path, *a, **kw):
                    arr = real_load(path, *a, **kw)
                    mm = getattr(arr, "_mmap", None)
                    if mm is not None:
                        opened.append(weakref.ref(mm))
                    return arr

                def fake_run(cmd, **kw):
                    np.save(os.path.join(d, "aaaa_distogram.npy"), np.zeros((2, 2, 2), np.float32))
                    with open(os.path.join(d, "bbbb_distogram.npy"), "wb") as f:
                        f.write(payload)
                    return subprocess.CompletedProcess(cmd, 0, stdout="batch finished with corrupt write\n")

                args = types.SimpleNamespace(targets=["aaaa", "bbbb"], data=d, model="openbind0", settings="")
                err = io.StringIO()
                with mock.patch.object(dg.subprocess, "run", side_effect=fake_run), \
                     mock.patch.object(dg.np, "load", side_effect=tracked_load), \
                     contextlib.redirect_stderr(err):
                    with self.assertRaises(SystemExit) as cm:
                        dg.fold("cf-af3", args, 1, d)
                self.assertEqual(cm.exception.code, 1)
                self.assertIn("bbbb", err.getvalue())
                self.assertIn("batch finished with corrupt write", err.getvalue())
                self.assertTrue(opened)
                for ref in opened:
                    mm = ref()
                    if mm is not None:
                        self.assertTrue(mm.closed)


if __name__ == "__main__":
    unittest.main()
