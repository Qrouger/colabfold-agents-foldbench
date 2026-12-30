"""A completed score must describe the current predictions and target list."""
import csv
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

if __package__:
    from . import run
else:
    import run


class ResumeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_gpu_uses_cuda_device_zero(self):
        def get_uuid(buf, device):
            buf.raw = bytes(range(16))
            return 0

        with mock.patch("ctypes.CDLL") as load, mock.patch.object(run, "_sh", return_value="Card, 8192 MiB") as query:
            driver = load.return_value
            driver.cuInit.return_value = driver.cuDeviceGet.return_value = 0
            driver.cuDeviceGetUuid_v2.side_effect = get_uuid
            self.assertEqual(run._gpu("."), "Card, 8192 MiB")
            self.assertEqual(driver.cuDeviceGet.call_args.args[1], 0)
            self.assertEqual(query.call_args.args[-1], "GPU-00010203-0405-0607-0809-0a0b0c0d0e0f")

            query.reset_mock()
            driver.cuDeviceGet.return_value = 100
            self.assertIsNone(run._gpu("."))
            load.side_effect = OSError
            self.assertIsNone(run._gpu("."))
            query.assert_not_called()

    def test_gpu_without_a_matching_physical_card(self):
        def get_name(buf, size, device):
            buf.value = b"Example MIG"
            return 0

        def get_memory(total, device):
            total[0] = 10 * 1024**3
            return 0

        with mock.patch("ctypes.CDLL") as load, mock.patch.object(run, "_sh", return_value=None):
            driver = load.return_value
            driver.cuInit.return_value = driver.cuDeviceGet.return_value = 0
            driver.cuDeviceGetUuid_v2.return_value = 0
            driver.cuDeviceGetName.side_effect = get_name
            driver.cuDeviceTotalMem_v2.side_effect = get_memory
            self.assertEqual(run._gpu("."), "Example MIG, 10240 MiB")

    def test_rebuild_during_a_fold_stops_the_run(self):
        folder = self.root / "folds"
        binary = self.root / "cf-af3"
        binary.write_text("A")
        subset = self.root / "subset.txt"
        subset.write_text("T1\nT2\n")
        (self.root / "manifest.csv").write_text("pdb_id,tokens\nT1,10\nT2,20\n")
        args = [f"--data={self.root}", f"--subset={subset}", f"--run={folder}", f"--binary={binary}", "--model=x"]

        def rebuild(cmd, **kwargs):
            out = Path(next(arg[6:] for arg in cmd if arg.startswith("--out=")))
            out.write_text("fold")
            new = self.root / "new"
            new.write_text("B")
            new.replace(binary)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(run, "_sh", return_value=None), mock.patch.object(run, "_gpu", return_value=None), \
             mock.patch.object(run.subprocess, "run", side_effect=rebuild) as fold, \
             self.assertRaisesRegex(SystemExit, "binary changed"):
            run.main(args)
        fold.assert_called_once()
        with (folder / "status.csv").open(newline="") as f:
            self.assertEqual([(r["pdb_id"], r["exit"]) for r in csv.DictReader(f)], [("T1", "binary-changed")])

    def test_retry_or_extension_invalidates_the_old_evaluation(self):
        folder = self.root / "folds"
        binary = self.root / "cf-af3"
        binary.write_text("fixture")
        subset = self.root / "subset.txt"
        (self.root / "manifest.csv").write_text("pdb_id,tokens\nT1,10\nT2,20\n")
        for target in ("T1", "T2"):
            pred = folder / "pred" / target
            pred.mkdir(parents=True)
            (pred / (target + ".cif")).write_text("fold")
        args = [f"--data={self.root}", f"--subset={subset}", f"--run={folder}", f"--binary={binary}", "--model=x"]
        marker = folder / "eval/lookup.txt"

        def submit(targets, expected, commit=None):
            subset.write_text(targets)
            with mock.patch.object(run, "_sh", return_value=commit), mock.patch.object(run, "_gpu", return_value=None), \
                 mock.patch.object(run.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", "")), \
                 mock.patch("sys.stdout", new=io.StringIO()), self.assertRaises(SystemExit) as stop:
                run.main(args)
            self.assertEqual(stop.exception.code, expected)

        submit("T1\n", 0, commit="original")
        marker.parent.mkdir(exist_ok=True)
        marker.write_text("ready")
        meta = folder / "run.json"
        before = meta.read_bytes()
        submit("T1\n", 0, commit="later checkout")
        self.assertEqual(meta.read_bytes(), before)
        self.assertEqual(marker.read_text(), "ready")
        submit("T2\nT2\n", 0)
        self.assertEqual(marker.read_text(), "")
        self.assertEqual(json.loads(meta.read_text()), {**json.loads(before), "targets": ["T1", "T2"]})
        marker.write_text("ready")
        before = meta.read_bytes()
        submit("T3\n", f"{subset}: targets absent from manifest.csv: ['T3']")
        self.assertEqual(meta.read_bytes(), before)
        self.assertEqual(marker.read_text(), "ready")
        (folder / "pred/T1/T1.cif").unlink()
        submit("T1\nT2\n", 1)
        self.assertEqual(json.loads(meta.read_text()), json.loads(before))
        self.assertEqual(marker.read_text(), "")


if __name__ == "__main__":
    unittest.main()
