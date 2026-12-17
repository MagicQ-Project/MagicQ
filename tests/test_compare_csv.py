"""CLI regressions for the standalone CSV checker. No third-party dependencies."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "docs" / "snippets" / "compare_csv.py"


class CompareCSV(unittest.TestCase):
    def compare(self, status, new, archive, *args):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "new.csv", Path(tmp) / "archive.csv"
            a.write_text(new, encoding="utf-8")
            b.write_text(archive, encoding="utf-8")
            p = subprocess.run(
                [sys.executable, str(SCRIPT), str(a), str(b), *args],
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertNotIn("Traceback", p.stderr)
        self.assertEqual(p.returncode, status, p.stdout + p.stderr)
        return p

    def test_reporting_and_filters_remain_available(self):
        sample = self.compare(0, "x,y\n42,NaN\n", "n,x,y\n1,1,nan\n2,2,3\n", "n=1.0")
        self.assertIn("largest difference 41", sample.stdout)
        self.compare(1, "label\na\n", "label\nb\n")
        self.compare(1, "x\n2\n", "y\n2\n")

    def test_strict_tolerance_and_exact_default(self):
        self.compare(1, "x\n42\n", "x\n1\n", "--strict")
        self.compare(0, "x\n1.03\n", "x\n1\n", "--strict", "--atol=.01", "--rtol=.02")
        self.compare(1, "x\n1.031\n", "x\n1\n", "--strict", "--atol=.01", "--rtol=.02")
        self.compare(0, "x\n.001\n", "x\n0\n", "--strict", "--atol=.001")
        self.compare(1, "x\n.001\n", "x\n0\n", "--strict", "--rtol=.9")
        self.compare(1, "x\na\n", "x\n1\n", "--strict")

    def test_malformed_and_nonfinite_values(self):
        for cell in ("NaN", "inf", "-Infinity", "1e999", " ", ""):
            with self.subTest(cell=cell):
                text = f"n,x\n1,{cell}\n"
                self.compare(1, text, text, "--strict")
        for text in ("a,a\n1,2\n", ",a\n1,2\n", "a,b\n1\n", "a,b\n1,2,3\n", "a,b\n", ""):
            with self.subTest(text=text):
                self.compare(1, text, text, "--strict")
        self.compare(1, "n\n1\n", "n,x\n1,2\n", "--strict")
        self.compare(1, "n,x\n1,2\n", "n\n1\n", "--strict")

    def test_keys_exact_unique_and_order_independent(self):
        new = "n,seed,x\n2,7,4\n2,8,3\n"
        archive = "x,seed,n\n3,8,2\n4,7,2.0\n0,42,7\n"
        self.compare(0, new, archive, "--strict", "--key=n,seed", "n=2")
        self.compare(0, new, archive, "n=2", "--strict", "--key=n", "--key=seed")
        self.compare(1, new, archive, "--strict", "n=2")
        self.compare(1, new, archive, "--strict", "--key=n", "n=2")
        self.compare(1, new, new, "--strict", "--key=unknown")
        self.compare(1, new, new.replace("2,8,3", "2,7,3"), "--strict", "--key=seed")
        self.compare(1, new, new.replace("2,8,3", "2,9,3"), "--strict", "--key=seed", "--atol=2")
        self.compare(1, "id\n9007199254740992\n", "id\n9007199254740993\n", "--strict", "--key=id")

    def test_no_silent_ignoring_of_options(self):
        text = "a,b\n1,2\n"
        for flags in (
            ["--atol=0"],
            ["--key=a"],
            ["--strict", "--rtol=nan"],
            ["--strict", "--atol=-1"],
            ["--strict", "--key=a,a"],
        ):
            with self.subTest(flags=flags):
                self.compare(2, text, text, *flags)
        self.compare(1, text, text, "--strict", "missing=1")


if __name__ == "__main__":
    unittest.main()
