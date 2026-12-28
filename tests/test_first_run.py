"""First run from a clone: a missing NumPy or a broken compiler is reported as skipped (exit 2), never as a traceback."""
import importlib.util
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("replay_proof", "kv_replay")
HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
WITHOUT_NUMPY = """
import runpy, sys
sys.modules["numpy"] = None  # "import numpy" now fails as on a fresh machine
sys.argv = ["{module}", "--cpu-only"]
runpy.run_module("zeroulp.{module}", run_name="__main__")
"""


def run(*args, **env):
    return subprocess.run([sys.executable, "-B", *args], cwd=ROOT, env={**os.environ, **env},
                          capture_output=True, text=True, timeout=60)


class FirstRunTest(unittest.TestCase):
    def test_missing_numpy_is_explained(self):
        for module in MODULES:
            with self.subTest(module=module):
                done = run("-c", WITHOUT_NUMPY.format(module=module))
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertIn("NumPy", json.loads(done.stdout)["skipped"])

    @unittest.skipUnless(HAVE_NUMPY, "needs NumPy")
    def test_broken_compiler_is_skipped(self):
        for module in MODULES:
            with self.subTest(module=module):
                done = run("-m", f"zeroulp.{module}", "--cpu-only", CC="/usr/bin/false")
                self.assertEqual(done.returncode, 2, done.stderr)
                self.assertIn("skipped", json.loads(done.stdout))


if __name__ == "__main__":
    unittest.main()
