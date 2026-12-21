"""Offline contract regression for the public entry point."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

PROBE = "import os,io,contextlib,json\nos.environ['CC']='/usr/bin/false'\nfrom zeroulp import replay_proof as r\nwith contextlib.redirect_stdout(io.StringIO())as out,contextlib.redirect_stderr(io.StringIO()):\n    try:s=r.main(['--cpu-only'])\n    except RuntimeError as err:\n        assert 'C99 build failed' in str(err)\n        s='uncaught'\nprint(json.dumps([s,'skipped'in out.getvalue()]))\n"
EXPECTED = [2, True]


class EntryPointRegression(unittest.TestCase):
    def test_contract(self):
        outcome = subprocess.run(
            [sys.executable, "-B", "-c", PROBE],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=45,
        )
        self.assertEqual(outcome.returncode, 0, outcome.stderr)
        self.assertEqual(json.loads(outcome.stdout), EXPECTED)


if __name__ == "__main__":
    unittest.main()
