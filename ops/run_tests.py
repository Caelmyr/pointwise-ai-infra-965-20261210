#!/usr/bin/env python3
"""Run the QuarryBench regression suite from any working directory.

Plain ``python3 -I -m unittest discover`` cannot see ``src/`` or the shared
``tests/_corpus.py`` helper because isolated mode drops environment and
implicit paths.  This runner anchors both directories itself, so it works from
a clean working directory with the Python 3.11 standard library only:

    python3 -I ops/run_tests.py
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))

if __name__ == '__main__':
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / 'tests'), pattern='test_*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
