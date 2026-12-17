"""Tests for the shard claims used by `pipeline/extract.py --dynamic`.

Authors: Atharva Keskar, Romit Basak, Darshan Kedari
Date: 2026-11-27
CS 7170 Advanced Perception
"""

import multiprocessing as mp
import os
import sys
import tempfile
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
from extract import claim_shard


def _grab(args):
    """Worker for the race test: try to claim every shard and return the ones this process got."""
    qdir, n, wid = args
    return [k for k in range(n) if claim_shard(os.path.join(qdir, f"{k:06d}"), 1800, f"w{wid}")]


class ClaimTests(unittest.TestCase):
    def setUp(self):
        """Create an isolated temporary directory for the test fixtures."""
        self.dir = tempfile.TemporaryDirectory()
        self.base = os.path.join(self.dir.name, "000007")

    def tearDown(self):
        """Release the temporary fixtures after each test."""
        self.dir.cleanup()

    def test_first_claim_wins_and_second_fails(self):
        """Only one worker can hold a fresh claim."""
        self.assertTrue(claim_shard(self.base, 1800, "a"))
        self.assertFalse(claim_shard(self.base, 1800, "b"))
        with open(self.base + ".claim") as f:
            self.assertEqual(f.read(), "a")

    def test_finished_shard_is_never_claimed(self):
        """A shard with a .done file is skipped and leaves no claim behind."""
        open(self.base + ".done", "w").close()
        self.assertFalse(claim_shard(self.base, 1800, "a"))
        self.assertFalse(os.path.exists(self.base + ".claim"))

    def test_stale_claim_is_taken_over(self):
        """A claim older than the stale limit, left by a killed worker, goes to the next worker."""
        self.assertTrue(claim_shard(self.base, 1800, "dead"))
        old = time.time() - 3600
        os.utime(self.base + ".claim", (old, old))
        self.assertTrue(claim_shard(self.base, 1800, "b"))
        with open(self.base + ".claim") as f:
            self.assertEqual(f.read(), "b")
        self.assertEqual([p for p in os.listdir(self.dir.name) if "stale" in p], [])

    def test_racing_workers_claim_each_shard_once(self):
        """Eight processes racing over the same 40 shards claim every shard exactly once."""
        with mp.get_context("spawn").Pool(8) as pool:
            got = pool.map(_grab, [(self.dir.name, 40, w) for w in range(8)])
        flat = sorted(k for g in got for k in g)
        self.assertEqual(flat, list(range(40)))


if __name__ == "__main__":
    unittest.main()
