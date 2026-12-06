"""Synthetic tests only; no actual C:U claims."""
import unittest

from cuneural.horizontal_frontier import HorizontalFrontier


class HorizontalFrontierTests(unittest.TestCase):
    def setUp(self):
        self.t = HorizontalFrontier(quantum=2, max_delta=10, max_paid_cells=4)
        self.t.begin("one", 100, verified=True, fresh_reset=True)

    def sample(self, i, x, verified=True):
        return self.t.observe("one", i, x, verified=verified)

    def test_wall_and_jitter(self):
        for i, x in enumerate([100, 101, 100.5, 100, 101.9], 1):
            s = self.sample(i, x)
            self.assertEqual(s.paid_cells, 0)
            self.assertEqual(s.stagnant_samples, i)

    def test_both_directions_and_revisits(self):
        self.assertEqual(self.sample(1, 104).paid_cells, 2)
        self.assertEqual(self.sample(2, 100).paid_cells, 0)
        self.assertEqual(self.sample(3, 96).paid_cells, 2)
        self.assertEqual(self.sample(4, 104).paid_cells, 0)
        s = self.sample(5, 108)
        self.assertEqual((s.new_cells, s.paid_cells, s.total_paid), (2, 0, 4))

    def test_missing_latches(self):
        self.assertFalse(self.sample(1, None).valid)
        self.assertFalse(self.sample(2, 104).valid)
        self.t.begin("two", 104, verified=True, fresh_reset=True)
        self.assertEqual(self.t.observe("two", 1, 106, verified=True).paid_cells, 1)

    def test_stale_and_gap_latch(self):
        self.assertTrue(self.sample(1, 102).valid)
        self.assertFalse(self.sample(1, 104).valid)
        self.assertFalse(self.sample(2, 104).valid)
        self.t.begin("two", 100, verified=True, fresh_reset=True)
        self.assertFalse(self.t.observe("two", 2, 104, verified=True).valid)

    def test_unverified_and_teleport(self):
        self.assertFalse(self.sample(1, 104, False).valid)
        self.t.begin("two", 100, verified=True, fresh_reset=True)
        self.assertFalse(self.t.observe("two", 1, 120, verified=True).valid)

    def test_reset_cannot_refarm_same_id(self):
        with self.assertRaises(ValueError):
            self.t.begin("one", 100, verified=True, fresh_reset=True)
        with self.assertRaises(ValueError):
            self.t.begin("two", 100, verified=True, fresh_reset=False)

    def test_invalid_inputs(self):
        for x in (float("nan"), float("inf"), True, "100"):
            t = HorizontalFrontier(quantum=2, max_delta=10, max_paid_cells=4)
            with self.assertRaises(ValueError):
                t.begin("one", x, verified=True, fresh_reset=True)
        with self.assertRaises(ValueError):
            HorizontalFrontier(quantum=0, max_delta=10, max_paid_cells=4)

    def test_wrong_episode(self):
        self.assertFalse(self.t.observe("other", 1, 102, verified=True).valid)


if __name__ == "__main__":
    unittest.main()
