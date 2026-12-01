"""Behavior checks for goal-blind termination and return-node scoring."""

import math
from pathlib import Path
import sys
import unittest

# Import the pure helper directly so this test does not initialize Habitat or
# accidentally resolve a different VLN-CE checkout on the host's sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vlnce_baselines" / "common"))
from stop_policy import choose_stop_node, should_early_stop, stop_score


class StopPolicyTests(unittest.TestCase):
    def test_probability_mode_reproduces_original_selection(self):
        scores = {
            "first": stop_score(0.41, -0.2, 0.3),
            "second": stop_score(0.68, 0.4, 0.1),
            "third": stop_score(0.52, 0.2, 0.0),
        }
        self.assertEqual(choose_stop_node(scores), "second")
        self.assertEqual(choose_stop_node({"first": 0.5, "second": 0.5}), "first")

    def test_margin_avoids_candidate_count_bias_and_forced_stop(self):
        # The same STOP versus strongest-continuation logits have the same
        # margin despite extra low-scoring continuation candidates.
        score_a = stop_score(0.72, 2.0, 1.0, mode="margin")
        score_b = stop_score(0.54, 2.0, 1.0, mode="margin")
        self.assertEqual(score_a, score_b)
        self.assertEqual(score_a, 1.0)
        forced = stop_score(1.0, 2.0, -math.inf, mode="margin")
        self.assertEqual(forced, -math.inf)
        self.assertEqual(choose_stop_node({"earlier": score_a, "forced": forced}), "earlier")

    def test_return_distance_can_change_node_choice(self):
        scores = {"far": 0.8, "near": 0.7}
        distances = {"far": 8.0, "near": 1.0}
        self.assertEqual(choose_stop_node(scores), "far")
        self.assertEqual(choose_stop_node(scores, distances, 0.02), "near")

    def test_early_stop_is_disabled_by_default_and_respects_minimum_steps(self):
        self.assertFalse(should_early_stop([0.8, 0.9]))
        self.assertFalse(should_early_stop([-0.1, -0.2], min_steps=3, tau_early=-0.3))
        self.assertTrue(should_early_stop([-0.4, -0.2, -0.1], min_steps=3, tau_early=-0.2))

    def test_peak_rule_requires_sustained_decline(self):
        settings = {"peak_threshold": -0.1, "patience": 2, "drop": 0.3}
        self.assertFalse(should_early_stop([-0.6, 0.2, -0.2], **settings))
        self.assertTrue(should_early_stop([-0.6, 0.2, -0.2, -0.3], **settings))
        self.assertFalse(should_early_stop([-0.6, 0.2, -0.2, 0.1], **settings))

    def test_invalid_inputs_fail_explicitly(self):
        with self.assertRaises(ValueError):
            stop_score(float("nan"), 0.0, 0.0)
        with self.assertRaises(ValueError):
            stop_score(0.5, 0.0, 0.0, mode="unknown")
        with self.assertRaises(ValueError):
            choose_stop_node({})
        with self.assertRaises(ValueError):
            choose_stop_node({"a": 0.5}, distance_penalty=0.1)
        with self.assertRaises(KeyError):
            choose_stop_node({"a": 0.5}, {"b": 1.0}, distance_penalty=0.1)
        with self.assertRaises(ValueError):
            should_early_stop([0.1], peak_threshold=0.0)
        with self.assertRaises(ValueError):
            should_early_stop([float("nan")], tau_early=0.0)


if __name__ == "__main__":
    unittest.main()
