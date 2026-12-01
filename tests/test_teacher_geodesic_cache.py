"""CPU-only equivalence checks for the staged training teacher cache."""

import random
import struct
import unittest

import sys
from pathlib import Path

import numpy as np

# Import the pure helper directly so this test does not initialize Habitat.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vlnce_baselines" / "common"))
from teacher_geodesic_cache import RolloutGeodesicCache  # noqa: E402


class MockEnvironment:
    def __init__(self, values):
        self.values = values
        self.calls = []

    def call_at(self, env_index, method, payload):
        assert method == "point_dist_to_goal"
        position = payload["pos"]
        self.calls.append((env_index, position))
        return self.values[env_index][tuple(float(x) for x in position)]


def run_teacher_sequence(environment, use_cache, seed=17):
    # The first two ghosts have multiple observations; the teacher chooses
    # among them randomly on every step, as GraphMap.ghost_real_pos does.
    ghosts = [
        {"g0": [(1.0, 0.0, 2.0), (1.5, 0.0, 2.0)],
         "g1": [(2.0, 0.0, 1.0)], "g2": [(1.0, 0.0, 2.0)]},
        {"g0": [(1.0, 0.0, 2.0)], "g1": [(2.0, 0.0, 1.0)]},
    ]
    cache = RolloutGeodesicCache(2) if use_cache else None
    random.seed(seed)
    actions = []
    distances = []
    for _ in range(15):
        for env_index, ghost_positions in enumerate(ghosts):
            selected = [(name, random.choice(positions))
                        for name, positions in ghost_positions.items()]
            positions = [position for _, position in selected]
            if cache is None:
                values = [environment.call_at(
                    env_index, "point_dist_to_goal", {"pos": position}
                ) for position in positions]
            else:
                values = cache.distances(
                    env_index, positions,
                    lambda position: environment.call_at(
                        env_index, "point_dist_to_goal", {"pos": position}
                    ),
                )
            actions.append(int(np.argmin(values)))
            distances.extend(values)
    return actions, distances, random.getstate(), cache


class TeacherGeodesicCacheTests(unittest.TestCase):
    def setUp(self):
        # Same coordinates can have different distances in distinct scenes.
        self.values = [
            {(1.0, 0.0, 2.0): np.float64(4.125),
             (1.5, 0.0, 2.0): np.float64(4.0),
             (2.0, 0.0, 1.0): np.float64(4.0)},
            {(1.0, 0.0, 2.0): np.float64(9.5),
             (2.0, 0.0, 1.0): np.float64(2.125)},
        ]

    def test_teacher_labels_random_state_and_distances_match(self):
        baseline_env = MockEnvironment(self.values)
        cached_env = MockEnvironment(self.values)
        baseline = run_teacher_sequence(baseline_env, False)
        cached = run_teacher_sequence(cached_env, True)
        self.assertEqual(baseline[0], cached[0])
        self.assertEqual(baseline[2], cached[2])
        self.assertEqual(
            [struct.pack("!d", float(x)) for x in baseline[1]],
            [struct.pack("!d", float(x)) for x in cached[1]],
        )
        self.assertEqual(len(baseline_env.calls), 75)
        self.assertEqual(len(cached_env.calls), 5)
        self.assertEqual((cached[3].hits, cached[3].misses), (70, 5))

    def test_environment_isolation_and_rollout_reset(self):
        first_env = MockEnvironment(self.values)
        _, distances, _, cache = run_teacher_sequence(first_env, True)
        self.assertIn(np.float64(9.5), distances)
        self.assertEqual(cache.misses, 5)
        # A fresh rollout after reset must query the new goal again.
        new_goal = [{(1.0, 0.0, 2.0): np.float64(1.0),
                     (1.5, 0.0, 2.0): np.float64(1.5),
                     (2.0, 0.0, 1.0): np.float64(2.0)}, self.values[1]]
        later_env = MockEnvironment(new_goal)
        _, later_distances, _, later_cache = run_teacher_sequence(later_env, True)
        self.assertIn(np.float64(1.0), later_distances)
        self.assertEqual(later_cache.misses, 5)

    def test_nonfinite_position_is_not_cached(self):
        cache = RolloutGeodesicCache(1)
        calls = []
        def query(position):
            calls.append(position)
            return 7.0
        values = cache.distances(0, [(float("nan"), 0, 0)] * 2, query)
        self.assertEqual(values, [7.0, 7.0])
        self.assertEqual((cache.hits, cache.misses, len(calls)), (0, 2, 2))


if __name__ == "__main__":
    unittest.main()
