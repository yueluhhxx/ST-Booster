"""Local behaviour tests for optional motion-aware evaluation control."""

import ast
import importlib.util
import math
from pathlib import Path
import random
import unittest
from types import SimpleNamespace

import numpy as np


SOURCE = Path(__file__).resolve().parents[1]
HELPER = SOURCE / "vlnce_baselines/common/motion_reselection.py"
ENVIRONMENT = SOURCE / "vlnce_baselines/common/environments.py"
spec = importlib.util.spec_from_file_location("motion_reselection", HELPER)
helpers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helpers)

# Execute only the methods under test; importing Habitat would require a GPU
# simulator and unrelated project dependencies.
tree = ast.parse(ENVIRONMENT.read_text())
env_class = next(
    node for node in tree.body
    if isinstance(node, ast.ClassDef) and node.name == "VLNCEDaggerEnv"
)
methods = [
    node for node in env_class.body
    if isinstance(node, ast.FunctionDef)
    and node.name in ("motion_step_control", "step")
]
module = ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[]))


class Actions:
    MOVE_FORWARD = "forward"


namespace = {
    "np": np,
    "math": math,
    "random": random,
    "HabitatSimActions": Actions,
    "heading_from_quaternion": lambda _: 0.0,
    "calculate_vp_rel_pos": lambda start, target, heading: (
        0.0, float(np.linalg.norm((np.asarray(target) - np.asarray(start))[[0, 2]]))
    ),
}
exec(compile(module, str(ENVIRONMENT), "exec"), namespace)


class FakeGraph:
    def __init__(self):
        self.node_pos = {"0": [0, 0, 0], "1": [1, 0, 0], "2": [2, 0, 0]}
        self.ghost_pos = {"g1": [1, 0, 0], "g2": [2, 0, 0]}
        self.deleted = []

    def delete_ghost(self, ghost):
        self.deleted.append(ghost)
        del self.ghost_pos[ghost]


class FakeSim:
    def __init__(self, movements=()):
        self.position = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.movements = list(movements)
        self.previous_step_collided = False
        self.agent = SimpleNamespace(agent_config=SimpleNamespace(
            action_space={Actions.MOVE_FORWARD: SimpleNamespace(
                actuation=SimpleNamespace(amount=0.25)
            )}
        ))

    def get_agent(self, index):
        assert index == 0
        return self.agent

    def get_agent_state(self):
        return SimpleNamespace(position=self.position.copy(), rotation=0)


class MotionHarness:
    motion_step_control = namespace["motion_step_control"]

    def __init__(self, movements):
        self._env = SimpleNamespace(sim=FakeSim(movements))
        self.forward_count = 0

    def turn(self, angle, vis_info):
        pass

    def wrap_act(self, action, vis_info):
        self.forward_count += 1
        delta, collided = self._env.sim.movements.pop(0)
        self._env.sim.position += np.asarray(delta, dtype=np.float32)
        self._env.sim.previous_step_collided = collided


class StepHarness:
    step = namespace["step"]
    video_option = False

    def __init__(self, outcomes):
        self._env = SimpleNamespace(sim=FakeSim())
        self.outcomes = list(outcomes)
        self.teleported = []

    def teleport(self, position):
        self.teleported.append(position)
        self._env.sim.position = np.asarray(position, dtype=np.float32)

    def get_observation_at(self, position, rotation):
        return {"position": list(position)}

    def motion_step_control(self, position, tryout, vis_info):
        return {"outcome": self.outcomes.pop(0)}

    def get_reward(self, observations):
        return 0.0

    def get_done(self, observations):
        return False

    def get_info(self, observations):
        return {"metric": 1.0}


def action():
    attempts = [
        {"front_vp": "1", "front_pos": [1, 0, 0], "ghost_vp": "g1",
         "ghost_pos": [1.5, 0, 0], "back_path": None, "tryout": True},
        {"front_vp": "2", "front_pos": [2, 0, 0], "ghost_vp": "g2",
         "ghost_pos": [2.5, 0, 0], "back_path": None, "tryout": True},
    ]
    return {"act": 4, "cur_vp": "0", "motion_reselection": True,
            "attempts": attempts}


class MotionReselectionTest(unittest.TestCase):
    def test_retry_candidate_comes_only_from_finite_ghost_logits(self):
        indices = helpers.ranked_ghost_attempts(
            2, [None, "0", "g1", "g2", "g3"],
            [100, 99, 1.0, 3.0, float("nan")]
        )
        self.assertEqual(indices, [2, 3])

    def test_sliding_collision_with_real_motion_does_not_trigger_tryout(self):
        harness = MotionHarness([([0.25, 0, 0], True)] * 4)
        result = harness.motion_step_control([1, 0, 0], True, None)
        self.assertEqual(result["outcome"], "reached")
        self.assertFalse(result["tryout_started"])
        self.assertEqual(result["collision_count"], 4)
        self.assertEqual(harness.forward_count, 4)

    def test_stationary_blocked_target_is_trapped_only_after_tryout(self):
        harness = MotionHarness([([0, 0, 0], True)] * 7)
        result = harness.motion_step_control([1, 0, 0], True, None)
        self.assertEqual(result["outcome"], "trapped")
        self.assertEqual(result["tryout_probe_count"], 6)
        self.assertEqual(harness.forward_count, 7)

    def test_secondary_runs_only_after_confirmed_trap(self):
        trapped = StepHarness(["trapped", "progressed"])
        _, _, _, info = trapped.step(action(), None)
        self.assertEqual(info["reselection"]["attempted_ghosts"], ["g1", "g2"])
        self.assertEqual(info["reselection"]["last_front_vp"], "2")
        self.assertEqual(len(trapped.teleported), 2)

        moving = StepHarness(["progressed"])
        _, _, _, info = moving.step(action(), None)
        self.assertEqual(info["reselection"]["attempted_ghosts"], ["g1"])
        self.assertEqual(info["reselection"]["last_front_vp"], "1")
        self.assertEqual(len(moving.teleported), 1)

    def test_both_maps_commit_only_executed_targets(self):
        first, value = FakeGraph(), FakeGraph()
        result = {"last_front_vp": "2", "attempted_ghosts": ["g1", "g2"]}
        self.assertEqual(helpers.commit_attempts([first, value], result), "2")
        self.assertEqual(first.deleted, ["g1", "g2"])
        self.assertEqual(value.deleted, ["g1", "g2"])
        self.assertEqual(first.ghost_pos, value.ghost_pos)

    def test_invalid_anchor_fails_before_mutating_either_map(self):
        first, value = FakeGraph(), FakeGraph()
        with self.assertRaises(ValueError):
            helpers.commit_attempts(
                [first, value], {"last_front_vp": "unknown", "attempted_ghosts": ["g1"]}
            )
        self.assertEqual(first.deleted, [])
        self.assertEqual(value.deleted, [])


if __name__ == "__main__":
    unittest.main()
