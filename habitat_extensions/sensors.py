from typing import Any, Dict
import torch
import numpy as np
from gym import spaces
from habitat.config import Config
from habitat.core.registry import registry
from habitat.core.simulator import Observations, Sensor, SensorTypes, Simulator
from habitat.sims.habitat_simulator.actions import HabitatSimActions
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
import os
from habitat_extensions.shortest_path_follower import (
    ShortestPathFollowerCompat,
)
from habitat_extensions.task import VLNExtendedEpisode
from habitat.tasks.nav.nav import HeadingSensor
import torch.nn.functional as F
from functools import lru_cache

@registry.register_sensor(name="GlobalGPSSensor")
class GlobalGPSSensor(Sensor):
    r"""The agents current location in the global coordinate frame

    Args:
        sim: reference to the simulator for calculating task observations.
        config: Contains the DIMENSIONALITY field for the number of dimensions
                to express the agents position
    Attributes:
        _dimensionality: number of dimensions used to specify the agents position
    """

    cls_uuid: str = "globalgps"

    def __init__(
        self, sim: Simulator, config: Config, *args: Any, **kwargs: Any
    ):
        self._sim = sim
        self._dimensionality = getattr(config, "DIMENSIONALITY", 2)
        assert self._dimensionality in [2, 3]
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any):
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.POSITION

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(
            low=np.finfo(np.float32).min,
            high=np.finfo(np.float32).max,
            shape=(self._dimensionality,),
            dtype=np.float32,
        )

    def get_observation(self, *args: Any, **kwargs: Any):
        return self._sim.get_agent_state().position.astype(np.float32)


@registry.register_sensor(name="OrienSensor")
class OrienSensor(HeadingSensor):
    cls_uuid: str = "orientation"
    def get_observation(
        self, observations, episode, *args: Any, **kwargs: Any
    ):
        agent_state = self._sim.get_agent_state()
        rotation_world_agent = agent_state.rotation
        res = np.array([*(rotation_world_agent.imag),rotation_world_agent.real])
        return res


@registry.register_sensor
class ShortestPathSensor(Sensor):
    r"""Sensor for observing the action to take that follows the shortest path
    to the goal.

    Args:
        sim: reference to the simulator for calculating task observations.
        config: config for the sensor.
    """

    cls_uuid: str = "shortest_path_sensor"

    def __init__(
        self, sim: Simulator, config: Config, *args: Any, **kwargs: Any
    ):
        super().__init__(config=config)
        if config.USE_ORIGINAL_FOLLOWER:
            self.follower = ShortestPathFollowerCompat(
                sim, config.GOAL_RADIUS, return_one_hot=False
            )
            self.follower.mode = "geodesic_path"
        else:
            self.follower = ShortestPathFollower(
                sim, config.GOAL_RADIUS, return_one_hot=False
            )
        # self._sim = sim
    def _get_uuid(self, *args: Any, **kwargs: Any):
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.TACTILE

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(low=0.0, high=100, shape=(1,), dtype=np.float)

    def get_observation(self, *args: Any, episode, **kwargs: Any):
        best_action = self.follower.get_next_action(episode.goals[0].position)
        return np.array(
            [
                best_action
                if best_action is not None
                else HabitatSimActions.STOP
            ]
        )


@registry.register_sensor
class VLNOracleProgressSensor(Sensor):
    r"""Sensor for observing how much progress has been made towards the goal.

    Args:
        sim: reference to the simulator for calculating task observations.
        config: config for the sensor.
    """

    cls_uuid: str = "progress"

    def __init__(
        self, sim: Simulator, config: Config, *args: Any, **kwargs: Any
    ):
        self._sim = sim
        super().__init__(config=config)

    def _get_uuid(self, *args: Any, **kwargs: Any):
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        # TODO: what is the correct sensor type?
        return SensorTypes.MEASUREMENT

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(low=0.0, high=1.0, shape=(1,), dtype=np.float)

    def get_observation(
        self, observations, *args: Any, episode, **kwargs: Any
    ):
        current_position = self._sim.get_agent_state().position.tolist()

        distance_to_target = self._sim.geodesic_distance(
            current_position, episode.goals[0].position
        )


        if "geodesic_distance" not in episode.info.keys():
            distance_from_start = self._sim.geodesic_distance(
                episode.start_position, episode.goals[0].position
            )
            episode.info["geodesic_distance"] = distance_from_start

        distance_from_start = episode.info["geodesic_distance"]

        progress =  (distance_from_start - distance_to_target) / distance_from_start

        return np.array(progress, dtype = np.float32)


@registry.register_sensor
class RxRInstructionSensor(Sensor):

    cls_uuid: str = "rxr_instruction"

    def __init__(
        self, sim: Simulator, config: Config, *args: Any, **kwargs: Any
    ):
        # self.max_text_len = config.max_text_len
        # self.features_path = config.features_path
        # super().__init__(config=config)
        self.uuid = "instruction"
        self.observation_space = spaces.Discrete(0)

    def _get_uuid(self, *args: Any, **kwargs: Any) -> str:
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.MEASUREMENT

    # def _get_observation_space(self, *args: Any, **kwargs: Any):
    #     return spaces.Box(
    #         low=np.finfo(np.float32).min,
    #         high=np.finfo(np.float32).max,
    #         shape=(512, 768),
    #         dtype=np.float32,
    #     )

    def get_observation(
        self,
        observations: Dict[str, "Observations"],
        episode: VLNExtendedEpisode,
        **kwargs,
    ):
        return {
            "text": episode.instruction.instruction_text,
            "tokens": episode.instruction.instruction_tokens,
            "trajectory_id": episode.trajectory_id
        }
        # features = np.load(
        #     self.features_path.format(
        #         split=episode.instruction.split,
        #         id=int(episode.instruction.instruction_id),
        #         lang=episode.instruction.language.split("-")[0],
        #     ),
        # )
        # feats = np.zeros((self.max_text_len, 768), dtype=np.float32)
        # s = features["features"].shape
        # feats[: s[0], : s[1]] = features["features"][:self.max_text_len,:768]
        # return feats

@registry.register_sensor(name="Semantic40Sensor")
class Semantic40Sensor(Sensor):
    """ """

    cls_uuid: str = "semantic40"

    def __init__(
        self, sim: Simulator, config: Config, *args: Any, **kwargs: Any
    ):
        self._sim = sim
        self._dimensionality = getattr(config, "DIMENSIONALITY", 4)
        super().__init__(config=config)

        self.use_fine = ["appliances", "furniture"]
        self.object_whitelist = [
            'void/misc',
            'floor',
            'floor',
            'chair',
            'door',
            'table',
            'floor',
            'cabinet',
            'floor',
            'floor',
            'sofa',
            'bed',
            'curtain',
            'chest_of_drawers',
            'floor',
            'sink',
            'stairs',
            'floor',
            'toilet',
            'stool',
            'towel',
            'floor',
            'tv_monitor',
            'shower',
            'column',
            'bathtub',
            'counter',
            'fireplace',
            'floor',
            'floor',
            'floor',
            'shelving',
            'blinds',
            'floor',
            'seating',
            'board_panel',
            'furniture',
            'floor',
            'floor',
            'floor',
        ]

    def _get_uuid(self, *args: Any, **kwargs: Any):
        return self.cls_uuid

    def _get_sensor_type(self, *args: Any, **kwargs: Any):
        return SensorTypes.POSITION

    def _get_observation_space(self, *args: Any, **kwargs: Any):
        return spaces.Box(
            low=np.finfo(np.float32).min,
            high=np.finfo(np.float32).max,
            shape=(self._dimensionality,),
            dtype=np.float32,
        )

    @lru_cache(maxsize=1)
    def get_objects_in_house(self, semantic_annotations):
        # semantic_annotations = self._sim.semantic_annotations()
        objects = {
            int(o.id.split("_")[-1]): o
            for o in semantic_annotations.objects
            if o is not None
        }
        return objects

    def render_semantic_40cat(self, buf):
        out = np.zeros_like(buf, dtype=np.uint8)  # class 0 -> void
        object_ids = np.unique(buf)
        for oid in object_ids:
            obj = self.all_objects[oid]
            object_name = obj.category.name(mapping="mpcat40")
            if object_name in self.use_fine:
                object_name = obj.category.name(mapping="raw")
            if object_name in self.object_whitelist:
                object_index = self.object_whitelist.index(object_name) #+ 1
                out[buf == oid] = object_index
        return out

    def get_observation(
        self,
        observations,
        *args: Any,
        **kwargs: Any,
    ):
        self.all_objects = self.get_objects_in_house(
            self._sim.semantic_annotations()
        )
        pano_sems_i = []
        semantic40 = self.render_semantic_40cat(observations["semantic"])
        #semantic40 = np.expand_dims(semantic40, 2)
        pano_sems_i.append(semantic40)
        for k in range(30, 360, 30):
            semantic40 = self.render_semantic_40cat(observations['semantic_%s'%k])
            #semantic40 = np.expand_dims(semantic40, 2)
            pano_sems_i.append(semantic40)
        pano_sems_i = np.array(pano_sems_i)        
        
        return pano_sems_i