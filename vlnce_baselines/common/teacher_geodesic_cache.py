"""Exact per-rollout cache for training teacher geodesic queries.

One cache instance spans one rollout only. Habitat's auto-reset is disabled in
that interval, so each environment keeps the same scene, goal, and navmesh.
The caller must create a fresh instance after resetting the environments.
"""

import math


class RolloutGeodesicCache:
    def __init__(self, num_envs):
        if not isinstance(num_envs, int) or num_envs <= 0:
            raise ValueError("num_envs must be a positive integer")
        self._values = [{} for _ in range(num_envs)]
        self.hits = 0
        self.misses = 0

    def distances(self, env_index, positions, query):
        """Return distances in input order, querying each new position once.

        The original position object is passed to ``query`` on a miss. Cached
        values are returned unchanged, without casting or rounding. Nonfinite
        positions bypass caching, preserving the original query behavior.
        """
        values = self._values[env_index]
        output = []
        for position in positions:
            key = tuple(float(component) for component in position)
            if not all(math.isfinite(component) for component in key):
                output.append(query(position))
                self.misses += 1
            elif key in values:
                output.append(values[key])
                self.hits += 1
            else:
                result = query(position)
                values[key] = result
                output.append(result)
                self.misses += 1
        return output
