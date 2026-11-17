"""Standalone 3D kinematic UAV obstacle-avoidance environment.

This is a course-project simulator, not a reproduction of AirSim physics or
the original paper's stereo-camera perception pipeline.
"""
from dataclasses import dataclass
import math
import numpy as np

@dataclass
class BoxObstacle:
    center: tuple
    half_size: tuple

class UAVObstacleEnv:
    def __init__(self, dt=1.0, max_steps=500, world_size=(30.0, 20.0, 8.0),
                 collision_radius=0.25, seed=7):
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.world_size = np.array(world_size, dtype=float)
        # World coordinates: x in [0, 30], y in [-10, 10], z in [0, 8].
        self.world_min = np.array([0.0, -self.world_size[1] / 2.0, 0.0])
        self.world_max = np.array([self.world_size[0], self.world_size[1] / 2.0,
                                   self.world_size[2]])
        self.collision_radius = float(collision_radius)
        self.rng = np.random.default_rng(seed)
        self.obstacles = [
            BoxObstacle((7.0, 0.0, 2.0), (0.8, 2.0, 2.0)),
            BoxObstacle((12.0, 3.0, 3.0), (1.0, 0.8, 3.0)),
            BoxObstacle((17.0, -3.0, 2.0), (0.8, 2.0, 2.0)),
            BoxObstacle((22.0, 2.5, 3.0), (1.0, 1.0, 3.0)),
            BoxObstacle((10.0, -5.0, 1.5), (1.0, 1.0, 1.5)),
            BoxObstacle((20.0, -5.0, 1.5), (1.0, 1.0, 1.5)),
        ]
        # Ten actions: two speed commands and eight steering commands.
        # Steering actions use the faster nominal speed.
        self.actions = {
            0: ("forward_slow", 0.6, 0.0, 0.0),
            1: ("forward_fast", 1.2, 0.0, 0.0),
            2: ("yaw_left", 1.2, math.pi/6, 0.0),
            3: ("yaw_right", 1.2, -math.pi/6, 0.0),
            4: ("climb", 1.2, 0.0, 0.5),
            5: ("descend", 1.2, 0.0, -0.5),
            6: ("climb_left", 1.2, math.pi/6, 0.5),
            7: ("climb_right", 1.2, -math.pi/6, 0.5),
            8: ("descend_left", 1.2, math.pi/6, -0.5),
            9: ("descend_right", 1.2, -math.pi/6, -0.5),
        }
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.position = np.array([1.0, 0.0, 2.0], dtype=float)
        self.yaw = 0.0
        self.steps = 0
        self.done = False
        self.path = [self.position.copy()]
        self.total_reward = 0.0
        return self._observation()

    def _point_box_distance(self, point, obstacle):
        c = np.asarray(obstacle.center)
        h = np.asarray(obstacle.half_size)
        closest = np.maximum(c - h, np.minimum(point, c + h))
        return float(np.linalg.norm(point - closest))

    def _collides(self, point):
        if np.any(point < self.world_min + self.collision_radius) or np.any(
            point > self.world_max - self.collision_radius
        ):
            return True
        return any(self._point_box_distance(point, ob) <= self.collision_radius
                   for ob in self.obstacles)

    def _clearance(self):
        distances = [self._point_box_distance(self.position, ob)
                     for ob in self.obstacles]
        return max(0.0, min(distances) - self.collision_radius)

    def _ray_distance(self, angle_offset, max_range=10.0):
        # Horizontal range-finder approximation in the UAV's XY plane.
        angle = self.yaw + angle_offset
        direction = np.array([math.cos(angle), math.sin(angle), 0.0])
        best = max_range
        for r in np.linspace(0.25, max_range, 40):
            p = self.position + r * direction
            if self._collides(p):
                best = float(r)
                break
        return best / max_range

    def _observation(self):
        # Compact state: normalized position, heading, and five forward sectors.
        normalized = (self.position - self.world_min) / (self.world_max - self.world_min)
        x, y, z = normalized
        rays = [self._ray_distance(a) for a in
                (-math.pi/2, -math.pi/4, 0.0, math.pi/4, math.pi/2)]
        return np.asarray([x, y, z, math.sin(self.yaw), math.cos(self.yaw), *rays],
                          dtype=np.float32)

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode is finished. Call reset() before step().")
        if int(action) not in self.actions:
            raise ValueError("Action must be an integer from 0 through 9.")

        name, speed, yaw_rate, vz = self.actions[int(action)]
        old_position = self.position.copy()
        self.yaw = (self.yaw + yaw_rate * self.dt + math.pi) % (2*math.pi) - math.pi
        proposed = self.position + np.array([
            speed * math.cos(self.yaw) * self.dt,
            speed * math.sin(self.yaw) * self.dt,
            vz * self.dt
        ])
        # Keep the vehicle inside the flight volume; touching the boundary is terminal.
        collision = self._collides(proposed)
        if not collision:
            self.position = proposed

        self.steps += 1
        forward_progress = float(self.position[0] - old_position[0])
        clearance = self._clearance()
        # Transparent, simulator-specific shaping. Collision penalty matches paper.
        reward = forward_progress + 0.15 * min(clearance, 3.0)
        if collision:
            reward = -10.0
        self.done = collision or self.steps >= self.max_steps
        self.total_reward += reward
        self.path.append(self.position.copy())

        info = {
            "action_name": name,
            "collision": collision,
            "clearance": clearance,
            "steps": self.steps,
            "total_reward": self.total_reward,
            "termination": "collision" if collision else
                           ("time_limit" if self.steps >= self.max_steps else "running")
        }
        return self._observation(), float(reward), self.done, info

    def obstacle_geometry(self):
        return self.obstacles
