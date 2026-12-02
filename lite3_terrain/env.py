"""Couple an on-body camera and a local target to a simulated floating-base Lite3."""

import math
import numpy as np
import mujoco

from .robot import Lite3Robot
from .terrain import DepthCamera, make_scene


class WalkEnv:
    def __init__(self, scene, seed, mode="test", *, scene_factory=None):
        self.seed = seed
        factory = make_scene if scene_factory is None else scene_factory
        self.scene = factory(scene, seed, heldout=mode == "test")
        # The goal tolerance must lie beyond the final physical paving seam.
        if self.scene.case == "sidewalk":
            self.scene.goal = (
                max(self.scene.goal[0], self.scene.feature_end_x + 0.55),
                self.scene.goal[1],
            )
        self.robot = Lite3Robot(self.scene)
        self.t = 0.0
        self.camera = DepthCamera(
            self.robot.model, self.robot.data, self.scene, np.random.default_rng(seed + 7853)
        )
        self.dt = self.robot.dt * 9
        model = self.robot.model
        self.feet = [
            i
            for i in range(model.ngeom)
            if "foot" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").lower()
            and (model.geom_contype[i] or model.geom_conaffinity[i])
        ]
        self.body = model.body("TORSO").id

    def reset(self):
        self.t = 0.0
        self.camera = DepthCamera(
            self.robot.model, self.robot.data, self.scene, np.random.default_rng(self.seed + 7853)
        )
        self.robot.reset(seed=self.seed, start_pose=(*self.scene.start[:2], self.scene.heading))
        return self._observe()

    def _observe(self):
        data = self.robot.data
        rot = data.xmat[self.body].reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        xy = data.xpos[self.body, :2]
        vec = np.asarray(self.scene.goal[:2]) - xy
        angle = math.atan2(vec[1], vec[0]) - yaw
        depth, valid = self.camera.capture(self.t)
        return dict(
            depth=depth,
            valid=valid,
            pitch=math.asin(float(np.clip(-rot[2, 0], -1, 1))),
            roll=math.atan2(rot[2, 1], rot[2, 2]),
            bearing=math.atan2(math.sin(angle), math.cos(angle)),
            distance=float(np.linalg.norm(vec)),
            speed=float(np.linalg.norm(data.qvel[:2])),
            yaw_rate=float(rot[2] @ data.qvel[3:6]),
            t=self.t,
        )

    def _front_x(self):
        model, data = self.robot.model, self.robot.data
        # Front-most projected corner of the trunk, plus the physical foot spheres.
        mat = data.xmat[self.body].reshape(3, 3)
        front = data.xpos[self.body, 0] + np.abs(mat[0]) @ np.array([0.27, 0.103, 0.10])
        for i in self.feet:
            front = max(front, data.geom_xpos[i, 0] + model.geom_size[i, 0])
        return float(front)

    def step(self, action):
        robot = self.robot
        target_t = robot.data.time + self.dt
        front_x = self._front_x()
        collision = fallen = False
        work_j = 0.0
        while robot.data.time < target_t - 1e-8:
            before = robot.data.time
            state = robot.step(*action)
            work_j += float(state["energy_j"])
            delta = float(robot.data.time - before)
            if not 0 < delta < 0.2:
                raise ValueError("Invalid locomotion period")
            self.t += delta
            front_x = max(front_x, self._front_x())
            collision |= bool(state["collision"])
            fallen |= bool(state["fallen"])
            if fallen or collision:
                break
        obs = self._observe()
        xy = robot.data.xpos[self.body, :2]
        rot = robot.data.xmat[self.body].reshape(3, 3)
        info = dict(
            x=float(xy[0]),
            y=float(xy[1]),
            yaw=math.atan2(rot[1, 0], rot[0, 0]),
            t=self.t,
            speed=obs["speed"],
            work_j=work_j,
            collision=collision,
            fallen=fallen,
            reached=obs["distance"] <= 0.39,
            distance=obs["distance"],
            front_x=self._front_x(),
            max_front_x=front_x,
            valid_fraction=float(np.mean(obs["valid"])),
        )
        return obs, info

    def close(self):
        if hasattr(self.robot, "close"):
            self.robot.close()
