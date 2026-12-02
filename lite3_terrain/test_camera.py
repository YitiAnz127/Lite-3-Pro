"""Regress optical-axis depth against analytic surfaces, without a MuJoCo ray oracle."""

import unittest

import mujoco
import numpy as np

from .robot import create_model
from .terrain import DepthCamera, make_scene


def mounted(scene, x, yaw=0.0):
    model = create_model(scene)
    data = mujoco.MjData(model)
    data.qpos[:7] = (x, 0.0, 0.335, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
    scene.update(model, data, 0.0)
    mujoco.mj_forward(model, data)
    return DepthCamera(model, data, scene, np.random.default_rng(17))


def pinhole(x, yaw=0.0):
    # Parameterize each ray by optical depth z, not path length.
    i, j = np.meshgrid(np.arange(24) + 0.5, np.arange(12) + 0.5)
    u = (i - 12) * np.tan(np.radians(43.5)) / 12
    v = (6 - j) * np.tan(np.radians(29)) / 6
    c, s = np.cos(np.radians(20)), np.sin(np.radians(20))
    forward = c + v * s
    cy, sy = np.cos(yaw), np.sin(yaw)
    directions = np.stack((forward * cy + u * sy, forward * sy - u * cy, -s + v * c), axis=-1)
    origin = np.array(
        [x + 0.25228 * cy + 0.00050 * sy, 0.25228 * sy - 0.00050 * cy, 0.335 + 0.07410]
    )
    return origin, directions


def plane(origin, rays, height):
    distance = (height - origin[2]) / rays[..., 2]
    return np.where(distance > 0, distance, np.inf)


def box(origin, rays, lower, upper):
    # Intersection of the three 1D slab intervals.
    d1, d2 = (lower - origin) / rays, (upper - origin) / rays
    entry = np.minimum(d1, d2).max(axis=-1)
    exit_ = np.maximum(d1, d2).min(axis=-1)
    return np.where((entry > 0) & (entry <= exit_), entry, np.inf)


class CameraGeometryTest(unittest.TestCase):
    def check_frame(self, camera, expected):
        depth, valid = camera.capture(0.0, corrupt=False)
        mask = (expected >= 0.20) & (expected <= 4.0)
        np.testing.assert_array_equal(valid, mask)
        np.testing.assert_allclose(depth, np.where(mask, expected, 0.0), atol=2e-5, rtol=0)

    def test_nearby_thin_threshold_and_floor(self):
        scene = make_scene("threshold", 22311, heldout=True)
        # Nearer poses put the thin, wide obstacle well inside the camera frustum.
        for stand_off, yaw in ((0.73, 0.0), (0.54, 0.13)):
            x = scene.feature_x - stand_off
            camera = mounted(scene, x, yaw)
            origin, rays = pinhole(x, yaw)
            floor = plane(origin, rays, 0.0)
            top = box(
                origin,
                rays,
                (scene.feature_x, -scene.half_width, -0.008),
                (scene.feature_end_x, scene.half_width, scene.height),
            )
            expected = np.minimum(top, floor)
            for b in scene.boxes:
                expected = np.minimum(
                    expected,
                    box(
                        origin, rays, (b.x - b.hx, b.y - b.hy, b.z0), (b.x + b.hx, b.y + b.hy, b.z1)
                    ),
                )
            self.assertGreater(np.count_nonzero((top == expected) & (expected <= 4.0)), 10)
            self.assertGreater(np.count_nonzero((floor == expected) & (expected <= 4.0)), 10)
            self.check_frame(camera, expected)

    def test_walkway_ends_above_lower_ground(self):
        scene = make_scene("edge", 22311, heldout=True)
        x = scene.edge_x - 1.05
        origin, rays = pinhole(x)
        ground = plane(origin, rays, -0.40)
        deck = box(
            origin, rays, (-5.0, -scene.half_width, -0.44), (scene.edge_x, scene.half_width, 0.0)
        )
        expected = np.minimum(ground, deck)
        self.assertGreater(np.count_nonzero((ground < deck) & (ground <= 4.0)), 10)
        self.assertGreater(np.count_nonzero((deck < ground) & (deck <= 4.0)), 10)
        self.check_frame(mounted(scene, x), expected)

    def test_glare_frame_loss_and_recovery(self):
        scene = make_scene("depth_loss", 22311, heldout=True)
        camera = mounted(scene, 0.0)
        start, end = scene.loss_interval
        for t, black in (
            (start - 0.7, False),
            (start, True),
            (end - 0.001, True),
            (end + 0.7, False),
        ):
            depth, valid = camera.capture(t)
            np.testing.assert_array_equal(depth == 0.0, ~valid)
            if black:
                self.assertFalse(valid.any())
            else:
                self.assertGreater(np.count_nonzero(valid), 80)


if __name__ == "__main__":
    unittest.main()
