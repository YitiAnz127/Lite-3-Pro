"""Regression tests for the active passage mode's support and stop interlocks."""

from unittest import TestCase, mock, main

import numpy as np

from .corridor_upgrade import Controller
from .scaled_temporal import Controller as ParentController


class PassageGuards(TestCase):
    def setUp(self):
        self.ctrl = Controller.__new__(Controller)
        self.ctrl.mode = "learned"
        self.ctrl.corridor_gain = 1.0
        self.ctrl._gyro = 0.0
        self.ctrl._drop_t = -np.inf
        self.ctrl._boundary = (np.array([[1.1, -0.55], [1.9, 0.55]]), 0.0)
        self.ctrl._pose = lambda obs: np.zeros(2)
        self.ctrl.last_reason = "walk"
        self.obs = {"t": 1.0, "roll": 0.0, "pitch": 0.0, "bearing": 0.0}
        self.points = np.array(
            [(x, y, 0.0) for x in (0.58, 0.72, 1.05, 1.20) for y in (-0.11, 0.11)]
        )

    def apply(self, xyz):
        self.ctrl._map = lambda obs: (xyz, xyz[:, :2])
        with mock.patch.object(ParentController, "act", return_value=(0.30, 0.5, 0.0)):
            return self.ctrl.act(self.obs)

    def test_valid_bilateral_near_and_mid_support_moves(self):
        self.assertGreater(self.apply(self.points)[0], 0.0)
        self.assertEqual(self.ctrl.last_reason, "supported_passage")

    def test_missing_quadrant_stops_despite_dense_nearby_points(self):
        for mask in (self.points[:, 0] < 0.90, self.points[:, 1] > 0.0, self.points[:, 1] < 0.0):
            with self.subTest(selected=self.points[mask].tolist()):
                rows = np.repeat(self.points[mask], 5, axis=0)
                self.assertEqual(self.apply(rows), (0.0, 0.0, 0.0))
                self.assertEqual(self.ctrl.last_reason, "unobserved_passage")

    def test_drop_in_planned_lane_stops(self):
        self.assertEqual(self.apply(np.vstack((self.points, [0.75, 0.01, -0.24]))), (0.0, 0.0, 0.0))
        self.assertEqual(self.ctrl.last_reason, "downward_edge")

    def test_original_safety_stops_keep_priority(self):
        self.ctrl._map = lambda obs: self.fail("Stop must precede any corridor computation")
        for reason in ("missing_depth", "crossing_person", "downward_edge"):
            self.ctrl.last_reason = reason
            with mock.patch.object(ParentController, "act", return_value=(0.0, 0.0, 0.0)):
                self.assertEqual(self.ctrl.act(self.obs), (0.0, 0.0, 0.0))
                self.assertEqual(self.ctrl.last_reason, reason)


if __name__ == "__main__":
    main()
