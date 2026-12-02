"""Replant the feet when a high-pitch recovery is attempted after slipping back from a riser."""
from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .person_guard import PersonGuardMixin
from .policy import DEFAULT_MODEL
from .recovery_control import RecoveryController


@dataclass(frozen=True)
class BalanceSettings:
    speed: float = .50
    extra_lift: float = 0.
    yaw_offset: float = .14

    def __post_init__(self):
        if not (.15 <= self.speed <= .65 and 0. <= self.extra_lift <= .045 and abs(self.yaw_offset) <= .28):
            raise ValueError("Invalid balance settings")


class BalanceController(RecoveryController):
    """Runs only in the observed setback following a pitch-disturbed climb attempt."""

    def __init__(self, model_path=None, mode="learned", settings=None, stability=1., balance=None):
        super().__init__(model_path, mode, settings, stability)
        if balance is None:
            sidecar = Path(model_path or DEFAULT_MODEL).with_suffix(".controller.json")
            balance = json.loads(sidecar.read_text(encoding="utf-8")).get("balance", {}) if sidecar.exists() else {}
        self.balance = balance if isinstance(balance, BalanceSettings) else BalanceSettings(**balance)
        self.previous_attempt = False
        self.unload = False
        self.ranges = deque()

    def act(self, obs):
        action = super().act(obs)
        t = float(obs["t"])
        if self.ranges and t <= self.ranges[-1][0]:
            self.ranges.clear()
            self.previous_attempt = self.unload = False
        self.ranges.append((t, float(obs["distance"])))
        while len(self.ranges) > 1 and t - self.ranges[0][0] > .90:
            self.ranges.popleft()
        attempt = self.last_reason == "recover_brace"
        if attempt and not self.previous_attempt:
            current = self.ranges[-1][1]
            backward = current - min(row[1] for row in self.ranges)
            net_loss = current - self.ranges[0][1]
            # Aligned forward travel that has slid several centimetres back before a
            # high-pitch correction: keep support longer than an extra high swing.
            self.unload = (t-self.ranges[0][0] >= .60 and abs(obs["bearing"]) < .28
                           and backward >= .095 and net_loss >= .072)
        if not attempt:
            self.unload = False
        self.previous_attempt = attempt
        if not self.unload:
            return action
        drift_yaw = action[1] + (self.balance.yaw_offset if self.retry_count % 2 == 0 else -self.balance.yaw_offset)
        self.last_reason = "balance_replant"
        return self.balance.speed, float(np.clip(drift_yaw,-.47,.47)), self.balance.extra_lift


class Controller(PersonGuardMixin, BalanceController):
    """Confirmed pedestrian yielding retains final authority over the commanded motion."""
