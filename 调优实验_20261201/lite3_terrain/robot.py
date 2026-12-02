"""Official Lite3 gait policy running torque-controlled MuJoCo physics."""

from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import onnxruntime as ort


ASSETS = Path(__file__).with_name("assets")
MODEL = ASSETS / "Lite3.xml"
POLICY = ASSETS / "lite3_gait.onnx"
LEGS = ("FL", "FR", "HL", "HR")
JOINTS = tuple(f"{leg}_{axis}_joint" for leg in LEGS for axis in ("HipX", "HipY", "Knee"))
STAND = np.tile([0.0, -0.65, 1.30], 4)
SCALE = np.tile([0.125, 0.25, 0.25], 4)
PHYSICS_DT = 0.001
SUBSTEPS = 12
PRO_MASS_KG = 12.7  # Lite3 Pro User Manual v1.0.7-0 including the battery


@lru_cache(maxsize=1)
def _session():
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(POLICY), options, providers=["CPUExecutionProvider"])


def create_model(scene=None, *, total_mass_kg=PRO_MASS_KG):
    root = ET.parse(MODEL).getroot()
    torso = root.find("worldbody/body[@name='TORSO']")
    source_mass = sum(float(item.get("mass")) for item in torso.iter("inertial"))
    added_mass = float(total_mass_kg) - source_mass
    if not np.isfinite(added_mass) or added_mass < -1e-9:
        raise ValueError(f"Total robot mass must be finite and at least {source_mass:.4f} kg")
    if added_mass > 1e-9:
        # Centred equipment equivalent, 20 x 12 x 6 cm, fixed above the trunk origin.
        length, width, height = 0.20, 0.12, 0.06
        moments = (
            added_mass
            * np.array([width**2 + height**2, length**2 + height**2, length**2 + width**2])
            / 12.0
        )
        load = ET.SubElement(torso, "body", name="pro_mass_equivalent", pos="0 0 .06")
        ET.SubElement(
            load,
            "inertial",
            pos="0 0 0",
            mass=f"{added_mass:.12g}",
            diaginertia=" ".join(f"{i:.12g}" for i in moments),
        )
    if scene is not None:
        scene.install(root)
    # Python handles Unicode paths on Windows; MuJoCo compiles from its virtual filesystem.
    meshes = {}
    for mesh in root.findall("asset/mesh"):
        source = ASSETS / mesh.get("file")
        if source.name not in meshes:
            meshes[source.name] = source.read_bytes()
        mesh.set("file", source.name)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets=meshes)
    model.opt.timestep = PHYSICS_DT
    return model


class Lite3Robot:
    """Commands are body-forward m/s, yaw rad/s and an optional swing foot lift in metres."""

    dt = PHYSICS_DT * SUBSTEPS

    def __init__(self, scene=None, *, total_mass_kg=PRO_MASS_KG):
        self.scene = scene
        self.model = create_model(scene, total_mass_kg=total_mass_kg)
        self.data = mujoco.MjData(self.model)
        self.session = _session()
        self.base = self.model.body("TORSO").id
        self.motors = np.array([self.model.actuator(name + "_ctrl").id for name in JOINTS])
        joints = [self.model.joint(name).id for name in JOINTS]
        self.q = self.model.jnt_qposadr[joints].copy()
        self.v = self.model.jnt_dofadr[joints].copy()
        self.limits = self.model.jnt_range[joints].copy()
        self.torque_limit = self.model.actuator_ctrlrange[self.motors].copy()
        self.foot_ids = [self.model.geom(leg + "_FOOT_collision").id for leg in LEGS]
        self.foot_index = dict(zip(self.foot_ids, range(4)))
        self.hazards, self.robot_geoms = set(), set()
        for i in range(self.model.ngeom):
            name = self.model.geom(i).name or ""
            if name.startswith(("person_", "hazard_")):
                self.hazards.add(i)
            if (
                name.endswith("_collision")
                and self.model.body_rootid[self.model.geom_bodyid[i]] == self.base
            ):
                self.robot_geoms.add(i)
        self.torso_geom = self.model.geom("TORSO_collision").id
        self.last_action = np.zeros(12)
        self.foot_contacts = np.zeros(4, dtype=bool)
        self.energy = 0.0
        self.collision = self.torso_contact = False

    def reset(self, seed=None, start_pose=(0.0, 0.0, 0.0)):
        rng = np.random.default_rng(seed)
        x, y, yaw = start_pose
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:3] = (x, y, 0.352)
        self.data.qpos[3:7] = (np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2))
        self.data.qpos[self.q] = STAND + rng.uniform(-0.006, 0.006, 12)
        self.last_action.fill(0.0)
        self.foot_contacts.fill(False)
        self.collision = self.torso_contact = False
        self.energy = 0.0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(240):
            self._motor_step(STAND)
        self.data.time = 0.0  # scenario motion and measurement clock start after static settling
        if self.scene is not None:
            self.scene.update(self.model, self.data, 0.0)
        mujoco.mj_forward(self.model, self.data)
        self._read_contacts()
        return self.state()

    def _motor_step(self, target):
        torque = 30.0 * (target - self.data.qpos[self.q]) - self.data.qvel[self.v]
        self.data.ctrl[self.motors] = np.clip(
            torque, self.torque_limit[:, 0], self.torque_limit[:, 1]
        )
        mujoco.mj_step(self.model, self.data)

    def _read_contacts(self):
        self.foot_contacts.fill(False)
        for c in self.data.contact:
            a, b = int(c.geom1), int(c.geom2)
            if a in self.foot_index:
                self.foot_contacts[self.foot_index[a]] = True
            if b in self.foot_index:
                self.foot_contacts[self.foot_index[b]] = True
            if (a in self.hazards and b in self.robot_geoms) or (
                b in self.hazards and a in self.robot_geoms
            ):
                self.collision = True
            if self.torso_geom in (a, b):
                self.torso_contact = True

    def _swing_clearance(self, target, lift):
        # Two-link sagittal IK increases swing clearance while preserving horizontal foot position.
        h, k = target[1::3], target[2::3]
        swing = (~self.foot_contacts) * np.clip((k - 1.15) / 0.55, 0.0, 1.0)
        x = 0.20 * np.sin(h) + 0.21012 * np.sin(h + k)
        down = 0.20 * np.cos(h) + 0.21012 * np.cos(h + k) - lift * swing
        k_new = np.arccos(
            np.clip((x * x + down * down - 0.20**2 - 0.21012**2) / (2 * 0.20 * 0.21012), -1.0, 1.0)
        )
        target[1::3] = np.arctan2(x, down) - np.arctan2(
            0.21012 * np.sin(k_new), 0.20 + 0.21012 * np.cos(k_new)
        )
        target[2::3] = k_new

    def step(self, vx, wz, lift=0.0):
        if (
            not np.isfinite((vx, wz, lift)).all()
            or abs(vx) > 0.8
            or abs(wz) > 0.8
            or not 0.0 <= lift <= 0.12
        ):
            raise ValueError("Expected |vx|, |wz| <= 0.8 and lift in [0,0.12] m")
        rot = self.data.xmat[self.base].reshape(3, 3)
        obs = np.concatenate(
            (
                0.25 * self.data.qvel[3:6],
                -rot[2],
                [vx, 0.0, wz],
                self.data.qpos[self.q] - STAND,
                0.05 * self.data.qvel[self.v],
                self.last_action,
            )
        )
        action = self.session.run(["actions"], {"obs": obs.astype(np.float32)[None]})[0][0]
        self.last_action[:] = action
        target = STAND + SCALE * action
        if lift and (vx or wz):
            self._swing_clearance(target, lift)
        target = np.clip(target, self.limits[:, 0], self.limits[:, 1])
        self.energy, self.collision, self.torso_contact = 0.0, False, False
        for _ in range(SUBSTEPS):
            if self.scene is not None:
                self.scene.update(self.model, self.data, self.data.time)
            self._motor_step(target)
            self._read_contacts()
            self.energy += (
                np.abs(
                    self.data.actuator_force[self.motors] * self.data.actuator_velocity[self.motors]
                ).sum()
                * PHYSICS_DT
            )
        return self.state()

    def state(self):
        rot = self.data.xmat[self.base].reshape(3, 3)
        pos = self.data.qpos[:3].copy()
        return dict(
            position=pos,
            yaw=float(np.arctan2(rot[1, 0], rot[0, 0])),
            body_velocity=rot.T @ self.data.qvel[:3],
            yaw_rate=float(rot[2] @ self.data.qvel[3:6]),
            roll=float(np.arctan2(rot[2, 1], rot[2, 2])),
            pitch=float(np.arcsin(np.clip(-rot[2, 0], -1.0, 1.0))),
            foot_contacts=self.foot_contacts.copy(),
            fallen=bool(self.torso_contact or rot[2, 2] < 0.62 or pos[2] < 0.15),
            collision=self.collision,
            energy_j=float(self.energy),
        )
