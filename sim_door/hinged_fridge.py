#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

DEFAULT_PROJECT = Path.home() / "ros2_projects/stretch4_mujoco/mobile_bc_teaching_v1"

HINGE_WORLD_XY = (-0.425, -1.05)
HINGE_WORLD_Z = 0.85
DOOR_WIDTH = 0.85
DOOR_THICKNESS = 0.05
DOOR_HALF_H = 0.84
HANDLE_LOCAL_X = 0.77
HANDLE_LOCAL_Y = 0.120
HANDLE_HALF_H = 0.15
HANDLE_RADIUS = 0.015
DOOR_RANGE_RAD = (0.0, 1.62)


def _ensure_imports(project_root: Path):
    demos = project_root / "full_task_demos_v1"
    for p in (
        str(project_root / "diameter_placement_v1"),
        str(project_root),
        str(demos),
        str(demos / "spread_v1"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)


def build_hinged_fridge_tree(
    diameter_mm: float,
    shelf: str,
    robot_xml: Path,
    project_root: Path = DEFAULT_PROJECT,
) -> ET.ElementTree:
    _ensure_imports(project_root)
    import fridge3

    tree = fridge3.fridge_tree(float(diameter_mm), shelf, robot_xml)
    fridge = tree.find(".//body[@name='fridge']")
    if fridge is None:
        raise RuntimeError("Missing <body name='fridge'> in fridge3 tree")

    static_door = fridge.find("geom[@name='fridge_open_door']")
    if static_door is not None:
        fridge.remove(static_door)

    door = ET.SubElement(
        fridge,
        "body",
        name="fridge_door",
        pos=f"{HINGE_WORLD_XY[0]:g} {HINGE_WORLD_XY[1]:g} {HINGE_WORLD_Z:g}",
    )
    ET.SubElement(
        door,
        "joint",
        name="fridge_door_hinge",
        type="hinge",
        pos="0 0 0",
        axis="0 0 1",
        limited="true",
        range=f"{DOOR_RANGE_RAD[0]:g} {DOOR_RANGE_RAD[1]:g}",
        damping="2.2",
        frictionloss="0.35",
        armature="0.08",
    )
    ET.SubElement(
        door,
        "geom",
        name="fridge_door_panel",
        type="box",
        pos=f"{DOOR_WIDTH / 2:g} {DOOR_THICKNESS / 2 + 0.003:g} 0",
        size=f"{DOOR_WIDTH / 2:g} {DOOR_THICKNESS / 2:g} {DOOR_HALF_H:g}",
        rgba=".69 .77 .84 1",
        mass="3.5",
        contype="1",
        conaffinity="1",
        friction="0.7 0.005 0.0001",
    )
    ET.SubElement(
        door,
        "geom",
        name="fridge_door_trim",
        type="box",
        pos=f"{DOOR_WIDTH - 0.015:g} {DOOR_THICKNESS + 0.002:g} 0",
        size="0.012 0.002 0.82",
        rgba=".52 .58 .64 1",
        contype="0",
        conaffinity="0",
        mass="0",
    )
    standoff_y = 0.5 * (DOOR_THICKNESS + HANDLE_LOCAL_Y)
    standoff_hy = 0.5 * (HANDLE_LOCAL_Y - DOOR_THICKNESS)
    for tag, z_off in (("top", HANDLE_HALF_H - 0.015), ("bot", -(HANDLE_HALF_H - 0.015))):
        ET.SubElement(
            door,
            "geom",
            name=f"fridge_handle_bracket_{tag}",
            type="box",
            pos=f"{HANDLE_LOCAL_X:g} {standoff_y:g} {z_off:g}",
            size=f"0.012 {standoff_hy:g} 0.012",
            rgba=".22 .25 .29 1",
            mass="0.08",
            contype="1",
            conaffinity="1",
        )
    ET.SubElement(
        door,
        "geom",
        name="fridge_handle_bar",
        type="cylinder",
        pos=f"{HANDLE_LOCAL_X:g} {HANDLE_LOCAL_Y:g} 0",
        size=f"{HANDLE_RADIUS:g} {HANDLE_HALF_H:g}",
        rgba=".16 .19 .23 1",
        mass="0.25",
        contype="1",
        conaffinity="1",
        friction="1.0 0.01 0.0005",
    )
    ET.indent(tree, space="  ")
    return tree


def compile_hinged_fridge_model(
    diameter_mm: float = 60.0,
    shelf: str = "middle",
    project_root: Path = DEFAULT_PROJECT,
    save_mjb: Path | None = None,
) -> mujoco.MjModel:
    _ensure_imports(project_root)
    from scene_variants import FRIDGE_CAMERAS, camera_quaternion
    from source_bundle import restore_bundle

    setup = project_root / "diameter_placement_v1"
    with TemporaryDirectory(prefix="hinged_fridge_") as tmp:
        tmp_p = Path(tmp)
        robot_xml = restore_bundle(setup / "source/nominal_inputs.zip", tmp_p / "source")["robot_xml"]
        xml_path = tmp_p / "hinged_scene.xml"
        tree = build_hinged_fridge_tree(diameter_mm, shelf, robot_xml, project_root)
        tree.write(xml_path, encoding="utf-8")
        spec = mujoco.MjSpec.from_file(str(xml_path))
        for name, eye, target, fov in FRIDGE_CAMERAS:
            spec.worldbody.add_camera(name=name, pos=eye, quat=camera_quaternion(eye, target), fovy=fov)
        model = spec.compile()
        if save_mjb is not None:
            save_mjb.parent.mkdir(parents=True, exist_ok=True)
            mujoco.mj_saveModel(model, str(save_mjb), None)
        return model


def door_handle_world_pos(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    gid = model.geom("fridge_handle_bar").id
    return data.geom_xpos[gid].copy()


def door_angle_rad(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    jid = model.joint("fridge_door_hinge").id
    return float(data.qpos[model.jnt_qposadr[jid]])


def set_door_angle(model: mujoco.MjModel, data: mujoco.MjData, angle_rad: float) -> None:
    jid = model.joint("fridge_door_hinge").id
    data.qpos[model.jnt_qposadr[jid]] = float(np.clip(angle_rad, *DOOR_RANGE_RAD))
    data.qvel[model.jnt_dofadr[jid]] = 0.0
    mujoco.mj_forward(model, data)


@dataclass
class DoorMonitorConfig:
    open_target_deg: float = 82.0
    close_target_deg: float = 4.0
    max_door_speed_deg_s: float = 3.0
    required_dwell_s: float = 1.0
    max_bottle_tilt_deg: float = 8.0


class DoorTaskMonitor:

    def __init__(self, model: mujoco.MjModel, goal: str, config: DoorMonitorConfig | None = None):
        assert goal in ("open_fridge", "close_fridge")
        self.model = model
        self.goal = goal
        self.cfg = config or DoorMonitorConfig()
        self.door_jid = model.joint("fridge_door_hinge").id
        self.door_qadr = int(model.jnt_qposadr[self.door_jid])
        self.door_vadr = int(model.jnt_dofadr[self.door_jid])
        self.bottle_bid = model.body("drink").id

        door_bid = model.body("fridge_door").id
        self.door_geoms = {
            g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) == door_bid and (model.geom_contype[g] or model.geom_conaffinity[g])
        }
        robot_root = model.body("stretch4").id
        robot_bodies = {int(robot_root)}
        for b in range(int(robot_root) + 1, model.nbody):
            if int(model.body_parentid[b]) in robot_bodies:
                robot_bodies.add(b)
        self.robot_geoms = {
            g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) in robot_bodies and (model.geom_contype[g] or model.geom_conaffinity[g])
        }
        self.reset()

    def reset(self):
        self.dwell_s = 0.0
        self.last_time: float | None = None
        self.success = False
        self.ever_touched_door = False
        self.max_door_contact_force_N = 0.0
        self.last_angle_deg = 0.0
        self.last_robot_door_contacts = 0
        self.last_bottle_tilt_deg = 0.0

    def update(self, data: mujoco.MjData) -> dict:
        t = float(data.time)
        dt = 0.0 if self.last_time is None else max(0.0, t - self.last_time)
        self.last_time = t

        angle_deg = math.degrees(float(data.qpos[self.door_qadr]))
        speed_deg_s = abs(math.degrees(float(data.qvel[self.door_vadr])))
        self.last_angle_deg = angle_deg

        n_contacts = 0
        cur_force = 0.0
        w = np.zeros(6)
        for ci in range(data.ncon):
            c = data.contact[ci]
            if c.efc_address < 0:
                continue
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.robot_geoms and g2 in self.door_geoms) or (g2 in self.robot_geoms and g1 in self.door_geoms):
                n_contacts += 1
                mujoco.mj_contactForce(self.model, data, ci, w)
                cur_force += max(0.0, float(w[0]))
        if n_contacts > 0:
            self.ever_touched_door = True
        self.last_robot_door_contacts = n_contacts
        self.max_door_contact_force_N = max(self.max_door_contact_force_N, cur_force)

        bmat = data.xmat[self.bottle_bid].reshape(3, 3)
        tilt_deg = float(math.degrees(math.acos(float(np.clip(bmat[2, 2], -1.0, 1.0)))))
        self.last_bottle_tilt_deg = tilt_deg

        angle_ok = (angle_deg >= self.cfg.open_target_deg) if self.goal == "open_fridge" else (angle_deg <= self.cfg.close_target_deg)
        bottle_ok = (tilt_deg <= self.cfg.max_bottle_tilt_deg) if self.goal == "open_fridge" else True
        clear_ok = (n_contacts == 0) and (speed_deg_s <= self.cfg.max_door_speed_deg_s)

        if angle_ok and bottle_ok and clear_ok and self.ever_touched_door:
            self.dwell_s += dt
            if self.dwell_s >= self.cfg.required_dwell_s - 1e-9:
                self.success = True
        else:
            self.dwell_s = 0.0

        return {
            "goal": self.goal,
            "success": self.success,
            "angle_deg": round(angle_deg, 2),
            "speed_deg_s": round(speed_deg_s, 2),
            "robot_door_contacts": n_contacts,
            "dwell_s": round(self.dwell_s, 3),
            "bottle_tilt_deg": round(tilt_deg, 2),
            "max_door_force_N": round(self.max_door_contact_force_N, 2),
        }


def render_preview_images(out_dir: Path, project_root: Path = DEFAULT_PROJECT) -> None:
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    m = compile_hinged_fridge_model(60.0, "middle", project_root)
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
    m.vis.quality.offsamples = 0

    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = False
    opt.geomgroup[5] = 1

    cam_ov = mujoco.MjvCamera()
    cam_ov.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam_ov.lookat[:] = [0.45, -0.65, 0.85]
    cam_ov.distance, cam_ov.azimuth, cam_ov.elevation = 3.2, 165.0, -32.0

    with mujoco.Renderer(m, height=480, width=640) as rend:
        for deg in (0, 45, 90):
            set_door_angle(m, d, math.radians(deg))
            hpos = door_handle_world_pos(m, d)
            rend.update_scene(d, camera=cam_ov, scene_option=opt)
            Image.fromarray(rend.render()).save(out_dir / f"hinged_door_{deg:02d}deg_overview.png")
            rend.update_scene(d, camera="mobile_bottle_left", scene_option=opt)
            Image.fromarray(rend.render()).save(out_dir / f"hinged_door_{deg:02d}deg_fridge.png")
            print(f"deg={deg:2d}: handle_pos={hpos.round(3).tolist()} ncon={d.ncon}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preview-dir", type=Path, default=Path("outputs/system2/door_preview"))
    args = p.parse_args()
    render_preview_images(args.preview_dir)
