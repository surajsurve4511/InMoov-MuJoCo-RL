#!/usr/bin/env python3
"""Convert InMoov XACRO/URDF into an optimized MuJoCo MJCF model for CPU RL."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import xacro


DEFAULT_WS = Path("/home/suraj/Suraj/MY_OS/MCAD/inmoov_ros2_ws/src")
DEFAULT_OUT = Path(__file__).resolve().parent.parent / "models" / "inmoov_reach.xml"

ARM_JOINTS = [
    "r_shoulder_out_joint",
    "r_shoulder_lift_joint",
    "r_upper_arm_roll_joint",
    "r_elbow_flex_joint",
    "r_wrist_roll_joint",
    "l_shoulder_out_joint",
    "l_shoulder_lift_joint",
    "l_upper_arm_roll_joint",
    "l_elbow_flex_joint",
    "l_wrist_roll_joint",
]


def expand_xacro(urdf_xacro_path: Path, ws_src: Path) -> str:
    """Expand inmoov.urdf.xacro into raw URDF XML with resolved filesystem paths."""
    import xacro.substitution_args as xsub

    desc_dir = ws_src / "inmoov_description"
    meshes_dir = ws_src / "inmoov_meshes"
    pkg_map = {p.name: str(p) for p in ws_src.iterdir() if p.is_dir()}
    orig_eval_find = xsub._eval_find

    def _local_eval_find(pkg: str) -> str:
        return pkg_map[pkg] if pkg in pkg_map else orig_eval_find(pkg)

    xsub._eval_find = _local_eval_find
    try:
        doc = xacro.process_file(str(urdf_xacro_path), mappings={"use_mock_hardware": "false"})
        urdf_str = doc.toprettyxml(indent="  ")
    finally:
        xsub._eval_find = orig_eval_find

    # Resolve package:// URIs to local mesh paths
    urdf_str = urdf_str.replace("package://inmoov_meshes/", f"{meshes_dir}/")
    urdf_str = urdf_str.replace("package://inmoov_description/", f"{desc_dir}/")

    # Remove <gazebo> blocks and <ros2_control> blocks that MuJoCo doesn't need
    urdf_str = re.sub(r"<gazebo\b[^>]*>.*?</gazebo>", "", urdf_str, flags=re.DOTALL)
    urdf_str = re.sub(r"<ros2_control\b[^>]*>.*?</ros2_control>", "", urdf_str, flags=re.DOTALL)

    # Inject <mujoco><compiler .../></mujoco> right after <robot ...>
    mujoco_tag = (
        f'\n  <mujoco>\n'
        f'    <compiler meshdir="{meshes_dir / "meshes"}" '
        f'balanceinertia="true" discardvisual="false" strippath="false"/>\n'
        f'  </mujoco>\n'
    )
    urdf_str = re.sub(r"(<robot\b[^>]*>)", r"\1" + mujoco_tag, urdf_str, count=1)
    return urdf_str


def build_optimized_mjcf(urdf_xml: str, out_path: Path) -> None:
    """Compile URDF in MuJoCo, add sites/actuators/target, and save optimized MJCF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_urdf = out_path.parent / ".tmp_inmoov.urdf"
    tmp_urdf.write_text(urdf_xml, encoding="utf-8")

    try:
        spec = mujoco.MjSpec.from_file(str(tmp_urdf))
    finally:
        if tmp_urdf.exists():
            tmp_urdf.unlink()

    # Optimize simulation parameters for fast CPU RL
    spec.option.timestep = 0.005  # 200 Hz physics, 25 Hz control with frame_skip=8
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Disable expensive STL-vs-STL collision checks for reaching tasks
    for geom in spec.geoms:
        geom.contype = 0
        geom.conaffinity = 0

    # Fix 1000x mass/inertia inflation from URDF (grams & mm^5*1e-9 -> kg & kg*m^2)
    for body in spec.bodies:
        if body.name == "world":
            continue
        if body.mass > 0:
            body.mass *= 1e-3
        if not np.all(np.isnan(body.fullinertia)):
            body.fullinertia = body.fullinertia * 1e-3
        elif np.any(body.inertia != 0):
            body.inertia = body.inertia * 1e-3

    # Add joint damping/stiffness for numerical stability (MuJoCo 4 polycoef arrays)
    for joint in spec.joints:
        if joint.name in ARM_JOINTS:
            joint.damping = [2.0, 0.0, 0.0]
            joint.armature = 0.05
        else:
            joint.stiffness = [10000.0, 0.0, 0.0]
            joint.damping = [200.0, 0.0, 0.0]
            joint.armature = 0.05
            joint.springref = 0.0

    # Add end-effector sites on right and left hands
    for body_name, site_name in [("r_hand_link", "r_hand_site"), ("l_hand_link", "l_hand_site")]:
        body = spec.body(body_name)
        if body is not None:
            site = body.add_site()
            site.name = site_name
            site.pos = [0.0, 0.0, -0.05]
            site.size = [0.015, 0.015, 0.015]
            site.rgba = [0.1, 0.9, 0.2, 0.9]

    # Add mocap target sphere for visualization
    target_body = spec.worldbody.add_body()
    target_body.name = "target_marker"
    target_body.mocap = True
    target_body.pos = [0.35, -0.25, 1.15]
    target_geom = target_body.add_geom()
    target_geom.name = "target_geom"
    target_geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
    target_geom.size = [0.03, 0.0, 0.0]
    target_geom.rgba = [0.95, 0.2, 0.2, 0.75]
    target_geom.contype = 0
    target_geom.conaffinity = 0
    target_geom.density = 0.0

    # Add studio lighting and cameras for clean evaluation renders
    light = spec.worldbody.add_light()
    light.pos = [1.5, -1.5, 2.5]
    light.dir = [-0.5, 0.5, -0.7]
    light.diffuse = [0.9, 0.9, 0.9]

    cam = spec.worldbody.add_camera()
    cam.name = "front_right"
    cam.pos = [1.3, -0.9, 1.45]
    cam.targetbody = "torso_link"
    cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY

    cam_left = spec.worldbody.add_camera()
    cam_left.name = "front_left"
    cam_left.pos = [1.3, 0.9, 1.45]
    cam_left.targetbody = "torso_link"
    cam_left.mode = mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY

    # Add position actuators for both 5-DOF arms
    for jname in ARM_JOINTS:
        j = spec.joint(jname)
        if j is None:
            raise ValueError(f"Expected joint '{jname}' not found in URDF!")
        act = spec.add_actuator()
        act.name = f"act_{jname}"
        act.target = jname
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        act.gainprm[0] = 200.0
        act.biasprm[1] = -200.0
        act.biasprm[2] = -20.0
        act.ctrlrange = list(j.range)
        act.ctrllimited = True

    model = spec.compile()
    xml_out = spec.to_xml()
    out_path.write_text(xml_out, encoding="utf-8")

    # Sanity-check loading the saved MJCF directly
    reloaded = mujoco.MjModel.from_xml_path(str(out_path))
    data = mujoco.MjData(reloaded)
    mujoco.mj_step(reloaded, data)
    print(f"Saved MJCF: {out_path}")
    print(f"  nq={reloaded.nq}, nv={reloaded.nv}, nu={reloaded.nu}, nbody={reloaded.nbody}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MuJoCo MJCF from InMoov XACRO.")
    parser.add_argument("--ws-src", type=Path, default=DEFAULT_WS, help="Path to inmoov_ros2_ws/src")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output MJCF XML path")
    args = parser.parse_args()

    desc_dir = args.ws_src / "inmoov_description"
    meshes_dir = args.ws_src / "inmoov_meshes"
    xacro_path = desc_dir / "robots" / "inmoov.urdf.xacro"

    urdf_xml = expand_xacro(xacro_path, args.ws_src)
    build_optimized_mjcf(urdf_xml, args.out)


if __name__ == "__main__":
    main()
