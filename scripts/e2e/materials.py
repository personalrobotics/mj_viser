# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Siddhartha Srinivasa

"""Material metallic and roughness, and base color in glTF's linear space."""

from __future__ import annotations

import io
import json
import struct
from typing import Any

import mujoco
import numpy as np
import PIL.Image

import mj_viser

BOX = 'vertex="-.1 -.1 -.1  .1 -.1 -.1  .1 .1 -.1  -.1 .1 -.1  -.1 -.1 .1  .1 -.1 .1  .1 .1 .1  -.1 .1 .1"'
# The Isaac Lab table mount's OmniPBR frame color in sRGB: its linear red channel is
# 0.0005, which an 8-bit linear factor would round to 0.
DARK_TEAL = (0.0069, 0.2425, 0.2923, 1.0)

MATERIALS_MJCF = f"""
<mujoco>
  <asset>
    <texture name="q" type="2d" file="q.png"/>
    <material name="metal" rgba="{" ".join(map(str, DARK_TEAL))}" metallic="0.95" roughness="0.1"/>
    <material name="rough" rgba="0 0 0 1" roughness="0.9"/>
    <material name="half" rgba="0.5 0.5 0.5 0.4" metallic="0.5" roughness="0.3"/>
    <material name="classic" rgba="0.3 0.6 0.9 1" specular="0.8"/>
    <material name="textured" texture="q" metallic="0.7" roughness="0.4"/>
    <mesh name="box" {BOX}/>
    <mesh name="tbox" {BOX} texcoord="0 0  1 0  1 1  0 1  0 0  1 0  1 1  0 1"
          face="0 2 1  0 3 2  4 5 6  4 6 7  0 1 5  0 5 4  1 2 6  1 6 5  2 3 7  2 7 6  3 0 4  3 4 7"/>
  </asset>
  <worldbody>
    <geom name="metal" type="mesh" mesh="box" material="metal" pos="0 0 0"/>
    <geom name="rough" type="mesh" mesh="box" material="rough" pos=".3 0 0"/>
    <geom name="half_plane" type="plane" size=".2 .2 .1" material="half" pos="0 .5 0"/>
    <geom name="classic" type="mesh" mesh="box" material="classic" pos=".6 0 0"/>
    <geom name="textured" type="mesh" mesh="tbox" material="textured" pos=".9 0 0"/>
    <geom name="metal_box" type="box" size=".1 .1 .1" material="metal" pos="0 -.5 0"/>
  </worldbody>
</mujoco>
"""


def glb_material(glb: bytes) -> dict[str, Any]:
    """The first material of a GLB, read from its JSON chunk per the glTF 2.0 spec."""
    json_len = struct.unpack_from("<I", glb, 12)[0]
    assert struct.unpack_from("<I", glb, 8)[0] == len(glb), "GLB header length"
    material: dict[str, Any] = json.loads(glb[20 : 20 + json_len])["materials"][0]
    return material


def srgb_encode(linear: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1: linear to sRGB, the inverse of what a glTF factor must undo."""
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def check_materials() -> dict[str, Any]:
    """Meshes and planes whose material sets metallic or roughness render as glTF with
    those factors, and with base color factors that are their sRGB rgba in linear form;
    others are unchanged; primitives with them are reported as unsupported."""
    png = io.BytesIO()
    PIL.Image.fromarray(np.full((4, 4, 3), 200, np.uint8)).save(png, format="PNG")
    model = mujoco.MjModel.from_xml_string(MATERIALS_MJCF, assets={"q.png": png.getvalue()})
    expected = {
        "metal": (0.95, 0.1, DARK_TEAL, True),
        "rough": (0.0, 0.9, (0.0, 0.0, 0.0, 1.0), True),  # metallic unset: default 0
        "half_plane": (0.5, 0.3, (0.5, 0.5, 0.5, 0.4), False),
        "textured": (0.7, 0.4, (1.0, 1.0, 1.0, 1.0), False),
    }
    checked = {}
    with mj_viser.MujocoViewer(model, port=0) as viewer:
        handles = viewer._scene_mgr._geom_handles  # type: ignore[union-attr]
        for name, (metallic, roughness, rgba, double_sided) in expected.items():
            handle = handles[model.geom(name).id]
            if type(handle).__name__ != "GlbHandle":
                raise SystemExit(f"{name}: expected a glTF node, got {type(handle).__name__}")
            material = glb_material(handle.glb_data)
            pbr = material["pbrMetallicRoughness"]
            factor = np.asarray(pbr["baseColorFactor"], float)
            got = (pbr["metallicFactor"], pbr["roughnessFactor"])
            if not np.allclose(got, (metallic, roughness), atol=1e-6):
                raise SystemExit(f"{name}: metallic/roughness {got}, expected {(metallic, roughness)}")
            # The sRGB encoding of the linear factor gives back the MuJoCo rgba (float32 model).
            if not np.allclose([*srgb_encode(factor[:3]), factor[3]], rgba, atol=1e-6):
                raise SystemExit(f"{name}: base color factor {factor} is not linear {rgba}")
            if material.get("doubleSided", False) != double_sided:
                raise SystemExit(f"{name}: doubleSided {material.get('doubleSided')}")
            checked[name] = {"metallic": got[0], "roughness": got[1], "base_color_factor": factor.tolist()}
        if min(checked["metal"]["base_color_factor"][:3]) <= 0:
            raise SystemExit("metal: a dark channel was quantized to 0")
        classic = handles[model.geom("classic").id]
        # No metallic or roughness: the simple sRGB-colored mesh, as before, in the 8-bit
        # color of MuJoCo's stored (float32) rgba.
        stored = tuple(round(float(c) * 255) for c in model.mat_rgba[model.material("classic").id][:3])
        if type(classic).__name__ == "GlbHandle" or tuple(classic.color) != stored:
            raise SystemExit(f"classic: {type(classic).__name__} {getattr(classic, 'color', None)}")
        report = viewer.scene_report()
    flagged = [u for u in report["unsupported"] if u["kind"] == "material-pbr"]
    if [u["name"] for u in flagged] != ["metal_box"]:
        raise SystemExit(f"material-pbr unsupported entries: {flagged}")
    return {"gltf": checked, "unchanged": ["classic"], "reported_unsupported": ["metal_box"]}
