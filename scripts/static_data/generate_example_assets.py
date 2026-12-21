#!/usr/bin/env python3
"""Generate three license-free procedural deformable-object example assets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", choices=("sponge", "rope", "soft_ball"), action="append")
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.materials):
        for datablock in list(datablocks):
            if datablock.users == 0:
                datablocks.remove(datablock)


def material(name: str, color: tuple[float, float, float, float], roughness: float) -> bpy.types.Material:
    result = bpy.data.materials.new(name)
    result.diffuse_color = color
    result.use_nodes = True
    principled = result.node_tree.nodes.get("Principled BSDF")
    principled.inputs["Base Color"].default_value = color
    principled.inputs["Roughness"].default_value = roughness
    return result


def finish_mesh(obj: bpy.types.Object, mat: bpy.types.Material) -> bpy.types.Object:
    obj.data.materials.append(mat)
    for polygon in obj.data.polygons:
        polygon.use_smooth = True
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    return obj


def create_sponge() -> bpy.types.Object:
    bpy.ops.mesh.primitive_cube_add()
    obj = bpy.context.active_object
    obj.name = "Sponge"
    obj.scale = (1.5, 0.95, 0.5)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bevel = obj.modifiers.new("RoundedCorners", "BEVEL")
    bevel.width = 0.22
    bevel.segments = 6
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=bevel.name)
    return finish_mesh(obj, material("SpongeYellow", (0.95, 0.58, 0.08, 1.0), 0.82))


def create_soft_ball() -> bpy.types.Object:
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=1.0)
    obj = bpy.context.active_object
    obj.name = "SoftBall"
    obj.scale = (1.0, 1.0, 0.9)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish_mesh(obj, material("SoftBallBlue", (0.06, 0.28, 0.82, 1.0), 0.55))


def create_rope() -> bpy.types.Object:
    curve = bpy.data.curves.new("RopeCurve", type="CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 16
    curve.bevel_depth = 0.18
    curve.bevel_resolution = 6
    curve.resolution_u = 16
    curve.use_fill_caps = True
    spline = curve.splines.new("BEZIER")
    coordinates = [
        (-2.4, -0.18, 0.00),
        (-1.2, 0.16, 0.02),
        (0.0, -0.12, 0.00),
        (1.2, 0.14, 0.01),
        (2.4, -0.08, 0.00),
    ]
    spline.bezier_points.add(len(coordinates) - 1)
    for point, coordinate in zip(spline.bezier_points, coordinates):
        point.co = coordinate
        point.handle_left_type = "AUTO"
        point.handle_right_type = "AUTO"
    obj = bpy.data.objects.new("Rope", curve)
    bpy.context.scene.collection.objects.link(obj)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.active_object
    return finish_mesh(obj, material("RopeRed", (0.65, 0.045, 0.025, 1.0), 0.72))


def save_asset(output: Path, name: str, constructor) -> dict[str, object]:
    clear_scene()
    obj = constructor()
    path = output / f"{name}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path))
    return {
        "name": name,
        "path": str(path),
        "mesh_vertices": len(obj.data.vertices),
        "mesh_faces": len(obj.data.polygons),
    }


def main() -> None:
    args = parse_args()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    constructors = {
        "sponge": create_sponge,
        "rope": create_rope,
        "soft_ball": create_soft_ball,
    }
    selected = args.only or list(constructors)
    manifest_path = output / "manifest.json"
    existing = {}
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing = {asset["name"]: asset for asset in payload.get("assets", [])}
    for name in selected:
        existing[name] = save_asset(output, name, constructors[name])
    assets = [existing[name] for name in constructors if name in existing]
    manifest_path.write_text(
        json.dumps({"generator": "procedural Blender examples", "assets": assets}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(assets, indent=2), flush=True)


if __name__ == "__main__":
    main()
