#!/usr/bin/env python3
"""Render a static Blender asset into a NeRF/3DGS-compatible dataset.

This script must be launched by Blender, for example:

    blender --background --factory-startup --python render_blender.py -- \
        --asset object.glb --output dataset/object
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


SUPPORTED_EXTENSIONS = {".blend", ".fbx", ".glb", ".gltf", ".obj", ".ply"}


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--asset", type=Path)
    source.add_argument(
        "--primitive", choices=("cube", "uv_sphere", "ico_sphere", "monkey")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-views", type=int, default=120)
    parser.add_argument("--test-views", type=int, default=24)
    parser.add_argument("--resolution", type=int, default=800)
    parser.add_argument("--target-extent", type=float, default=2.0)
    parser.add_argument("--camera-radius", type=float, default=4.0)
    parser.add_argument("--elevation-min", type=float, default=-20.0)
    parser.add_argument("--elevation-max", type=float, default=75.0)
    parser.add_argument("--focal-length", type=float, default=50.0)
    parser.add_argument("--sensor-width", type=float, default=36.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--engine", choices=("eevee", "cycles"), default="eevee")
    parser.add_argument("--cycles-samples", type=int, default=64)
    parser.add_argument("--world-strength", type=float, default=0.25)
    parser.add_argument("--with-depth", action="store_true")
    parser.add_argument("--with-normal", action="store_true")
    parser.add_argument("--without-mask", action="store_true")
    parser.add_argument("--physical-size", nargs=3, type=float, metavar=("X", "Y", "Z"))
    args = parser.parse_args(argv)

    if args.train_views <= 0 or args.test_views < 0:
        parser.error("--train-views must be positive and --test-views non-negative")
    if args.resolution <= 0 or args.target_extent <= 0 or args.camera_radius <= 0:
        parser.error("resolution, target extent, and camera radius must be positive")
    if not -89.0 <= args.elevation_min < args.elevation_max <= 89.0:
        parser.error("elevation range must satisfy -89 <= min < max <= 89")
    if args.asset:
        args.asset = args.asset.expanduser().resolve()
        if not args.asset.is_file():
            parser.error(f"asset does not exist: {args.asset}")
        if args.asset.suffix.lower() not in SUPPORTED_EXTENSIONS:
            parser.error(f"unsupported asset type: {args.asset.suffix}")
    return args


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.cameras, bpy.data.lights):
        for datablock in list(datablocks):
            if datablock.users == 0:
                datablocks.remove(datablock)


def import_blend(path: Path) -> list[bpy.types.Object]:
    with bpy.data.libraries.load(str(path), link=False) as (source, destination):
        destination.objects = source.objects
    imported = []
    for obj in destination.objects:
        if obj is not None:
            bpy.context.scene.collection.objects.link(obj)
            imported.append(obj)
    return imported


def import_asset(path: Path) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    suffix = path.suffix.lower()
    if suffix == ".blend":
        return import_blend(path)
    if suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    elif suffix == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=str(path))
        else:
            bpy.ops.import_scene.obj(filepath=str(path))
    elif suffix == ".ply":
        if hasattr(bpy.ops.wm, "ply_import"):
            bpy.ops.wm.ply_import(filepath=str(path))
        else:
            bpy.ops.import_mesh.ply(filepath=str(path))
    else:
        raise ValueError(f"unsupported asset type: {suffix}")
    return [obj for obj in bpy.data.objects if obj not in before]


def create_primitive(kind: str) -> list[bpy.types.Object]:
    if kind == "cube":
        bpy.ops.mesh.primitive_cube_add()
    elif kind == "uv_sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32)
    elif kind == "ico_sphere":
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4)
    elif kind == "monkey":
        bpy.ops.mesh.primitive_monkey_add()
        bpy.ops.object.shade_smooth()
    else:
        raise ValueError(kind)
    return [bpy.context.active_object]


def mesh_objects(objects: list[bpy.types.Object]) -> list[bpy.types.Object]:
    return [obj for obj in objects if obj.type == "MESH" and not obj.hide_render]


def bounds(objects: list[bpy.types.Object]) -> tuple[Vector, Vector]:
    corners = [obj.matrix_world @ Vector(corner) for obj in mesh_objects(objects) for corner in obj.bound_box]
    if not corners:
        raise RuntimeError("asset contains no renderable mesh objects")
    minimum = Vector(tuple(min(p[i] for p in corners) for i in range(3)))
    maximum = Vector(tuple(max(p[i] for p in corners) for i in range(3)))
    return minimum, maximum


def normalize_objects(
    objects: list[bpy.types.Object], target_extent: float
) -> tuple[dict[str, list[float]], dict[str, list[float]], float]:
    original_min, original_max = bounds(objects)
    extent = original_max - original_min
    max_extent = max(extent)
    if max_extent <= 1e-9:
        raise RuntimeError("asset has a degenerate bounding box")
    scale = target_extent / max_extent
    anchor = Vector(
        ((original_min.x + original_max.x) * 0.5, (original_min.y + original_max.y) * 0.5, original_min.z)
    )
    transform = Matrix.Scale(scale, 4) @ Matrix.Translation(-anchor)
    object_set = set(objects)
    roots = [obj for obj in objects if obj.parent not in object_set]
    for obj in roots:
        obj.matrix_world = transform @ obj.matrix_world
    bpy.context.view_layer.update()
    normalized_min, normalized_max = bounds(objects)
    return (
        {"min": list(original_min), "max": list(original_max), "extent": list(extent)},
        {
            "min": list(normalized_min),
            "max": list(normalized_max),
            "extent": list(normalized_max - normalized_min),
        },
        scale,
    )


def ensure_materials(objects: list[bpy.types.Object]) -> None:
    fallback = bpy.data.materials.new("StaticDataFallback")
    fallback.diffuse_color = (0.55, 0.32, 0.18, 1.0)
    fallback.use_nodes = True
    principled = fallback.node_tree.nodes.get("Principled BSDF")
    if principled:
        principled.inputs["Base Color"].default_value = fallback.diffuse_color
        principled.inputs["Roughness"].default_value = 0.6
    for obj in mesh_objects(objects):
        if not obj.data.materials:
            obj.data.materials.append(fallback)


def add_camera(focal_length: float, sensor_width: float) -> bpy.types.Object:
    camera_data = bpy.data.cameras.new("StaticDataCamera")
    camera_data.lens = focal_length
    camera_data.sensor_width = sensor_width
    camera = bpy.data.objects.new("StaticDataCamera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    return camera


def point_camera(camera: bpy.types.Object, location: Vector, target: Vector) -> None:
    camera.location = location
    direction = target - location
    camera.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.view_layer.update()


def add_area_light(name: str, location: tuple[float, float, float], energy: float, size: float) -> None:
    data = bpy.data.lights.new(name, type="AREA")
    data.energy = energy
    data.shape = "DISK"
    data.size = size
    light = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(light)
    point_camera(light, Vector(location), Vector((0.0, 0.0, 0.7)))


def configure_lighting(world_strength: float, target_extent: float) -> None:
    world = bpy.data.worlds.new("StaticDataWorld") if bpy.context.scene.world is None else bpy.context.scene.world
    bpy.context.scene.world = world
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.8, 0.8, 0.8, 1.0)
    background.inputs["Strength"].default_value = world_strength
    distance = target_extent * 2.25
    energy = 450.0 * target_extent * target_extent
    size = target_extent * 2.0
    add_area_light("Key", (distance, -distance, distance * 1.4), energy, size)
    add_area_light("Fill", (-distance, -distance * 0.5, distance), energy * 0.55, size)
    add_area_light("Rim", (0.0, distance, distance * 1.5), energy * 0.75, size)


def configure_render(args: argparse.Namespace) -> None:
    scene = bpy.context.scene
    if args.engine == "eevee":
        available_engines = {item.identifier for item in scene.render.bl_rna.properties["engine"].enum_items}
        scene.render.engine = (
            "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in available_engines else "BLENDER_EEVEE"
        )
    else:
        scene.render.engine = "CYCLES"
    if args.engine == "cycles":
        scene.cycles.samples = args.cycles_samples
        scene.cycles.use_denoising = True
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = True
    scene.render.use_file_extension = True
    scene.render.use_overwrite = True
    scene.render.use_placeholder = False
    scene.render.image_settings.color_management = "FOLLOW_SCENE"


def configure_passes(args: argparse.Namespace) -> dict[str, bpy.types.Node]:
    scene = bpy.context.scene
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    render_layers = tree.nodes.new("CompositorNodeRLayers")
    nodes: dict[str, bpy.types.Node] = {}
    view_layer = scene.view_layers[0]

    if not args.without_mask:
        mask = tree.nodes.new("CompositorNodeOutputFile")
        mask.name = "MaskOutput"
        mask.format.file_format = "PNG"
        mask.format.color_mode = "BW"
        mask.format.color_depth = "8"
        tree.links.new(render_layers.outputs["Alpha"], mask.inputs[0])
        nodes["mask"] = mask

    if args.with_depth:
        view_layer.use_pass_z = True
        depth = tree.nodes.new("CompositorNodeOutputFile")
        depth.name = "DepthOutput"
        depth.format.file_format = "OPEN_EXR"
        # Blender's OpenEXR writer exposes RGB/RGBA modes; the scalar Z pass
        # is stored in the available channel(s) by the compositor.
        depth.format.color_mode = "RGB"
        depth.format.color_depth = "32"
        depth.format.exr_codec = "ZIP"
        tree.links.new(render_layers.outputs["Depth"], depth.inputs[0])
        nodes["depth"] = depth

    if args.with_normal:
        view_layer.use_pass_normal = True
        normal = tree.nodes.new("CompositorNodeOutputFile")
        normal.name = "NormalOutput"
        normal.format.file_format = "OPEN_EXR"
        normal.format.color_mode = "RGB"
        normal.format.color_depth = "32"
        normal.format.exr_codec = "ZIP"
        tree.links.new(render_layers.outputs["Normal"], normal.inputs[0])
        nodes["normal"] = normal
    return nodes


def orbit_positions(
    count: int,
    radius: float,
    elevation_min: float,
    elevation_max: float,
    seed: int,
    target: Vector,
) -> list[Vector]:
    if count == 0:
        return []
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    phase = (seed * 0.6180339887498949 % 1.0) * 2.0 * math.pi
    low = math.sin(math.radians(elevation_min))
    high = math.sin(math.radians(elevation_max))
    result = []
    for index in range(count):
        fraction = (index + 0.5) / count
        z = low + fraction * (high - low)
        elevation = math.asin(z)
        azimuth = (phase + index * golden_angle) % (2.0 * math.pi)
        offset = Vector(
            (
                radius * math.cos(elevation) * math.cos(azimuth),
                radius * math.cos(elevation) * math.sin(azimuth),
                radius * math.sin(elevation),
            )
        )
        result.append(target + offset)
    return result


def matrix_to_list(matrix: Matrix) -> list[list[float]]:
    return [[float(matrix[row][column]) for column in range(4)] for row in range(4)]


def move_compositor_output(node: bpy.types.Node, destination: Path, prefix: str) -> None:
    candidates = sorted(glob.glob(str(destination.parent / f"{prefix}*")))
    if not candidates:
        raise RuntimeError(f"compositor did not create expected output: {destination.parent / prefix}")
    source = Path(candidates[-1])
    if destination.exists():
        destination.unlink()
    source.replace(destination)


def render_split(
    split: str,
    count: int,
    camera: bpy.types.Object,
    target: Vector,
    args: argparse.Namespace,
    pass_nodes: dict[str, bpy.types.Node],
) -> list[dict[str, object]]:
    output = args.output
    image_dir = output / split
    image_dir.mkdir(parents=True, exist_ok=True)
    pass_dirs = {}
    for pass_name in pass_nodes:
        pass_dir = output / pass_name / split
        pass_dir.mkdir(parents=True, exist_ok=True)
        pass_nodes[pass_name].base_path = str(pass_dir)
        pass_dirs[pass_name] = pass_dir

    positions = orbit_positions(
        count,
        args.camera_radius,
        args.elevation_min,
        args.elevation_max,
        args.seed + (0 if split == "train" else 1009),
        target,
    )
    frames = []
    scene = bpy.context.scene
    for index, position in enumerate(positions):
        point_camera(camera, position, target)
        stem = f"{index:04d}"
        scene.render.filepath = str(image_dir / f"{stem}.png")
        prefixes = {}
        for pass_name, node in pass_nodes.items():
            prefix = f".{pass_name}_{stem}_"
            node.file_slots[0].path = prefix
            prefixes[pass_name] = prefix
        bpy.ops.render.render(write_still=True)
        for pass_name, node in pass_nodes.items():
            extension = ".png" if pass_name == "mask" else ".exr"
            move_compositor_output(node, pass_dirs[pass_name] / f"{stem}{extension}", prefixes[pass_name])
        frames.append(
            {
                "file_path": f"./{split}/{stem}",
                "transform_matrix": matrix_to_list(camera.matrix_world),
            }
        )
        print(f"[static-data] rendered {split} {index + 1}/{count}", flush=True)
    return frames


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output = args.output.expanduser().resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    clear_scene()
    objects = import_asset(args.asset) if args.asset else create_primitive(args.primitive)
    meshes = mesh_objects(objects)
    if not meshes:
        raise RuntimeError("the imported asset contains no visible meshes")
    original_bounds, normalized_bounds, normalization_scale = normalize_objects(objects, args.target_extent)
    ensure_materials(objects)
    normalized_min = Vector(normalized_bounds["min"])
    normalized_max = Vector(normalized_bounds["max"])
    target = (normalized_min + normalized_max) * 0.5

    configure_render(args)
    configure_lighting(args.world_strength, args.target_extent)
    camera = add_camera(args.focal_length, args.sensor_width)
    pass_nodes = configure_passes(args)

    train_frames = render_split("train", args.train_views, camera, target, args, pass_nodes)
    test_frames = render_split("test", args.test_views, camera, target, args, pass_nodes)

    angle_x = float(camera.data.angle_x)
    focal_pixels = 0.5 * args.resolution / math.tan(0.5 * angle_x)
    common = {
        "camera_angle_x": angle_x,
        "fl_x": focal_pixels,
        "fl_y": focal_pixels,
        "cx": args.resolution / 2.0,
        "cy": args.resolution / 2.0,
        "w": args.resolution,
        "h": args.resolution,
        "aabb_scale": 4,
    }
    write_json(args.output / "transforms_train.json", {**common, "frames": train_frames})
    write_json(args.output / "transforms_test.json", {**common, "frames": test_frames})

    metadata = {
        "schema_version": 1,
        "generator": "deformable-baselines/static-data",
        "blender_version": bpy.app.version_string,
        "source": {
            "asset": str(args.asset) if args.asset else None,
            "primitive": args.primitive,
            "sha256": sha256(args.asset) if args.asset else None,
        },
        "object": {
            "mesh_count": len(meshes),
            "original_bounds": original_bounds,
            "normalized_bounds": normalized_bounds,
            "normalization_scale": normalization_scale,
            "physical_size_m": args.physical_size,
        },
        "render": {
            "engine": args.engine,
            "resolution": [args.resolution, args.resolution],
            "train_views": args.train_views,
            "test_views": args.test_views,
            "camera_radius": args.camera_radius,
            "elevation_degrees": [args.elevation_min, args.elevation_max],
            "focal_length_mm": args.focal_length,
            "sensor_width_mm": args.sensor_width,
            "world_strength": args.world_strength,
            "seed": args.seed,
            "passes": ["rgba", *pass_nodes.keys()],
        },
        "coordinate_convention": "OpenGL/Blender camera-to-world; camera looks along local -Z with +Y up",
    }
    write_json(args.output / "metadata.json", metadata)
    print(f"[static-data] dataset written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
