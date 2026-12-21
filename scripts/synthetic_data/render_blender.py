#!/usr/bin/env python3
"""Render a procedural deformable-object sequence from inside Blender."""

from __future__ import annotations

import argparse
import glob
import json
import math
import pickle
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenario", choices=("cloth_push",), default="cloth_push")
    parser.add_argument("--frames", type=int, default=90)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--engine", choices=("eevee", "cycles"), default="eevee")
    parser.add_argument("--cycles-samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-blend", action="store_true")
    return parser.parse_args(argv)


def clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for datablocks in (
        bpy.data.meshes,
        bpy.data.curves,
        bpy.data.materials,
        bpy.data.cameras,
        bpy.data.lights,
    ):
        for datablock in list(datablocks):
            if datablock.users == 0:
                datablocks.remove(datablock)


def make_material(
    name: str, color: tuple[float, float, float, float], roughness: float
) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.diffuse_color = color
    material.use_nodes = True
    principled = material.node_tree.nodes.get("Principled BSDF")
    if principled:
        principled.inputs["Base Color"].default_value = color
        principled.inputs["Roughness"].default_value = roughness
    return material


def make_emission_material(
    name: str, color: tuple[float, float, float, float]
) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.diffuse_color = color
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    output = nodes.new("ShaderNodeOutputMaterial")
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = color
    emission.inputs["Strength"].default_value = 1.0
    material.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return material


def add_cloth(frames: int) -> bpy.types.Object:
    columns = 25
    rows = 25
    width = 0.60
    height = 0.60
    bottom = 0.22
    vertices = []
    faces = []
    for row in range(rows):
        z = bottom + height * row / (rows - 1)
        for column in range(columns):
            x = -width / 2 + width * column / (columns - 1)
            vertices.append((x, 0.0, z))
    for row in range(rows - 1):
        for column in range(columns - 1):
            a = row * columns + column
            faces.append((a, a + 1, a + columns + 1, a + columns))

    mesh = bpy.data.meshes.new("SyntheticClothMesh")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    cloth = bpy.data.objects.new("cloth", mesh)
    bpy.context.scene.collection.objects.link(cloth)
    cloth.pass_index = 1
    cloth.data.materials.append(make_material("ClothBlue", (0.04, 0.22, 0.72, 1.0), 0.65))

    pin_group = cloth.vertex_groups.new(name="PinnedTop")
    pin_group.add(list(range((rows - 1) * columns, rows * columns)), 1.0, "REPLACE")

    bpy.context.view_layer.objects.active = cloth
    cloth.select_set(True)
    cloth_modifier = cloth.modifiers.new("ClothPhysics", "CLOTH")
    settings = cloth_modifier.settings
    settings.quality = 8
    settings.mass = 0.3
    settings.tension_stiffness = 18.0
    settings.compression_stiffness = 18.0
    settings.shear_stiffness = 8.0
    settings.bending_stiffness = 0.45
    settings.vertex_group_mass = pin_group.name
    cloth_modifier.collision_settings.use_collision = True
    cloth_modifier.collision_settings.distance_min = 0.004
    cloth_modifier.point_cache.frame_start = 1
    cloth_modifier.point_cache.frame_end = frames

    solidify = cloth.modifiers.new("VisibleThickness", "SOLIDIFY")
    solidify.thickness = 0.004
    solidify.offset = 0.0
    cloth.select_set(False)
    return cloth


def add_controller(frames: int) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=0.085)
    controller = bpy.context.active_object
    controller.name = "hand"
    controller.pass_index = 2
    controller.data.materials.append(make_material("ControllerRed", (0.80, 0.04, 0.025, 1.0), 0.35))
    bpy.ops.object.shade_smooth()
    bpy.context.view_layer.objects.active = controller
    bpy.ops.object.modifier_add(type="COLLISION")

    controller.location = (0.0, -0.25, 0.50)
    controller.keyframe_insert(data_path="location", frame=1)
    approach = max(2, round(frames * 0.25))
    press = max(approach + 1, round(frames * 0.58))
    controller.location = (0.0, -0.15, 0.50)
    controller.keyframe_insert(data_path="location", frame=approach)
    controller.location = (0.0, 0.035, 0.50)
    controller.keyframe_insert(data_path="location", frame=press)
    controller.location = (0.0, -0.25, 0.50)
    controller.keyframe_insert(data_path="location", frame=frames)
    if controller.animation_data and controller.animation_data.action:
        for curve in controller.animation_data.action.fcurves:
            for point in curve.keyframe_points:
                point.interpolation = "LINEAR"
    return controller


def add_support_and_floor() -> None:
    material = make_material("NeutralGray", (0.28, 0.30, 0.33, 1.0), 0.78)
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.018, depth=0.72, location=(0.0, 0.0, 0.84))
    rod = bpy.context.active_object
    rod.name = "support_rod"
    rod.rotation_euler[1] = math.pi / 2
    rod.data.materials.append(material)

    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "floor"
    floor.data.materials.append(material)
    bpy.context.view_layer.objects.active = floor
    bpy.ops.object.modifier_add(type="COLLISION")


def point_at(obj: bpy.types.Object, location: Vector, target: Vector) -> None:
    obj.location = location
    obj.rotation_euler = (target - location).to_track_quat("-Z", "Y").to_euler()


def add_light(
    name: str, location: tuple[float, float, float], energy: float, size: float
) -> None:
    data = bpy.data.lights.new(name, type="AREA")
    data.energy = energy
    data.shape = "DISK"
    data.size = size
    light = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(light)
    point_at(light, Vector(location), Vector((0.0, 0.0, 0.50)))


def add_cameras(width: int, height: int) -> tuple[list[bpy.types.Object], np.ndarray]:
    focal_length = 42.0
    sensor_width = 36.0
    locations = (
        (0.0, -1.20, 0.58),
        (-0.55, -1.05, 0.62),
        (0.55, -1.05, 0.62),
    )
    target = Vector((0.0, 0.0, 0.50))
    cameras = []
    for index, location in enumerate(locations):
        data = bpy.data.cameras.new(f"camera_{index}")
        data.lens = focal_length
        data.sensor_width = sensor_width
        data.sensor_fit = "HORIZONTAL"
        data.dof.use_dof = False
        camera = bpy.data.objects.new(f"camera_{index}", data)
        bpy.context.scene.collection.objects.link(camera)
        point_at(camera, Vector(location), target)
        cameras.append(camera)
    focal_pixels = focal_length / sensor_width * width
    intrinsic = np.array(
        [
            [focal_pixels, 0.0, width / 2.0],
            [0.0, focal_pixels, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return cameras, np.repeat(intrinsic[None], len(cameras), axis=0)


def configure_scene(args: argparse.Namespace) -> None:
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = args.frames
    scene.render.fps = args.fps
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = False
    scene.render.use_file_extension = True
    scene.render.use_overwrite = True
    scene.render.use_placeholder = False
    scene.render.image_settings.color_management = "FOLLOW_SCENE"
    if args.engine == "cycles":
        scene.render.engine = "CYCLES"
    else:
        available_engines = {
            item.identifier
            for item in scene.render.bl_rna.properties["engine"].enum_items
        }
        eevee_engine = (
            "BLENDER_EEVEE_NEXT"
            if "BLENDER_EEVEE_NEXT" in available_engines
            else "BLENDER_EEVEE"
        )
        scene.render.engine = eevee_engine
        if hasattr(scene, "eevee"):
            scene.eevee.taa_render_samples = 16
    if args.engine == "cycles":
        scene.cycles.samples = args.cycles_samples
        scene.cycles.use_denoising = True
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.image_settings.color_management = "FOLLOW_SCENE"

    world = bpy.data.worlds.new("SyntheticWorld")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.055, 0.065, 0.085, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.35
    scene.world = world
    add_light("Key", (1.0, -1.3, 1.8), 500.0, 1.2)
    add_light("Fill", (-1.1, -0.8, 1.2), 300.0, 1.4)


def configure_compositor() -> bpy.types.Node:
    scene = bpy.context.scene
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    layer = scene.view_layers[0]
    layer.use_pass_z = True
    layer.update_render_passes()
    render_layers = tree.nodes.new("CompositorNodeRLayers")

    depth = tree.nodes.new("CompositorNodeOutputFile")
    depth.name = "DepthOutput"
    depth.format.file_format = "OPEN_EXR"
    depth.format.color_mode = "RGB"
    depth.format.color_depth = "32"
    depth.format.exr_codec = "ZIP"
    tree.links.new(render_layers.outputs["Depth"], depth.inputs[0])

    return depth


def save_binary_mask(mask: np.ndarray, destination: Path) -> None:
    height, width = mask.shape
    rgba = np.empty((height, width, 4), dtype=np.float32)
    rgba[:, :, :3] = mask[:, :, None]
    rgba[:, :, 3] = 1.0
    image = bpy.data.images.new(
        f"mask_{destination.parent.name}_{destination.stem}", width=width, height=height
    )
    try:
        image.colorspace_settings.name = "Non-Color"
        image.pixels.foreach_set(rgba.reshape(-1))
        image.filepath_raw = str(destination)
        image.file_format = "PNG"
        image.save()
    finally:
        bpy.data.images.remove(image)


def render_masks(
    output: Path,
    temporary: Path,
    camera_index: int,
    frame_index: int,
    cloth: bpy.types.Object,
    controller: bpy.types.Object,
    label_materials: dict[str, bpy.types.Material],
) -> None:
    scene = bpy.context.scene
    original_use_nodes = scene.use_nodes
    original_meshes = [obj for obj in scene.objects if obj.type == "MESH"]
    original_visibility = [(obj, obj.hide_render) for obj in original_meshes]
    label_objects = []
    label_meshes = []
    label_path = temporary / f"labels_c{camera_index}_f{frame_index}.png"
    try:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for source, label in ((cloth, "cloth"), (controller, "hand")):
            evaluated = source.evaluated_get(depsgraph)
            mesh = bpy.data.meshes.new_from_object(evaluated, depsgraph=depsgraph)
            label_object = bpy.data.objects.new(f"label_{label}", mesh)
            scene.collection.objects.link(label_object)
            label_object.matrix_world = source.matrix_world.copy()
            label_object.data.materials.clear()
            label_object.data.materials.append(label_materials[label])
            label_objects.append(label_object)
            label_meshes.append(mesh)
        for obj in original_meshes:
            obj.hide_render = True
        scene.use_nodes = False
        scene.render.filepath = str(label_path)
        bpy.ops.render.render(write_still=True)
    finally:
        scene.use_nodes = original_use_nodes
        for obj, hidden in original_visibility:
            obj.hide_render = hidden
        for obj in label_objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in label_meshes:
            bpy.data.meshes.remove(mesh)

    image = bpy.data.images.load(str(label_path), check_existing=False)
    try:
        pixels = np.asarray(image.pixels[:], dtype=np.float32).reshape(
            image.size[1], image.size[0], 4
        )
    finally:
        bpy.data.images.remove(image)
    red, green, blue = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]
    cloth_mask = (
        (red > 0.5) & (red > green + 0.05) & (red > blue + 0.05)
    ).astype(np.float32)
    hand_mask = (
        (green > 0.5) & (green > red + 0.05) & (green > blue + 0.05)
    ).astype(np.float32)
    save_binary_mask(
        cloth_mask, output / "mask" / str(camera_index) / "0" / f"{frame_index}.png"
    )
    save_binary_mask(
        hand_mask, output / "mask" / str(camera_index) / "1" / f"{frame_index}.png"
    )
    label_path.unlink()


def c2w_for_opencv(camera: bpy.types.Object) -> np.ndarray:
    """Convert Blender camera axes to OpenCV camera coordinates.

    Blender cameras use +X right, +Y up, and -Z forward. RGB-D unprojection in
    PhysTwin and the synthetic EMPM path uses +X right, +Y down, and +Z forward.
    """

    blender_c2w = np.array(camera.matrix_world, dtype=np.float64)
    opencv_to_blender = np.diag([1.0, -1.0, -1.0, 1.0])
    return blender_c2w @ opencv_to_blender


def newest_output(directory: Path, prefix: str) -> Path:
    candidates = sorted(glob.glob(str(directory / f"{prefix}*")))
    if not candidates:
        raise RuntimeError(f"missing compositor output: {directory / prefix}")
    return Path(candidates[-1])


def load_depth_as_millimeters(
    path: Path, width: int, height: int, intrinsic: np.ndarray
) -> np.ndarray:
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        pixels = np.asarray(image.pixels[:], dtype=np.float32).reshape(
            image.size[1], image.size[0], 4
        )
    finally:
        bpy.data.images.remove(image)
    # Blender image buffers are bottom-to-top; PNG/NumPy consumers are top-to-bottom.
    ray_distance = np.flipud(pixels[:, :, 0])
    yy, xx = np.indices((height, width), dtype=np.float32)
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    cx, cy = intrinsic[0, 2], intrinsic[1, 2]
    ray_scale = np.sqrt(1.0 + ((xx - cx) / fx) ** 2 + ((yy - cy) / fy) ** 2)
    axial_depth = ray_distance / ray_scale
    invalid = (~np.isfinite(axial_depth)) | (axial_depth <= 0.0) | (axial_depth > 20.0)
    axial_depth[invalid] = 0.0
    return np.clip(np.rint(axial_depth * 1000.0), 0, 65535).astype(np.uint16)


def evaluated_vertices(obj: bpy.types.Object) -> np.ndarray:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    try:
        transform = np.array(evaluated.matrix_world, dtype=np.float64)
        vertices = np.ones((len(mesh.vertices), 4), dtype=np.float64)
        vertices[:, :3] = np.array([vertex.co[:] for vertex in mesh.vertices])
        return (transform @ vertices.T).T[:, :3].astype(np.float32)
    finally:
        evaluated.to_mesh_clear()


def render(args: argparse.Namespace) -> None:
    output = args.output.expanduser().resolve()
    random.seed(args.seed)
    np.random.seed(args.seed)
    clear_scene()
    configure_scene(args)
    cloth = add_cloth(args.frames)
    controller = add_controller(args.frames)
    add_support_and_floor()
    cameras, intrinsics = add_cameras(args.width, args.height)
    depth_node = configure_compositor()
    bpy.context.scene.frame_set(1)
    bpy.ops.ptcache.bake_all(bake=True)
    if not cloth.modifiers["ClothPhysics"].point_cache.is_baked:
        raise RuntimeError("Blender cloth cache did not bake successfully")
    label_materials = {
        "cloth": make_emission_material("LabelCloth", (1.0, 0.0, 0.0, 1.0)),
        "hand": make_emission_material("LabelHand", (0.0, 1.0, 0.0, 1.0)),
    }

    for camera_index in range(3):
        (output / "color" / str(camera_index)).mkdir(parents=True, exist_ok=True)
        (output / "depth" / str(camera_index)).mkdir(parents=True, exist_ok=True)
        (output / "mask" / str(camera_index) / "0").mkdir(parents=True, exist_ok=True)
        (output / "mask" / str(camera_index) / "1").mkdir(parents=True, exist_ok=True)
    temporary = output / ".render_tmp"
    temporary.mkdir(parents=True, exist_ok=True)
    vertex_dir = output / "ground_truth" / "vertices"
    vertex_dir.mkdir(parents=True, exist_ok=True)

    c2ws = [c2w_for_opencv(camera) for camera in cameras]
    with (output / "calibrate.pkl").open("wb") as stream:
        pickle.dump(c2ws, stream, protocol=4)

    controller_poses = []
    object_centroids = []
    scene = bpy.context.scene
    for frame_index in range(args.frames):
        blender_frame = frame_index + 1
        scene.frame_set(blender_frame)
        bpy.context.view_layer.update()
        vertices = evaluated_vertices(cloth)
        np.savez_compressed(vertex_dir / f"{frame_index}.npz", vertices=vertices)
        object_centroids.append(vertices.mean(axis=0))
        controller_poses.append(np.array(controller.matrix_world, dtype=np.float64))

        for camera_index, camera in enumerate(cameras):
            scene.camera = camera
            scene.render.filepath = str(output / "color" / str(camera_index) / f"{frame_index}.png")
            depth_prefix = f"depth_c{camera_index}_f{frame_index}_"
            depth_node.base_path = str(temporary)
            depth_node.file_slots[0].path = depth_prefix

            bpy.ops.render.render(write_still=True)

            depth_source = newest_output(temporary, depth_prefix)
            depth_mm = load_depth_as_millimeters(
                depth_source,
                args.width,
                args.height,
                intrinsics[camera_index],
            )
            np.save(output / "depth" / str(camera_index) / f"{frame_index}.npy", depth_mm)
            depth_source.unlink()
            render_masks(
                output,
                temporary,
                camera_index,
                frame_index,
                cloth,
                controller,
                label_materials,
            )

        print(f"[synthetic-data] rendered frame {frame_index + 1}/{args.frames}", flush=True)

    controller_poses_array = np.stack(controller_poses)
    positions = controller_poses_array[:, :3, 3]
    velocities = np.zeros_like(positions)
    velocities[1:] = (positions[1:] - positions[:-1]) * args.fps
    np.savez_compressed(
        output / "actions.npz",
        controller_poses=controller_poses_array,
        controller_positions=positions,
        controller_velocities=velocities,
        object_centroids=np.stack(object_centroids),
    )

    for camera_index in range(3):
        (output / "mask" / f"mask_info_{camera_index}.json").write_text(
            json.dumps({"0": "cloth", "1": "hand"}, indent=2) + "\n",
            encoding="utf-8",
        )

    metadata = {
        "format": "phystwin-empm-raw-v2",
        "scenario": args.scenario,
        "frame_num": args.frames,
        "fps": args.fps,
        "WH": [args.width, args.height],
        "intrinsics": intrinsics.tolist(),
        "serial_numbers": ["synthetic_0", "synthetic_1", "synthetic_2"],
        "camera_count": len(cameras),
        "exact_masks": True,
        "apply_empm_camera_1_offset": False,
        "depth": {
            "unit": "millimeter",
            "dtype": "uint16",
            "definition": "axial camera depth",
            "invalid_value": 0,
        },
        "camera_convention": {
            "matrix": "camera_to_world",
            "coordinates": "opencv",
            "forward": "+Z",
            "down": "+Y",
            "right": "+X",
            "note": "calibrate.pkl maps OpenCV camera coordinates to Blender world coordinates.",
        },
        "objects": {
            "deformable": {"name": "cloth", "mask_id": 0},
            "controller": {"name": "hand", "mask_id": 1},
        },
        "physics": {
            "solver": "Blender Cloth",
            "ground_truth_is_mpm_compatible": False,
            "cloth": {
                "mass": 0.3,
                "tension_stiffness": 18.0,
                "compression_stiffness": 18.0,
                "shear_stiffness": 8.0,
                "bending_stiffness": 0.45,
            },
        },
        "render": {
            "engine": args.engine,
            "cycles_samples": args.cycles_samples if args.engine == "cycles" else None,
            "seed": args.seed,
        },
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    temporary.rmdir()
    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(output / "scene.blend"))


if __name__ == "__main__":
    render(parse_args())
