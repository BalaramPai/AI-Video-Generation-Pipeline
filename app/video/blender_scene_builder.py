import json
import math
import sys

import bpy
from mathutils import Vector


def _arguments():
    separator = sys.argv.index("--")
    return sys.argv[separator + 1 :]


def _look_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _create_object(item):
    primitive = item["primitive"]
    location = item["location"]
    if primitive == "asset":
        asset_path = item["asset_path"]
        extension = asset_path.rsplit(".", 1)[-1].lower()
        if extension == "obj" and hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=asset_path)
        elif extension == "obj":
            bpy.ops.import_scene.obj(filepath=asset_path)
        elif extension == "fbx":
            bpy.ops.import_scene.fbx(filepath=asset_path)
        elif extension in {"glb", "gltf"}:
            bpy.ops.import_scene.gltf(filepath=asset_path)
        elif extension == "stl" and hasattr(bpy.ops.wm, "stl_import"):
            bpy.ops.wm.stl_import(filepath=asset_path)
        elif extension == "stl":
            bpy.ops.import_mesh.stl(filepath=asset_path)
        elif extension == "ply" and hasattr(bpy.ops.wm, "ply_import"):
            bpy.ops.wm.ply_import(filepath=asset_path)
        elif extension == "ply":
            bpy.ops.import_mesh.ply(filepath=asset_path)
        elif extension == "dae":
            bpy.ops.wm.collada_import(filepath=asset_path)
        elif extension == "abc":
            bpy.ops.wm.alembic_import(filepath=asset_path)
        else:
            raise ValueError("Unsupported Blender asset format: " + extension)
        imported_objects = list(bpy.context.selected_objects)
        if not imported_objects:
            raise RuntimeError("Blender asset import produced no objects.")
        obj = imported_objects[0]
        obj.name = item["name"]
        for child in imported_objects[1:]:
            child.parent = obj
            child.matrix_parent_inverse = obj.matrix_world.inverted()
    elif primitive == "cube":
        bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    elif primitive == "uv_sphere":
        bpy.ops.mesh.primitive_uv_sphere_add(
            segments=32,
            ring_count=16,
            location=location,
        )
    elif primitive == "cylinder":
        bpy.ops.mesh.primitive_cylinder_add(
            vertices=32,
            radius=0.5,
            depth=1,
            location=location,
        )
    elif primitive == "plane":
        bpy.ops.mesh.primitive_plane_add(size=1, location=location)
    elif primitive == "wave_surface":
        width, depth = item["dimensions"][:2]
        amplitude = item.get("wave_amplitude", 0.02)
        frequency = item.get("wave_frequency", 1.0)
        columns = 48
        rows = 28
        vertices = []
        for row in range(rows + 1):
            y = (row / rows - 0.5) * depth
            for column in range(columns + 1):
                x = (column / columns - 0.5) * width
                phase_x = x * frequency * math.tau
                phase_y = y * frequency * math.tau
                z = amplitude * (
                    0.6 * math.sin(phase_x) * math.cos(phase_y)
                    + 0.4 * math.sin(phase_x + phase_y)
                )
                vertices.append((x, y, z))
        faces = []
        stride = columns + 1
        for row in range(rows):
            for column in range(columns):
                lower_left = row * stride + column
                faces.append(
                    (
                        lower_left,
                        lower_left + 1,
                        lower_left + stride + 1,
                        lower_left + stride,
                    )
                )
        mesh = bpy.data.meshes.new(item["name"] + "_Mesh")
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(item["name"], mesh)
        bpy.context.collection.objects.link(obj)
    else:
        raise ValueError("Unsupported primitive: " + primitive)
    if primitive not in {"asset", "wave_surface"}:
        obj = bpy.context.object
        obj.name = item["name"]
    if item.get("object_id"):
        obj["pipeline_object_id"] = item["object_id"]
    if item.get("description"):
        obj["pipeline_description"] = item["description"]
    obj.hide_render = item.get("hide_render", False)
    obj.location = location
    obj.rotation_euler = item["rotation_euler"]
    if primitive != "wave_surface":
        obj.dimensions = item["dimensions"]
        bpy.ops.object.transform_apply(
            location=False,
            rotation=False,
            scale=True,
        )

    material = bpy.data.materials.new(name=item["name"] + "_Material")
    material.diffuse_color = (
        item["color"][0],
        item["color"][1],
        item["color"][2],
        item.get("material_alpha", item["color"][3]),
    )
    material.use_nodes = True
    shader = material.node_tree.nodes.get("Principled BSDF")
    if shader is not None:
        shader.inputs["Base Color"].default_value = material.diffuse_color
        shader.inputs["Metallic"].default_value = item.get("metallic", 0.0)
        shader.inputs["Roughness"].default_value = item.get("roughness", 0.5)
        ior = shader.inputs.get("IOR")
        if ior is not None:
            ior.default_value = item.get("ior", 1.45)
        shader.inputs["Alpha"].default_value = item.get(
            "material_alpha",
            item["color"][3],
        )
        transmission = shader.inputs.get("Transmission Weight")
        if transmission is None:
            transmission = shader.inputs.get("Transmission")
        if transmission is not None:
            transmission.default_value = item.get("transmission", 0.0)
        emission_color = shader.inputs.get("Emission Color")
        if emission_color is not None:
            emission_color.default_value = material.diffuse_color
        emission_strength = shader.inputs.get("Emission Strength")
        if emission_strength is not None:
            emission_strength.default_value = item.get(
                "emission_strength",
                0.0,
            )
        if item.get("surface_noise", 0.0) > 0:
            nodes = material.node_tree.nodes
            noise = nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = item.get(
                "noise_scale",
                12.0,
            )
            bump = nodes.new("ShaderNodeBump")
            bump.inputs["Strength"].default_value = item["surface_noise"]
            bump.inputs["Distance"].default_value = 0.06
            material.node_tree.links.new(
                noise.outputs["Fac"],
                bump.inputs["Height"],
            )
            material.node_tree.links.new(
                bump.outputs["Normal"],
                shader.inputs["Normal"],
            )
    if item.get("material_alpha", item["color"][3]) < 1 and hasattr(
        material,
        "surface_render_method",
    ):
        material.surface_render_method = (
            "BLENDED"
            if item.get("transmission", 0.0) > 0
            else "DITHERED"
        )
    material_targets = imported_objects if primitive == "asset" else [obj]
    for target in material_targets:
        if hasattr(target.data, "materials"):
            target.data.materials.append(material)
        if item.get("object_id"):
            target["pipeline_object_id"] = item["object_id"]
        if item.get("description"):
            target["pipeline_description"] = item["description"]
    for keyframe in item.get("keyframes", []):
        frame = int(keyframe["frame"])
        for attribute in (
            "location",
            "rotation_euler",
            "scale",
            "hide_render",
        ):
            value = keyframe.get(attribute)
            if value is not None:
                setattr(obj, attribute, value)
                obj.keyframe_insert(data_path=attribute, frame=frame)
        interpolation = keyframe.get("interpolation")
        if (
            interpolation is not None
            and obj.animation_data is not None
            and obj.animation_data.action is not None
        ):
            action = obj.animation_data.action
            if hasattr(action, "fcurves"):
                curves = action.fcurves
            else:
                curves = (
                    curve
                    for layer in action.layers
                    for strip in layer.strips
                    for channelbag in strip.channelbags
                    for curve in channelbag.fcurves
                )
            for curve in curves:
                for point in curve.keyframe_points:
                    if round(point.co.x) == frame:
                        point.interpolation = interpolation
    if item.get("smooth_shading", False) and obj.type == "MESH":
        for polygon in obj.data.polygons:
            polygon.use_smooth = item.get("smooth_shading", False)
    if item.get("bevel_width", 0) > 0 and obj.type == "MESH":
        bevel = obj.modifiers.new(name="PipelineBevel", type="BEVEL")
        bevel.width = item["bevel_width"]
        bevel.segments = 2
        bevel.limit_method = "ANGLE"
        bevel.angle_limit = 0.35
    return obj


def _insert_relationship_constraint(scene, owner, parent, frame, name):
    scene.frame_set(frame)
    bpy.context.view_layer.update()
    constraint = owner.constraints.new(type="CHILD_OF")
    constraint.name = name
    constraint.target = parent
    constraint.influence = 0.0
    bpy.context.view_layer.update()
    constraint.inverse_matrix = parent.matrix_world.inverted()
    return constraint


def _apply_relationship_keyframes(scene, specification, objects_by_id):
    active_constraints = {}
    scene.frame_set(scene.frame_start)
    for relationship in specification.get("relationship_keyframes", []):
        if relationship["operation"] == "initial":
            owner = objects_by_id[relationship["entity_id"]]
            parent = objects_by_id[relationship["parent_entity_id"]]
            constraint = _insert_relationship_constraint(
                scene,
                owner,
                parent,
                relationship["frame"],
                "PipelineInitial_" + relationship["entity_id"],
            )
            constraint.influence = 1.0
            active_constraints[relationship["entity_id"]] = constraint

    for relationship in sorted(
        (
            item
            for item in specification.get("relationship_keyframes", [])
            if item["operation"] != "initial"
        ),
        key=lambda item: (item["frame"], item.get("sequence_order", 0)),
    ):
        entity_id = relationship["entity_id"]
        owner = objects_by_id[entity_id]
        frame = relationship["frame"]
        previous_frame = max(scene.frame_start, frame - 1)
        operation = relationship["operation"]
        if operation in {"attach", "place", "transfer"}:
            previous = active_constraints.get(entity_id)
            if previous is not None:
                scene.frame_set(previous_frame)
                previous.influence = 1.0
                previous.keyframe_insert(
                    data_path="influence",
                    frame=previous_frame,
                )
                for channel in (
                    "location",
                    "rotation_euler",
                    "scale",
                ):
                    owner.keyframe_insert(
                        data_path=channel,
                        frame=previous_frame,
                    )
                scene.frame_set(frame)
                bpy.context.view_layer.update()
                world_transform = owner.matrix_world.copy()
                previous.influence = 0.0
                previous.keyframe_insert(
                    data_path="influence",
                    frame=frame,
                )
                owner.matrix_world = world_transform
                for channel in (
                    "location",
                    "rotation_euler",
                    "scale",
                ):
                    owner.keyframe_insert(data_path=channel, frame=frame)
            parent = objects_by_id[relationship["parent_entity_id"]]
            constraint = _insert_relationship_constraint(
                scene,
                owner,
                parent,
                frame,
                "Pipeline_" + relationship.get("action_id", entity_id),
            )
            if frame > scene.frame_start:
                constraint.influence = 0.0
                constraint.keyframe_insert(
                    data_path="influence",
                    frame=previous_frame,
                )
            constraint.influence = 1.0
            constraint.keyframe_insert(data_path="influence", frame=frame)
            active_constraints[entity_id] = constraint
        elif operation == "detach":
            constraint = active_constraints.get(entity_id)
            if constraint is None:
                raise RuntimeError(
                    "Cannot detach entity without an active parent "
                    "relationship: " + entity_id
                )
            if frame > scene.frame_start:
                scene.frame_set(previous_frame)
                constraint.influence = 1.0
                bpy.context.view_layer.update()
                world_transform = owner.matrix_world.copy()
                constraint.keyframe_insert(
                    data_path="influence",
                    frame=previous_frame,
                )
            else:
                scene.frame_set(frame)
                bpy.context.view_layer.update()
                world_transform = owner.matrix_world.copy()
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            constraint.influence = 0.0
            constraint.keyframe_insert(data_path="influence", frame=frame)
            bpy.context.view_layer.update()
            owner.matrix_world = world_transform
            for channel in ("location", "rotation_euler", "scale"):
                owner.keyframe_insert(data_path=channel, frame=frame)
            del active_constraints[entity_id]

    scene.frame_set(scene.frame_start)


def main():
    arguments = _arguments()
    specification_path, output_path, output_type = arguments
    with open(specification_path, encoding="utf-8") as source:
        specification = json.load(source)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.render.resolution_x = specification["resolution"][0]
    scene.render.resolution_y = specification["resolution"][1]
    scene.render.resolution_percentage = 100
    scene.render.fps = specification["frame_rate"]
    scene.frame_start = specification["frame_start"]
    scene.frame_end = specification["frame_end"]
    scene.world.color = specification["world_color"]
    scene.render.film_transparent = specification.get(
        "transparent_background",
        False,
    )

    objects_by_id = {}
    for item in specification["objects"]:
        obj = _create_object(item)
        object_id = item.get("object_id")
        if object_id:
            objects_by_id[object_id] = obj
    _apply_relationship_keyframes(scene, specification, objects_by_id)
    scene["pipeline_action_events"] = json.dumps(
        specification.get("action_events", [])
    )

    bpy.ops.object.camera_add(location=specification["camera_location"])
    camera = bpy.context.object
    camera.name = "PipelineCamera"
    camera.data.lens = specification["camera_lens_mm"]
    scene.camera = camera
    camera_keyframes = specification.get("camera_keyframes", [])
    if camera_keyframes:
        target = bpy.data.objects.new("PipelineCameraTarget", None)
        bpy.context.collection.objects.link(target)
        target.location = specification["camera_target"]
        tracking = camera.constraints.new(type="TRACK_TO")
        tracking.target = target
        tracking.track_axis = "TRACK_NEGATIVE_Z"
        tracking.up_axis = "UP_Y"
        for keyframe in camera_keyframes:
            frame = int(keyframe["frame"])
            camera.location = keyframe.get("location", camera.location)
            target.location = keyframe.get("target", target.location)
            camera.data.lens = keyframe.get("lens_mm", camera.data.lens)
            camera.keyframe_insert(data_path="location", frame=frame)
            target.keyframe_insert(data_path="location", frame=frame)
            camera.data.keyframe_insert(data_path="lens", frame=frame)
    else:
        _look_at(camera, specification["camera_target"])

    for index, light_specification in enumerate(
        specification.get("lights", [])
    ):
        bpy.ops.object.light_add(
            type=light_specification["light_type"],
            location=light_specification["location"],
        )
        light = bpy.context.object
        light.name = f"PipelineLight{index + 1}"
        light.data.energy = light_specification["energy"]
        light.data.color = light_specification["color"]
        if light_specification["light_type"] == "AREA":
            light.data.shape = "DISK"
            light.data.size = light_specification["size"]
        _look_at(light, (0, 0, 0))

    engine_items = scene.render.bl_rna.properties["engine"].enum_items
    available_engines = {item.identifier for item in engine_items}
    if "BLENDER_EEVEE_NEXT" in available_engines:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    elif "BLENDER_EEVEE" in available_engines:
        scene.render.engine = "BLENDER_EEVEE"
    else:
        raise RuntimeError(
            "Blender must provide the EEVEE or EEVEE Next render engine."
        )
    if scene.render.engine == "BLENDER_EEVEE" and hasattr(scene, "eevee"):
        scene.eevee.taa_render_samples = specification.get(
            "render_samples",
            32,
        )
        scene.eevee.use_shadows = True
        scene.eevee.shadow_pool_size = "1024"
        if specification.get("ambient_occlusion", False):
            scene.eevee.use_fast_gi = True
            scene.eevee.fast_gi_quality = 0.65
    is_jpeg = output_path.lower().endswith((".jpg", ".jpeg"))
    scene.render.image_settings.color_mode = "RGB" if is_jpeg else "RGBA"
    scene.view_settings.view_transform = "AgX"
    scene.render.image_settings.file_format = (
        "JPEG" if is_jpeg else "PNG"
    )
    scene.render.filepath = output_path
    if output_type == "still":
        scene.frame_set(
            specification.get("still_frame")
            or specification["frame_start"]
        )
        bpy.ops.render.render(write_still=True)
        return

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = (
        "RGBA"
        if specification.get("transparent_background", False)
        else "RGB"
    )
    scene.render.filepath = output_path
    bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
