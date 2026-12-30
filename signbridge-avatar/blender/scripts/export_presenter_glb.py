"""SignBridge AI M5C — Export uncompressed WebGL-ready signbridge_presenter.glb & presenter_rig_meta.json.

Run inside Blender with signbridge_presenter_export.blend open:
    python/exec export_presenter_glb.py
Outputs:
    - signbridge-avatar/exports/signbridge_presenter.glb
    - signbridge-avatar/exports/metadata/presenter_rig_meta.json
"""
import json
import math
import os
import struct
import bpy
from mathutils import Vector, Quaternion

DEFAULT_GLB_PATH = r"C:\Users\karth\Projects\signbridge-ai\signbridge-avatar\exports\signbridge_presenter.glb"
DEFAULT_META_PATH = r"C:\Users\karth\Projects\signbridge-ai\signbridge-avatar\exports\metadata\presenter_rig_meta.json"
ARMATURE_NAME = "Presenter_Armature"
EXPECTED_MESHES = [
    "MPFB2_Outer_Body",
    "MPFB2_Outer_Eyes",
    "MPFB2_Outer_Eyebrows",
    "MPFB2_Outer_Eyelashes",
    "MPFB2_Outer_Hair",
    "MPFB2_Outer_Top",
    "MPFB2_Outer_Pants",
    "MPFB2_Outer_Shoes",
]


def measure_bend_axes(rig):
    """Measure exact rest-pose local axes (+X/+Y/+Z) on key signing joints via +20 deg test vectors."""
    prev_pos = rig.data.pose_position
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    mw = rig.matrix_world

    def axis_info(bone_name, local_axis, deg=20.0):
        b = rig.data.bones[bone_name]
        bm = (mw @ b.matrix_local).to_3x3()
        ax_map = {"X": Vector((1, 0, 0)), "Y": Vector((0, 1, 0)), "Z": Vector((0, 0, 1))}
        ax_w = (bm @ ax_map[local_axis]).normalized()
        d_rest = (mw @ b.tail_local) - (mw @ b.head_local)
        q = Quaternion(ax_w, math.radians(deg))
        delta_mm = ((q @ d_rest) - d_rest) * 1000.0
        return [round(v, 2) for v in delta_mm]

    def palm_axes(side):
        w = mw @ rig.data.bones[f"wrist.{side}"].head_local
        i1 = mw @ rig.data.bones[f"finger2-1.{side}"].head_local
        m1 = mw @ rig.data.bones[f"finger3-1.{side}"].head_local
        l1 = mw @ rig.data.bones[f"finger5-1.{side}"].head_local
        sign = -1.0 if side == "L" else 1.0
        pn = (i1 - l1).cross(m1 - w).normalized() * sign
        pup = (m1 - w).normalized()
        rad = (i1 - l1).normalized()
        return {"palm_normal_rest": [round(x, 4) for x in pn], "palm_up_rest": [round(x, 4) for x in pup], "radial_rest": [round(x, 4) for x in rad]}

    axes = {
        "coordinate_note": "Blender rest-pose is Z-up, facing -Y; glTF export uses Y-up (facing +Z after +90 deg X conversion). Axes below are bone-LOCAL in the rig.",
        "measured_plus20deg_tip_delta_mm": {
            "lowerarm01.R_+X": axis_info("lowerarm01.R", "X", 20.0),
            "lowerarm01.R_+Z": axis_info("lowerarm01.R", "Z", 20.0),
            "wrist.R_+X": axis_info("wrist.R", "X", 20.0),
            "wrist.R_+Z": axis_info("wrist.R", "Z", 20.0),
            "finger2-2.R_+X": axis_info("finger2-2.R", "X", 20.0),
            "finger2-2.R_+Z": axis_info("finger2-2.R", "Z", 20.0),
            "finger2-2.L_+X": axis_info("finger2-2.L", "X", 20.0),
            "finger2-2.L_+Z": axis_info("finger2-2.L", "Z", 20.0),
        },
        "anatomical_bend_axes": {
            "elbow_flexion": {"L": {"axis": "+X", "note": "forearm forward/up toward shoulder"}, "R": {"axis": "+X", "note": "forearm forward/up toward shoulder"}},
            "forearm_twist": {"L": {"axis": "+Y", "split": {"lowerarm02": 0.55, "wrist": 0.45}}, "R": {"axis": "+Y", "split": {"lowerarm02": 0.55, "wrist": 0.45}}},
            "wrist_flexion": {"L": {"axis": "+X", "note": "palm toward inner forearm"}, "R": {"axis": "+X", "note": "palm toward inner forearm"}},
            "wrist_deviation": {"L": {"axis": "+Z", "note": "radial/ulnar deviation"}, "R": {"axis": "+Z", "note": "radial/ulnar deviation"}},
            "finger_curl_rule": {
                "method": "Compute knuckle_hinge = normalize((MCP_head - wrist_head) x palm_normal) once per ray; positive rotation curls MCP/PIP/DIP toward palm without gimbal flip.",
                "palm_normal_sign": {"L": -1.0, "R": 1.0},
                "splay_sign_around_palm_normal": {"L": 1.0, "R": -1.0},
                "local_curl_primary_axis": "+X",
            },
        },
        "rest_palm_frames": {"L": palm_axes("L"), "R": palm_axes("R")},
    }
    rig.data.pose_position = prev_pos
    bpy.context.view_layer.update()
    return axes


def parse_glb_json(glb_path):
    """Read and parse the JSON chunk directly from a binary .glb file."""
    with open(glb_path, "rb") as f:
        magic, version, total_length = struct.unpack("<4sII", f.read(12))
        if magic != b"glTF":
            raise ValueError(f"Invalid GLB magic: {magic}")
        chunk_len, chunk_type = struct.unpack("<II", f.read(8))
        if chunk_type != 0x4E4F534A:  # JSON
            raise ValueError(f"Expected JSON chunk first, got {hex(chunk_type)}")
        gltf = json.loads(f.read(chunk_len).decode("utf-8"))
    return {"version": version, "total_bytes": total_length, "gltf": gltf}


def export_glb_and_meta(glb_path=DEFAULT_GLB_PATH, meta_path=DEFAULT_META_PATH):
    scene = bpy.context.scene
    rig = bpy.data.objects[ARMATURE_NAME]
    meshes = [bpy.data.objects[n] for n in EXPECTED_MESHES]

    os.makedirs(os.path.dirname(glb_path), exist_ok=True)
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)

    # Ensure Frame 1, Basis shape keys == 0.0, POSE mode, action_slot bound
    rig.data.pose_position = "POSE"
    for obj in meshes:
        if obj.data.shape_keys:
            obj.active_shape_key_index = 0
            for kb in obj.data.shape_keys.key_blocks:
                if kb.name != "Basis":
                    kb.value = 0.0
    if rig.animation_data and rig.animation_data.action and hasattr(rig.animation_data, "action_slot"):
        if rig.animation_data.action_slot is None and rig.animation_data.action.slots:
            rig.animation_data.action_slot = rig.animation_data.action.slots[0]
    scene.frame_set(1)
    bpy.context.view_layer.update()

    # Select ONLY Presenter_Armature + 8 MPFB2_Outer_* meshes
    bpy.ops.object.select_all(action="DESELECT")
    rig.hide_viewport = False
    rig.select_set(True)
    for m in meshes:
        m.hide_viewport = False
        m.select_set(True)
    bpy.context.view_layer.objects.active = rig

    # Export uncompressed WebGL-ready GLB
    export_kwargs = dict(
        filepath=glb_path,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_skins=True,
        export_influence_nb=4,
        export_all_influences=False,
        export_def_bones=False,
        export_morph=True,
        export_morph_normal=True,
        export_morph_tangent=False,
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_nla_strips=False,
        export_frame_range=True,
        export_frame_step=1,
        export_force_sampling=True,
        export_anim_slide_to_zero=True,
        export_reset_pose_bones=True,
        export_draco_mesh_compression_enable=False,
        export_cameras=False,
        export_lights=False,
    )
    bpy.ops.export_scene.gltf(**export_kwargs)

    parsed = parse_glb_json(glb_path)
    gltf = parsed["gltf"]
    anims = gltf.get("animations", [])
    used_nla_fallback = False

    # Fallback if Blender 4.5 slotted action dropped out in ACTIONS mode
    if not anims and rig.animation_data and rig.animation_data.action:
        print("WARNING: ACTIONS mode exported 0 animations — retrying via NLA track 'Native_M5_Verify'...")
        act = rig.animation_data.action
        track = rig.animation_data.nla_tracks.new()
        track.name = act.name
        strip = track.strips.new(act.name, int(act.frame_range[0]), act)
        strip.action_slot = rig.animation_data.action_slot if hasattr(rig.animation_data, "action_slot") and rig.animation_data.action_slot else None
        export_kwargs["export_animation_mode"] = "NLA_TRACKS"
        export_kwargs["export_nla_strips"] = True
        bpy.ops.export_scene.gltf(**export_kwargs)
        rig.animation_data.nla_tracks.remove(track)
        parsed = parse_glb_json(glb_path)
        gltf = parsed["gltf"]
        anims = gltf.get("animations", [])
        used_nla_fallback = True

    # Build standardized rig metadata JSON
    vis_coll = rig.data.collections.get("Body_And_Hands")
    hid_coll = rig.data.collections.get("Facial_Hidden")
    body_hand_bones = sorted(b.name for b in vis_coll.bones) if vis_coll else []
    facial_bones_count = len(hid_coll.bones) if hid_coll else 0

    signing_map = {
        "root": "root",
        "hips": "root",
        "spine": ["spine01", "spine02", "spine03", "spine04", "spine05"],
        "chest": "spine04",
        "neck": ["neck01", "neck02", "neck03"],
        "head": "head",
        "L": {
            "clavicle": "clavicle.L",
            "shoulder": "shoulder01.L",
            "upperarm": ["upperarm01.L", "upperarm02.L"],
            "lowerarm": ["lowerarm01.L", "lowerarm02.L"],
            "wrist": "wrist.L",
            "metacarpals": ["metacarpal1.L", "metacarpal2.L", "metacarpal3.L", "metacarpal4.L"],
            "thumb": ["finger1-1.L", "finger1-2.L", "finger1-3.L"],
            "index": ["finger2-1.L", "finger2-2.L", "finger2-3.L"],
            "middle": ["finger3-1.L", "finger3-2.L", "finger3-3.L"],
            "ring": ["finger4-1.L", "finger4-2.L", "finger4-3.L"],
            "little": ["finger5-1.L", "finger5-2.L", "finger5-3.L"],
        },
        "R": {
            "clavicle": "clavicle.R",
            "shoulder": "shoulder01.R",
            "upperarm": ["upperarm01.R", "upperarm02.R"],
            "lowerarm": ["lowerarm01.R", "lowerarm02.R"],
            "wrist": "wrist.R",
            "metacarpals": ["metacarpal1.R", "metacarpal2.R", "metacarpal3.R", "metacarpal4.R"],
            "thumb": ["finger1-1.R", "finger1-2.R", "finger1-3.R"],
            "index": ["finger2-1.R", "finger2-2.R", "finger2-3.R"],
            "middle": ["finger3-1.R", "finger3-2.R", "finger3-3.R"],
            "ring": ["finger4-1.R", "finger4-2.R", "finger4-3.R"],
            "little": ["finger5-1.R", "finger5-2.R", "finger5-3.R"],
        },
    }

    # Exact morphTargetNames per mesh (matches exported glTF targetNames!)
    morph_names_per_mesh = {}
    for m in meshes:
        if m.data.shape_keys:
            morph_names_per_mesh[m.name] = [kb.name for kb in m.data.shape_keys.key_blocks if kb.name != "Basis"]

    # Bounding box (Blender Z-up & glTF Y-up)
    mins = [1e9, 1e9, 1e9]
    maxs = [-1e9, -1e9, -1e9]
    for m in meshes:
        for corner in m.bound_box:
            wc = m.matrix_world @ Vector(corner)
            for i in range(3):
                mins[i] = min(mins[i], wc[i])
                maxs[i] = max(maxs[i], wc[i])

    # Animation clip durations from GLB accessors
    clip_info = []
    accessors = gltf.get("accessors", [])
    for a in anims:
        max_t = 0.0
        for sp_a in a.get("samplers", []):
            inp = accessors[sp_a["input"]]
            if "max" in inp and inp["max"]:
                max_t = max(max_t, float(inp["max"][0]))
        clip_info.append({
            "name": a.get("name"),
            "duration_s": round(max_t, 4),
            "channels": len(a.get("channels", [])),
            "samplers": len(a.get("samplers", [])),
        })

    meta = {
        "schema_version": "1.0.0",
        "milestone": "M5C",
        "glb_file": os.path.basename(glb_path),
        "glb_size_mb": round(parsed["total_bytes"] / (1024 * 1024), 3),
        "armature_name": ARMATURE_NAME,
        "bone_count": len(rig.data.bones),
        "body_and_hand_bones_count": len(body_hand_bones),
        "body_and_hand_bones": body_hand_bones,
        "facial_bones_count": facial_bones_count,
        "signing_bone_map": signing_map,
        "bend_axes": measure_bend_axes(rig),
        "morph_target_prefix": "!ex-",
        "morph_targets_per_mesh": morph_names_per_mesh,
        "morph_target_counts": {k: len(v) for k, v in morph_names_per_mesh.items()},
        "meshes": EXPECTED_MESHES,
        "bounding_box": {
            "blender_z_up_m": {"min": [round(x, 4) for x in mins], "max": [round(x, 4) for x in maxs], "facing": "-Y"},
            "gltf_y_up_m": {"min": [round(mins[0], 4), round(mins[2], 4), round(-maxs[1], 4)], "max": [round(maxs[0], 4), round(maxs[2], 4), round(-mins[1], 4)], "facing": "+Z"},
            "height_m": round(maxs[2] - mins[2], 4),
        },
        "animation_clips": clip_info,
        "used_nla_fallback": used_nla_fallback,
        "fps": scene.render.fps / scene.render.fps_base,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Exported GLB: {glb_path} ({meta['glb_size_mb']:.3f} MB)")
    print(f"Exported Meta: {meta_path}")
    print(f"Animations ({len(clip_info)}, nla_fallback={used_nla_fallback}): {clip_info}")
    return meta, parsed


if __name__ == "__main__":
    export_glb_and_meta()
