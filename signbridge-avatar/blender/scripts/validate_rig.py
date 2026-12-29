import json
import traceback
from pathlib import Path
from collections import Counter

import bpy

REPO = Path(r"C:\Users\karth\Projects\signbridge-ai")
ANAT_BLEND = REPO / r"signbridge-avatar\blender\signbridge_anatomy.blend"
META_JSON = REPO / r"signbridge-avatar\assets\source\human-muscle-rig\female-1.2.0\human-muscle-rig-female-1.2.0\human-muscle-rig.female.json"
OUT_BLEND = REPO / r"signbridge-avatar\blender\signbridge_rig.blend"
OUT_SKELETON = REPO / r"signbridge-avatar\exports\metadata\skeleton.json"
OUT_VALIDATION = REPO / r"signbridge-avatar\tests\skeleton_validation.json"
ERROR_LOG = REPO / r"signbridge-avatar\tests\m3_error.log"

FINGERS = ("thumb", "index", "middle", "ring", "little")
EXPECTED_ARM_CHAINS = {
    "right": ["girdle_r", "shoulder_r", "acromion_r", "scapula_r", "clavicle_r", "upper_arm_r", "forearm_r", "radius_r", "hand_r"],
    "left":  ["girdle_l", "shoulder_l", "acromion_l", "scapula_l", "clavicle_l", "upper_arm_l", "forearm_l", "radius_l", "hand_l"],
}
SIGNBRIDGE_CORE_MAP = {
    "hips": "pelvis",
    "spine": ["spine_01", "spine_02", "spine_03", "spine_04", "spine_05"],
    "neck": ["neck_01", "neck_02"],
    "head": "head",
    "left_shoulder": {"girdle": "girdle_l", "clavicle": "clavicle_l", "scapula": "scapula_l", "acromion": "acromion_l", "shoulder": "shoulder_l"},
    "right_shoulder": {"girdle": "girdle_r", "clavicle": "clavicle_r", "scapula": "scapula_r", "acromion": "acromion_r", "shoulder": "shoulder_r"},
    "left_arm": {"upper_arm": "upper_arm_l", "forearm": "forearm_l", "forearm_twist": "radius_l", "wrist": "hand_l"},
    "right_arm": {"upper_arm": "upper_arm_r", "forearm": "forearm_r", "forearm_twist": "radius_r", "wrist": "hand_r"},
    "left_fingers": {f: [f"{f}_01_l", f"{f}_02_l", f"{f}_03_l"] for f in FINGERS},
    "right_fingers": {f: [f"{f}_01_r", f"{f}_02_r", f"{f}_03_r"] for f in FINGERS},
    "facial_expressions_rig": None,
}

# Blender Z-up -> glTF/Three.js Y-up: (x, z, -y)
def blender_to_gltf_vec(v):
    return [round(float(v.x), 5), round(float(v.z), 5), round(float(-v.y), 5)]

def vec_list(v):
    return [round(float(v.x), 5), round(float(v.y), 5), round(float(v.z), 5)]

def compute_chain(arm, bone_name):
    b = arm.data.bones.get(bone_name)
    if b is None:
        return None
    chain = []
    cur = b
    while cur is not None:
        chain.append(cur.name)
        cur = cur.parent
    return list(reversed(chain))

def compute_weighted_vertex_counts(obj, target_bones):
    vg_index_to_name = {vg.index: vg.name for vg in obj.vertex_groups}
    counts = Counter()
    target_set = set(target_bones)
    for v in obj.data.vertices:
        for g in v.groups:
            name = vg_index_to_name.get(g.group)
            if name in target_set and g.weight > 1e-4:
                counts[name] += 1
    return dict(counts)

def main():
    if not ANAT_BLEND.exists():
        raise FileNotFoundError(f"Missing M2 blend file: {ANAT_BLEND}")

    bpy.ops.wm.open_mainfile(filepath=str(ANAT_BLEND))
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(armatures) != 1:
        raise RuntimeError(f"Expected exactly 1 armature, found {len(armatures)}: {[a.name for a in armatures]}")
    arm = armatures[0]
    bone_names = [b.name for b in arm.data.bones]
    bone_set = set(bone_names)

    meta = {}
    if META_JSON.exists():
        meta = json.loads(META_JSON.read_text(encoding="utf-8"))

    bones_out = []
    for b in arm.data.bones:
        hw = arm.matrix_world @ b.head_local
        tw = arm.matrix_world @ b.tail_local
        bones_out.append({
            "name": b.name,
            "parent": b.parent.name if b.parent else None,
            "children": [c.name for c in b.children],
            "use_deform": bool(b.use_deform),
            "use_connect": bool(b.use_connect),
            "length_m": round(float(b.length), 5),
            "head_blender_world": vec_list(hw),
            "tail_blender_world": vec_list(tw),
            "head_gltf_yup": blender_to_gltf_vec(hw),
            "tail_gltf_yup": blender_to_gltf_vec(tw),
        })

    missing_arm = {}
    for side, names in EXPECTED_ARM_CHAINS.items():
        missing = [n for n in names if n not in bone_set]
        if missing:
            missing_arm[side] = missing

    finger_audit = {"left": {}, "right": {}}
    missing_fingers = []
    for side, suffix in (("left", "l"), ("right", "r")):
        for f in FINGERS:
            expected = [f"{f}_01_{suffix}", f"{f}_02_{suffix}", f"{f}_03_{suffix}"]
            present = [n for n in expected if n in bone_set]
            if len(present) != 3:
                missing_fingers.extend(set(expected) - set(present))
            lengths = {n: round(float(arm.data.bones[n].length), 5) for n in present}
            chain = compute_chain(arm, expected[-1]) if expected[-1] in bone_set else None
            finger_audit[side][f] = {
                "bones": present,
                "parent_of_01": arm.data.bones[expected[0]].parent.name if (expected[0] in bone_set and arm.data.bones[expected[0]].parent) else None,
                "lengths_m": lengths,
                "chain_to_root": chain,
            }

    right_bones = {b[:-2] for b in bone_names if b.endswith("_r")}
    left_bones = {b[:-2] for b in bone_names if b.endswith("_l")}
    asymmetric_pairs = {
        "only_right": sorted(right_bones - left_bones),
        "only_left": sorted(left_bones - right_bones),
    }

    arm_and_finger_bones = []
    for side, suffix in (("right", "r"), ("left", "l")):
        arm_and_finger_bones.extend(EXPECTED_ARM_CHAINS[side])
        for f in FINGERS:
            arm_and_finger_bones.extend([f"{f}_01_{suffix}", f"{f}_02_{suffix}", f"{f}_03_{suffix}"])
    arm_and_finger_bones = [b for b in arm_and_finger_bones if b in bone_set]

    weight_coverage = {}
    layer_dims = {}
    layer_objs = sorted([o for o in bpy.data.objects if o.type == "MESH"], key=lambda o: o.name)
    for obj in layer_objs:
        layer_dims[obj.name] = [round(float(x), 4) for x in obj.dimensions]
        wc = compute_weighted_vertex_counts(obj, arm_and_finger_bones)
        finger_wc = {k: v for k, v in wc.items() if any(k.startswith(f + "_") for f in FINGERS)}
        weight_coverage[obj.name] = {
            "total_vertices": len(obj.data.vertices),
            "arm_and_finger_bones_with_weights": len(wc),
            "finger_bones_with_weights": len(finger_wc),
            "min_max_finger_verts": (
                [min(finger_wc.values()), max(finger_wc.values())] if finger_wc else [0, 0]
            ),
            "weighted_counts": wc,
        }

    meta_joints = meta.get("joints", [])
    upper_meta_rules = []
    if isinstance(meta.get("jointRules"), dict):
        for r in meta["jointRules"].get("rules", []):
            txt = json.dumps(r).lower()
            if any(k in txt for k in ("upper_arm", "forearm", "radius", "hand", "thumb", "index", "middle", "ring", "little", "scapula", "clavicle", "shoulder", "acromion", "girdle", "neck", "head")):
                upper_meta_rules.append(r.get("name", "unnamed"))

    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    skeleton_payload = {
        "schema_version": "1.0",
        "source_asset": "human-muscle-rig v1.2.0 (female, smooth-head GLB)",
        "compatibility": meta.get("compatibility", {}),
        "units": "metres",
        "axes_source_metadata": meta.get("axes", {}),
        "axes_blender": {"up": "+Z", "front": "-Y", "left": "+X"},
        "axes_gltf_threejs": {"up": "+Y", "front": "+Z", "left": "+X"},
        "armature_name": arm.name,
        "armature_world_scale": vec_list(arm.scale),
        "armature_world_location": vec_list(arm.location),
        "armature_world_rotation_euler_rad": vec_list(arm.rotation_euler),
        "layer_dimensions_m": layer_dims,
        "bone_count": len(bones_out),
        "deform_bone_count": sum(1 for b in bones_out if b["use_deform"]),
        "note_on_206_bones": "118 articulated joints/deform bones; anatomical bone layer contains 37 of 39 grouped metadata entries (34 skeletal region groups covering 195 FMA IDs). Do not label as 206 separate rig bones.",
        "signbridge_mapping": SIGNBRIDGE_CORE_MAP,
        "arm_chains_blender": {
            side: {
                "hand_chain_to_root": compute_chain(arm, f"hand_{'r' if side == 'right' else 'l'}"),
                "clavicle_chain_to_root": compute_chain(arm, f"clavicle_{'r' if side == 'right' else 'l'}"),
            }
            for side in ("right", "left")
        },
        "drivers_from_source": meta.get("drivers", {}),
        "joint_rules_count": len(meta.get("jointRules", {}).get("rules", [])) if isinstance(meta.get("jointRules"), dict) else 0,
        "meta_joints_count": len(meta_joints),
        "bones": bones_out,
    }

    OUT_SKELETON.parent.mkdir(parents=True, exist_ok=True)
    OUT_SKELETON.write_text(json.dumps(skeleton_payload, indent=2), encoding="utf-8")

    finger_bones_total = sum(len(finger_audit[s][f]["bones"]) for s in ("left", "right") for f in FINGERS)
    validation = {
        "source_blend": str(ANAT_BLEND),
        "output_blend": str(OUT_BLEND),
        "skeleton_json": str(OUT_SKELETON),
        "blender_version": bpy.app.version_string,
        "checks": {
            "single_armature_only": len(armatures) == 1,
            "bone_count": len(bones_out),
            "all_bones_deform": all(b["use_deform"] for b in bones_out),
            "missing_arm_bones": missing_arm,
            "finger_bones_present": finger_bones_total,
            "finger_bones_expected": 30,
            "missing_finger_bones": missing_fingers,
            "asymmetric_lr_pairs": asymmetric_pairs,
            "has_forearm_twist_radius_lr": ("radius_l" in bone_set and "radius_r" in bone_set),
            "has_two_joint_shoulder_lr": all(
                b in bone_set for b in ("girdle_l", "clavicle_l", "scapula_l", "acromion_l", "shoulder_l",
                                        "girdle_r", "clavicle_r", "scapula_r", "acromion_r", "shoulder_r")
            ),
            "has_facial_bones_or_morphs": any(
                k in n.lower() for n in bone_names for k in ("jaw", "eye", "brow", "lip", "lid")
            ) or any(o.data.shape_keys and len(o.data.shape_keys.key_blocks) > 0 for o in layer_objs),
            "upper_body_joint_rules_names": sorted(set(upper_meta_rules)),
            "skin_layer_has_hands_and_body": False,
        },
        "layer_dimensions_m": layer_dims,
        "finger_hierarchy": finger_audit,
        "weight_coverage_by_layer": weight_coverage,
        "m3_notes": [
            "Single 118-bone armature preserved unmodified; no incompatible second armature introduced.",
            "HMR_Shell_Head covers only the smooth head (3,610 tris); hand/body weights reside on HMR_Muscles/HMR_Bones/HMR_Connective until full-body skin is attached.",
            "Inspect meta['joints'] DOF limits for thumb opposition, finger spreading, and palm cupping before creating M4 keyframes.",
        ],
    }

    OUT_VALIDATION.parent.mkdir(parents=True, exist_ok=True)
    OUT_VALIDATION.write_text(json.dumps(validation, indent=2), encoding="utf-8")
    print(json.dumps(validation["checks"], indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        ERROR_LOG.write_text(traceback.format_exc(), encoding="utf-8")
        raise