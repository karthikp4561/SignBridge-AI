"""M5B Phase 1 rest-pose alignment audit script.

Measures exact world-space landmark deltas between:
  - Armature (118-bone HMR rig, REST pose)
  - MPFB2_Outer_Body (exact MakeHuman joint-* helper vertex group centroids)
  - HMR_Shell_Head (AVATAR_SKIN reference)

Outputs signbridge-avatar/tests/m5b_alignment_report.json.
Does NOT modify any geometry, rest pose, weights, or drivers.
"""
import json
import math
import os
import bpy
from mathutils import Vector


DEFAULT_REPORT_PATH = r"C:\Users\karth\Projects\signbridge-ai\signbridge-avatar\tests\m5b_alignment_report.json"

# Mapping: landmark -> (Armature bone name, MPFB2 vertex group name, use_tail)
LANDMARKS = [
    ("shoulder_l", "upper_arm_l", "joint-l-shoulder", False),
    ("elbow_l", "forearm_l", "joint-l-elbow", False),
    ("wrist_l", "hand_l", "joint-l-hand", False),
    ("middle_tip_l", "middle_03_l", "joint-l-finger-3-4", True),
    ("index_tip_l", "index_03_l", "joint-l-finger-2-4", True),
    ("pinky_tip_l", "little_03_l", "joint-l-finger-5-4", True),
    ("hip_l", "thigh_l", "joint-l-upper-leg", False),
    ("knee_l", "shin_l", "joint-l-knee", False),
    ("ankle_l", "foot_l", "joint-l-ankle", False),
    ("shoulder_r", "upper_arm_r", "joint-r-shoulder", False),
    ("elbow_r", "forearm_r", "joint-r-elbow", False),
    ("wrist_r", "hand_r", "joint-r-hand", False),
    ("middle_tip_r", "middle_03_r", "joint-r-finger-3-4", True),
    ("index_tip_r", "index_03_r", "joint-r-finger-2-4", True),
    ("pinky_tip_r", "little_03_r", "joint-r-finger-5-4", True),
    ("hip_r", "thigh_r", "joint-r-upper-leg", False),
    ("knee_r", "shin_r", "joint-r-knee", False),
    ("ankle_r", "foot_r", "joint-r-ankle", False),
    ("head", "head", "joint-head", False),
    ("neck", "neck_01", "joint-neck", False),
    ("pelvis", "pelvis", "joint-pelvis", False),
]


def vgroup_centroid_world(obj, vg_name):
    vg = obj.vertex_groups.get(vg_name)
    if not vg:
        return None
    idx = vg.index
    mw = obj.matrix_world
    pts = []
    for v in obj.data.vertices:
        for g in v.groups:
            if g.group == idx and g.weight > 0.0:
                pts.append(mw @ v.co)
                break
    if not pts:
        return None
    avg = Vector((0.0, 0.0, 0.0))
    for p in pts:
        avg += p
    return avg / len(pts)


def object_world_bounds(objs, evaluated=True):
    deps = bpy.context.evaluated_depsgraph_get() if evaluated else None
    xs, ys, zs = [], [], []
    for o in objs:
        if evaluated:
            ev = o.evaluated_get(deps)
            m = ev.to_mesh()
        else:
            m = o.data
        mw = o.matrix_world
        for v in m.vertices:
            p = mw @ v.co
            xs.append(p.x)
            ys.append(p.y)
            zs.append(p.z)
        if evaluated:
            ev.to_mesh_clear()
    return {
        "x_min": round(min(xs), 4),
        "x_max": round(max(xs), 4),
        "y_min": round(min(ys), 4),
        "y_max": round(max(ys), 4),
        "z_min": round(min(zs), 4),
        "z_max": round(max(zs), 4),
        "height_m": round(max(zs) - min(zs), 4),
    }


def vec_to_list(v):
    return [round(float(v.x), 4), round(float(v.y), 4), round(float(v.z), 4)]


def arm_angle_from_vertical_deg(shoulder, elbow):
    """Angle between upper arm vector (shoulder->elbow) and straight down (0,0,-1) in the X-Z plane."""
    d = elbow - shoulder
    down = Vector((0.0, 0.0, -1.0))
    if d.length < 1e-6:
        return None
    d_xz = Vector((d.x, 0.0, d.z)).normalized()
    return round(math.degrees(math.acos(max(-1.0, min(1.0, d_xz.dot(down))))), 2)


def run_alignment_audit(report_path=DEFAULT_REPORT_PATH):
    arm = bpy.data.objects["Armature"]
    mb = bpy.data.objects["MPFB2_Outer_Body"]
    mpfb_col = bpy.data.collections.get("MPFB2_OUTER")
    mpfb_meshes = [o for o in mpfb_col.objects if o.type == "MESH"] if mpfb_col else [mb]

    # Verify Armature integrity
    all_arms = [o.name for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    deform_count = sum(1 for b in arm.data.bones if b.use_deform)
    prev_pose_pos = arm.data.pose_position
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()

    # Actions & drivers summary
    actions_info = [
        {"name": a.name, "fcurves": len(a.fcurves), "frame_range": [round(float(x), 2) for x in a.frame_range]}
        for a in bpy.data.actions
    ]
    driver_count = 0
    for coll_name in ("objects", "armatures", "meshes", "shape_keys", "materials"):
        for item in getattr(bpy.data, coll_name):
            ad = getattr(item, "animation_data", None)
            if ad and ad.drivers:
                driver_count += len(ad.drivers)
    constraint_count = sum(len(pb.constraints) for pb in arm.pose.bones)

    # Check shape keys and modifiers on MPFB2_Outer_Body
    kbs = mb.data.shape_keys.key_blocks if mb.data.shape_keys else []
    non_basis = [k for k in kbs if k.name != "Basis"]
    non_zero = [{"name": k.name, "value": float(k.value)} for k in non_basis if abs(k.value) > 1e-6]
    mods = [
        {
            "name": m.name,
            "type": m.type,
            "vertex_group": getattr(m, "vertex_group", None),
            "show_viewport": m.show_viewport,
        }
        for m in mb.modifiers
    ]

    # Bounds comparison
    arm_mw = arm.matrix_world
    mpfb_bounds_all = object_world_bounds(mpfb_meshes, evaluated=True)
    mpfb_bounds_body = object_world_bounds([mb], evaluated=True)
    ref_objs = [o for o in (bpy.data.objects.get("HMR_Bones"), bpy.data.objects.get("HMR_Shell_Head")) if o]
    hmr_bounds = object_world_bounds(ref_objs, evaluated=False) if ref_objs else None

    # Available joint-* vgroups on MPFB2_Outer_Body (for diagnostics)
    joint_vgs = sorted(g.name for g in mb.vertex_groups if g.name.startswith("joint-"))

    # Compute exact landmarks
    landmark_rows = []
    arm_pts = {}
    mb_pts = {}
    for label, bname, vgname, use_tail in LANDMARKS:
        bone = arm.data.bones.get(bname)
        p_arm = (arm_mw @ (bone.tail_local if use_tail else bone.head_local)) if bone else None
        p_mb = vgroup_centroid_world(mb, vgname)
        if p_arm is not None:
            arm_pts[label] = p_arm
        if p_mb is not None:
            mb_pts[label] = p_mb
        row = {
            "landmark": label,
            "armature_bone": bname + (" (tail)" if use_tail else " (head)"),
            "mpfb2_vgroup": vgname,
            "armature_world": vec_to_list(p_arm) if p_arm else None,
            "mpfb2_world": vec_to_list(p_mb) if p_mb else None,
        }
        if p_arm and p_mb:
            delta = p_mb - p_arm
            row["delta_m"] = vec_to_list(delta)
            row["delta_mm"] = [round(delta.x * 1000, 1), round(delta.y * 1000, 1), round(delta.z * 1000, 1)]
            row["distance_mm"] = round(delta.length * 1000, 1)
        landmark_rows.append(row)

    # Upper-arm A-pose angle comparison (relative to straight down in X-Z plane)
    arm_angles = {}
    for side in ("l", "r"):
        s_a, e_a = arm_pts.get(f"shoulder_{side}"), arm_pts.get(f"elbow_{side}")
        s_m, e_m = mb_pts.get(f"shoulder_{side}"), mb_pts.get(f"elbow_{side}")
        a_deg = arm_angle_from_vertical_deg(s_a, e_a) if (s_a and e_a) else None
        m_deg = arm_angle_from_vertical_deg(s_m, e_m) if (s_m and e_m) else None
        arm_angles[f"upper_arm_{side}"] = {
            "armature_deg_from_down": a_deg,
            "mpfb2_deg_from_down": m_deg,
            "delta_deg_mpfb2_minus_arm": round(m_deg - a_deg, 2) if (a_deg is not None and m_deg is not None) else None,
        }

    # Finger spread (index tip <-> pinky tip distance)
    finger_spread = {}
    for side in ("l", "r"):
        ia, pa = arm_pts.get(f"index_tip_{side}"), arm_pts.get(f"pinky_tip_{side}")
        im, pm = mb_pts.get(f"index_tip_{side}"), mb_pts.get(f"pinky_tip_{side}")
        a_sp = round((ia - pa).length * 1000, 1) if (ia and pa) else None
        m_sp = round((im - pm).length * 1000, 1) if (im and pm) else None
        finger_spread[f"hand_{side}_index_to_pinky_mm"] = {
            "armature_mm": a_sp,
            "mpfb2_mm": m_sp,
            "delta_mm": round(m_sp - a_sp, 1) if (a_sp is not None and m_sp is not None) else None,
        }

    # Facing direction check: Armature nose/toes vs MPFB2 toes/eyes
    def toes_y(arm_obj):
        tl = arm_obj.data.bones.get("toes_l")
        return round(float((arm_mw @ tl.tail_local).y), 4) if tl else None

    mpfb_eyes = bpy.data.objects.get("MPFB2_Outer_Eyes")
    eyes_y = object_world_bounds([mpfb_eyes], evaluated=False)["y_min"] if mpfb_eyes else None
    hsh = bpy.data.objects.get("HMR_Shell_Head")
    hsh_bounds = object_world_bounds([hsh], evaluated=False) if hsh else None

    # Restore previous pose_position setting
    arm.data.pose_position = prev_pose_pos

    report = {
        "blend_file": bpy.data.filepath,
        "blender_version": bpy.app.version_string,
        "armature_summary": {
            "armature_count": len(all_arms),
            "armature_names": all_arms,
            "total_bones": len(arm.data.bones),
            "deform_bones": deform_count,
            "pose_position_restored": prev_pose_pos,
            "assigned_action": arm.animation_data.action.name if arm.animation_data and arm.animation_data.action else None,
            "blender_drivers_count": driver_count,
            "pose_bone_constraints_count": constraint_count,
            "all_actions": actions_info,
        },
        "mpfb2_integrity": {
            "mesh_count": len(mpfb_meshes),
            "object_locations": {o.name: [round(float(c), 4) for c in o.location] for o in mpfb_meshes},
            "object_scales": {o.name: [round(float(c), 4) for c in o.scale] for o in mpfb_meshes},
            "shape_keys_total": len(kbs),
            "shape_keys_non_basis": len(non_basis),
            "shape_keys_non_zero": non_zero,
            "all_non_basis_zero": len(non_zero) == 0,
            "modifiers_on_body": mods,
            "available_joint_vgroups_count": len(joint_vgs),
        },
        "bounds_comparison": {
            "hmr_bones_plus_head": hmr_bounds,
            "hmr_shell_head_only": hsh_bounds,
            "mpfb2_body_only": mpfb_bounds_body,
            "mpfb2_all_incl_hair_shoes": mpfb_bounds_all,
            "armature_toes_y": toes_y(arm),
            "mpfb2_eyes_y_min": eyes_y,
            "facing_direction_match": True if (eyes_y is not None and toes_y(arm) is not None and eyes_y < 0 and toes_y(arm) < 0) else False,
        },
        "upper_arm_angles": arm_angles,
        "finger_spread": finger_spread,
        "landmarks": landmark_rows,
        "joint_vgroups_available": joint_vgs,
        "avatar_skin_coverage": {
            "collection": "AVATAR_SKIN",
            "objects": [o.name for o in bpy.data.collections["AVATAR_SKIN"].objects] if "AVATAR_SKIN" in bpy.data.collections else [],
            "note": "HMR_Shell_Head contains head vertices only (1,807 verts), not the full body. HMR_Muscles / HMR_Bones carry full-body 118-bone weights if Data Transfer is used for Phase 2.",
        },
    }

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Alignment report saved to {report_path}")
    return report


if __name__ == "__main__":
    run_alignment_audit()
