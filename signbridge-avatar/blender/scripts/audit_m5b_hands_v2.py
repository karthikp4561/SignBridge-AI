"""M5B v2 hand/finger weight audit script for signbridge_m5b_rigged_v2.blend.

Writes a JSON report to signbridge-avatar/tests/m5b_v2_hands_report.json.
"""
import json
import os
import bpy
from mathutils import Vector


DEFAULT_REPORT_PATH = r"C:\Users\karth\Projects\signbridge-ai\signbridge-avatar\tests\m5b_v2_hands_report.json"

RAYS = ("thumb", "index", "middle", "ring", "little")
MPFB2_TO_HMR_HAND_MAP = {
    "wrist.{L|R}": "hand_{l|r}",
    "metacarpal1.{L|R}": "hand_{l|r}",
    "metacarpal2.{L|R}": "hand_{l|r}",
    "metacarpal3.{L|R}": "hand_{l|r}",
    "metacarpal4.{L|R}": "hand_{l|r}",
    "finger1-1.{L|R}": "thumb_01_{l|r}",
    "finger1-2.{L|R}": "thumb_02_{l|r}",
    "finger1-3.{L|R}": "thumb_03_{l|r}",
    "finger2-1.{L|R}": "index_01_{l|r}",
    "finger2-2.{L|R}": "index_02_{l|r}",
    "finger2-3.{L|R}": "index_03_{l|r}",
    "finger3-1.{L|R}": "middle_01_{l|r}",
    "finger3-2.{L|R}": "middle_02_{l|r}",
    "finger3-3.{L|R}": "middle_03_{l|r}",
    "finger4-1.{L|R}": "ring_01_{l|r}",
    "finger4-2.{L|R}": "ring_02_{l|r}",
    "finger4-3.{L|R}": "ring_03_{l|r}",
    "finger5-1.{L|R}": "little_01_{l|r}",
    "finger5-2.{L|R}": "little_02_{l|r}",
    "finger5-3.{L|R}": "little_03_{l|r}",
    "lowerarm02.{L|R} (wrist crease blend)": "radius_ease2_{l|r}",
}


def vg_center(obj, vg_name):
    vg = obj.vertex_groups.get(vg_name)
    if not vg:
        return None
    idx = vg.index
    mw = obj.matrix_world
    pts = [mw @ v.co for v in obj.data.vertices if any(g.group == idx and g.weight > 0 for g in v.groups)]
    if not pts:
        return None
    s = Vector((0.0, 0.0, 0.0))
    for p in pts:
        s += p
    return s / len(pts)


def run_audit(report_path=DEFAULT_REPORT_PATH):
    arm = bpy.data.objects["Armature"]
    mb = bpy.data.objects["MPFB2_Outer_Body"]
    scene = bpy.context.scene
    bone_names = {b.name for b in arm.data.bones}
    bone_vg_idxs = {vg.index for vg in mb.vertex_groups if vg.name in bone_names}
    act = arm.animation_data.action if arm.animation_data else None

    # Same-hand cross-finger bleed (threshold > 0.01)
    same_hand_bleed = {}
    for side in ("l", "r"):
        ray_idxs = {
            ray: {vg.index for vg in mb.vertex_groups if vg.name.startswith(f"{ray}_") and vg.name.endswith(f"_{side}")}
            for ray in RAYS
        }
        bleed_count = 0
        for v in mb.data.vertices:
            hits = [ray for ray in RAYS if sum(g.weight for g in v.groups if g.group in ray_idxs[ray]) > 0.01]
            if len(hits) >= 2:
                bleed_count += 1
        same_hand_bleed[side] = bleed_count

    # Cross-hand finger bleed & overall metrics
    fl = {vg.index for vg in mb.vertex_groups if any(vg.name.startswith(f"{r}_") for r in RAYS) and vg.name.endswith("_l")}
    fr = {vg.index for vg in mb.vertex_groups if any(vg.name.startswith(f"{r}_") for r in RAYS) and vg.name.endswith("_r")}
    unweighted = 0
    max_inf = 0
    cross_hand = 0
    for v in mb.data.vertices:
        ws = [gr for gr in v.groups if gr.group in bone_vg_idxs and gr.weight > 1e-5]
        if not ws:
            unweighted += 1
        if len(ws) > max_inf:
            max_inf = len(ws)
        if any(gr.group in fl for gr in ws) and any(gr.group in fr for gr in ws):
            cross_hand += 1

    # Rest-pose knuckle offsets
    prev_pose = arm.data.pose_position
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()
    knuckle_offsets = {}
    for side in ("l", "r"):
        side_rows = []
        pairs = [("wrist", f"hand_{side}", f"joint-{side}-hand")]
        for fnum, hname in (("1", "thumb"), ("2", "index"), ("3", "middle"), ("4", "ring"), ("5", "little")):
            for seg in ("1", "2", "3"):
                pairs.append((f"{hname}_0{seg}", f"{hname}_0{seg}_{side}", f"joint-{side}-finger-{fnum}-{seg}"))
        for label, bn, vg in pairs:
            p_a = arm.matrix_world @ arm.data.bones[bn].head_local
            p_m = vg_center(mb, vg)
            if p_m is not None:
                d = p_m - p_a
                side_rows.append({
                    "landmark": label,
                    "delta_mm": [round(d.x * 1000, 1), round(d.y * 1000, 1), round(d.z * 1000, 1)],
                    "dist_mm": round(d.length * 1000, 1),
                })
        knuckle_offsets[side] = side_rows
    arm.data.pose_position = prev_pose

    # Preserve Volume check across all Armature modifiers
    pv_flags = {}
    for o in scene.objects:
        if o.type == "MESH":
            for m in o.modifiers:
                if m.type == "ARMATURE":
                    pv_flags[o.name] = bool(m.use_deform_preserve_volume)

    kbs = mb.data.shape_keys.key_blocks
    non_basis = [k for k in kbs if k.name != "Basis"]
    non_zero = [{"name": k.name, "value": float(k.value)} for k in non_basis if abs(k.value) > 1e-6]

    report = {
        "milestone": "M5B v2 (Hand/Finger Weight Fix)",
        "blend_file": bpy.data.filepath,
        "blender_version": bpy.app.version_string,
        "current_frame": scene.frame_current,
        "armature_count": sum(1 for o in scene.objects if o.type == "ARMATURE"),
        "total_bones": len(arm.data.bones),
        "deform_bones": sum(1 for b in arm.data.bones if b.use_deform),
        "pose_position": arm.data.pose_position,
        "action_name": act.name if act else None,
        "action_fcurves": len(act.fcurves) if act else 0,
        "preserve_volume_flags": pv_flags,
        "all_preserve_volume_false": all(not v for v in pv_flags.values()),
        "body_modifiers": [
            {"name": m.name, "type": m.type, "show_viewport": m.show_viewport, "show_render": m.show_render}
            for m in mb.modifiers
        ],
        "shape_keys": {
            "active_slot": mb.active_shape_key.name if mb.active_shape_key else None,
            "total_keys": len(kbs),
            "non_basis_count": len(non_basis),
            "non_zero_non_basis": non_zero,
            "all_non_basis_zero": len(non_zero) == 0,
        },
        "mpfb2_to_hmr_hand_map": MPFB2_TO_HMR_HAND_MAP,
        "weight_hygiene_before": {
            "same_hand_cross_finger_bleed_l": 884,
            "same_hand_cross_finger_bleed_r": 884,
        },
        "weight_hygiene_after": {
            "unweighted_verts": unweighted,
            "max_influences_per_vert": max_inf,
            "cross_hand_bleed_verts": cross_hand,
            "same_hand_cross_finger_bleed_l": same_hand_bleed["l"],
            "same_hand_cross_finger_bleed_r": same_hand_bleed["r"],
        },
        "knuckle_offsets_after_mm": knuckle_offsets,
        "verification_renders": [
            "m5b_v2_hand_diag_before_f46.png",
            "m5b_v2_hands_rest.png",
            "m5b_v2_hands_f38.png",
            "m5b_v2_hands_f46.png",
            "m5b_v2_hands_f99.png",
            "m5b_v2_hands_f105.png",
            "m5b_v2_f46_full.png",
        ],
    }

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved audit report to {report_path}")
    return report


if __name__ == "__main__":
    run_audit()
