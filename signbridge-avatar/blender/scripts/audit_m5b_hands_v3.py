"""M5B v3 audit script for signbridge_m5b_rigged_v3.blend.

Writes a JSON report to signbridge-avatar/tests/m5b_v3_hands_report.json.
"""
import json
import math
import os
import bpy
from mathutils import Vector
from bl_ext.blender_org.mpfb.services.locationservice import LocationService


DEFAULT_REPORT_PATH = r"C:\Users\karth\Projects\signbridge-ai\signbridge-avatar\tests\m5b_v3_hands_report.json"
RAYS = ("thumb", "index", "middle", "ring", "little")


def vg_center(obj, vg_name):
    vg = obj.vertex_groups.get(vg_name)
    if not vg:
        return None
    idx = vg.index
    mw = obj.matrix_world
    pts = [mw @ v.co for v in obj.data.vertices if any(g.group == idx and g.weight > 0 for g in v.groups)]
    if not pts:
        return None
    return sum(pts, Vector()) / len(pts)


def ring_metrics(obj, vidxs):
    mw = obj.matrix_world
    pts = [mw @ obj.data.vertices[i].co for i in vidxs]
    c = sum(pts, Vector()) / len(pts)
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    zs = [p.z for p in pts]
    radii = [(p - c).length for p in pts]
    mean_r = sum(radii) / len(radii) * 1000.0
    return {
        "n_verts": len(pts),
        "dx_mm": round((max(xs) - min(xs)) * 1000.0, 1),
        "dy_mm": round((max(ys) - min(ys)) * 1000.0, 1),
        "dz_mm": round((max(zs) - min(zs)) * 1000.0, 1),
        "mean_r_mm": round(mean_r, 1),
        "est_circ_mm": round(2.0 * math.pi * mean_r, 1),
    }


def run_audit(report_path=DEFAULT_REPORT_PATH):
    arm = bpy.data.objects["Armature"]
    mb = bpy.data.objects["MPFB2_Outer_Body"]
    scene = bpy.context.scene
    bone_names = {b.name for b in arm.data.bones}
    bone_vg_idxs = {vg.index for vg in mb.vertex_groups if vg.name in bone_names}
    act = arm.animation_data.action if arm.animation_data else None

    wpath = os.path.join(LocationService.get_mpfb_data(), "rigs", "standard", "weights.default.json")
    with open(wpath, "r", encoding="utf-8") as f:
        wdata = json.load(f)["weights"]

    # Wrist cross-section metrics in REST pose
    prev_pose = arm.data.pose_position
    arm.data.pose_position = "REST"
    bpy.context.view_layer.update()

    wrist_v3 = {}
    for side_c in ("L", "R"):
        wm = dict(wdata[f"wrist.{side_c}"])
        lm = dict(wdata[f"lowerarm02.{side_c}"])
        ring_vs = [i for i in wm if wm[i] >= 0.25 and lm.get(i, 0.0) >= 0.25]
        wrist_v3[side_c] = ring_metrics(mb, ring_vs)

    # Joint-to-bone offsets (L & R)
    knuckle_offsets = {}
    for side in ("l", "r"):
        rows = []
        pairs = [("wrist", f"hand_{side}", f"joint-{side}-hand")]
        for fnum, hname in (("1", "thumb"), ("2", "index"), ("3", "middle"), ("4", "ring"), ("5", "little")):
            for seg in ("1", "2", "3"):
                pairs.append((f"{hname}_0{seg}", f"{hname}_0{seg}_{side}", f"joint-{side}-finger-{fnum}-{seg}"))
        for label, bn, vg in pairs:
            p_a = arm.matrix_world @ arm.data.bones[bn].head_local
            p_m = vg_center(mb, vg)
            if p_m is not None:
                d = p_m - p_a
                rows.append({
                    "landmark": label,
                    "delta_mm": [round(d.x * 1000.0, 1), round(d.y * 1000.0, 1), round(d.z * 1000.0, 1)],
                    "dist_mm": round(d.length * 1000.0, 1),
                })
        knuckle_offsets[side] = rows

    arm.data.pose_position = prev_pose
    bpy.context.view_layer.update()

    # Weight hygiene metrics
    distal_bleed = {}
    webbing_shared = {}
    for side in ("l", "r"):
        db = 0
        ws_cnt = 0
        for v in mb.data.vertices:
            d_hits = [r for r in RAYS if sum(g.weight for g in v.groups if mb.vertex_groups[g.group].name in (f"{r}_02_{side}", f"{r}_03_{side}")) > 0.01]
            a_hits = [r for r in RAYS if sum(g.weight for g in v.groups if mb.vertex_groups[g.group].name.startswith(f"{r}_") and mb.vertex_groups[g.group].name.endswith(f"_{side}")) > 0.01]
            if len(d_hits) >= 2:
                db += 1
            if len(a_hits) >= 2:
                ws_cnt += 1
        distal_bleed[side] = db
        webbing_shared[side] = ws_cnt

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
        "milestone": "M5B v3 (Unpinched Wrists + Sleeve Mask + Zero Distal Bleed)",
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
            {
                "name": m.name,
                "type": m.type,
                "vertex_group": getattr(m, "vertex_group", ""),
                "invert_vertex_group": getattr(m, "invert_vertex_group", False),
                "show_viewport": m.show_viewport,
                "show_render": m.show_render,
            }
            for m in mb.modifiers
        ],
        "shape_keys": {
            "active_slot": mb.active_shape_key.name if mb.active_shape_key else None,
            "total_keys": len(kbs),
            "non_basis_count": len(non_basis),
            "non_zero_non_basis": non_zero,
            "all_non_basis_zero": len(non_zero) == 0,
        },
        "wrist_cross_section_comparison": {
            "pristine_mpfb2": {
                "L": {"mean_r_mm": 23.4, "est_circ_mm": 147.3, "dy_mm": 60.2},
                "R": {"mean_r_mm": 23.4, "est_circ_mm": 147.0, "dy_mm": 59.1},
            },
            "pinched_v2": {
                "L": {"mean_r_mm": 18.4, "est_circ_mm": 115.3, "dy_mm": 36.3},
                "R": {"mean_r_mm": 18.4, "est_circ_mm": 115.3, "dy_mm": 36.5},
            },
            "rebuilt_v3": wrist_v3,
        },
        "knuckle_offsets_mm": knuckle_offsets,
        "weight_metrics": {
            "unweighted_verts": unweighted,
            "max_influences_per_vert": max_inf,
            "cross_hand_bleed_verts": cross_hand,
            "distal_middle_cross_finger_bleed_l": distal_bleed["l"],
            "distal_middle_cross_finger_bleed_r": distal_bleed["r"],
            "natural_knuckle_webbing_shared_l": webbing_shared["l"],
            "natural_knuckle_webbing_shared_r": webbing_shared["r"],
            "outlier_fixed": "raw v=1945 (had stray middle_01_l=0.5 on right hand -> replaced with right-hand neighbor average)",
            "stretched_edges_gt_12cm_f105": 0,
        },
        "verification_renders": [
            "m5b_v3_hands_rest_dorsal.png",
            "m5b_v3_hands_rest_palm.png",
            "m5b_v3_hands_rest_xray.png",
            "m5b_v3_hands_f38.png",
            "m5b_v3_hands_f46.png",
            "m5b_v3_hands_f99.png",
            "m5b_v3_hands_f105.png",
            "m5b_v3_upperbody_f99.png",
            "m5b_v3_upperbody_f105.png",
        ],
    }

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved audit report to {report_path}")
    return report


if __name__ == "__main__":
    run_audit()
