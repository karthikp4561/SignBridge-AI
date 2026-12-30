"""Audit script for signbridge_presenter_native.blend (MPFB2 native default_no_toes rig).

Writes a JSON report to signbridge-avatar/tests/native_presenter_report.json.
"""
import json
import os
import bpy


DEFAULT_REPORT_PATH = r"C:\Users\karth\Projects\signbridge-ai\signbridge-avatar\tests\native_presenter_report.json"


def run_audit(report_path=DEFAULT_REPORT_PATH):
    rig = bpy.data.objects["Presenter_Armature"]
    mb = bpy.data.objects["MPFB2_Outer_Body"]
    brows = bpy.data.objects["MPFB2_Outer_Eyebrows"]
    lashes = bpy.data.objects["MPFB2_Outer_Eyelashes"]
    scene = bpy.context.scene
    bone_names = {b.name for b in rig.data.bones}
    act = rig.animation_data.action if rig.animation_data else None

    mesh_names = [
        "MPFB2_Outer_Body",
        "MPFB2_Outer_Top",
        "MPFB2_Outer_Pants",
        "MPFB2_Outer_Shoes",
        "MPFB2_Outer_Hair",
        "MPFB2_Outer_Eyes",
        "MPFB2_Outer_Eyebrows",
        "MPFB2_Outer_Eyelashes",
    ]

    weights_report = []
    pv_flags = {}
    for oname in mesh_names:
        o = bpy.data.objects[oname]
        bidxs = {vg.index for vg in o.vertex_groups if vg.name in bone_names}
        fl = {vg.index for vg in o.vertex_groups if vg.name.startswith("finger") and vg.name.endswith(".L")}
        fr = {vg.index for vg in o.vertex_groups if vg.name.startswith("finger") and vg.name.endswith(".R")}
        unw = 0
        max_inf = 0
        cross_hand = 0
        for v in o.data.vertices:
            ws = [g for g in v.groups if g.group in bidxs and g.weight > 1e-5]
            if not ws:
                unw += 1
            if len(ws) > max_inf:
                max_inf = len(ws)
            if any(g.group in fl for g in ws) and any(g.group in fr for g in ws):
                cross_hand += 1
        am = next((m for m in o.modifiers if m.type == "ARMATURE"), None)
        pv = bool(am.use_deform_preserve_volume) if am else None
        pv_flags[oname] = pv
        weights_report.append({
            "name": oname,
            "vertices": len(o.data.vertices),
            "armature_modifier_ok": am is not None and am.object == rig,
            "preserve_volume": pv,
            "unweighted_verts": unw,
            "max_influences_per_vert": max_inf,
            "cross_hand_finger_bleed": cross_hand,
        })

    # Live expression sync verification (reset to 0.0 afterward)
    prev_frame = scene.frame_current
    scene.frame_set(1)
    deps = bpy.context.evaluated_depsgraph_get()

    def eval_pts(obj):
        ev = obj.evaluated_get(deps)
        m = ev.to_mesh()
        pts = [v.co.copy() for v in m.vertices]
        ev.to_mesh_clear()
        return pts

    for o in (mb, brows, lashes):
        if o.data.shape_keys:
            for k in o.data.shape_keys.key_blocks:
                if k.name != "Basis":
                    k.value = 0.0
    bpy.context.view_layer.update()
    b0, br0, la0 = eval_pts(mb), eval_pts(brows), eval_pts(lashes)

    for kname in ("!ex-browInnerUp", "!ex-browDownLeft", "!ex-eyeBlinkLeft"):
        for o in (mb, brows, lashes):
            if o.data.shape_keys and kname in o.data.shape_keys.key_blocks:
                o.data.shape_keys.key_blocks[kname].value = 1.0
    bpy.context.view_layer.update()
    b1, br1, la1 = eval_pts(mb), eval_pts(brows), eval_pts(lashes)

    expr_test = {
        "tested_keys": ["!ex-browInnerUp", "!ex-browDownLeft", "!ex-eyeBlinkLeft"],
        "body_max_disp_mm": round(max((a - b).length for a, b in zip(b0, b1)) * 1000.0, 2),
        "eyebrows_max_disp_mm": round(max((a - b).length for a, b in zip(br0, br1)) * 1000.0, 2),
        "eyelashes_max_disp_mm": round(max((a - b).length for a, b in zip(la0, la1)) * 1000.0, 2),
    }

    for o in (mb, brows, lashes):
        if o.data.shape_keys:
            for k in o.data.shape_keys.key_blocks:
                if k.name != "Basis":
                    k.value = 0.0
            o.active_shape_key_index = 0
    scene.frame_set(prev_frame)
    bpy.context.view_layer.update()

    # Exact arm / forearm-twist / metacarpal / finger bone lists
    arm_twist = sorted(b.name for b in rig.data.bones if any(k in b.name for k in ("clavicle", "shoulder", "upperarm", "lowerarm")))
    metacarpals = sorted(b.name for b in rig.data.bones if "metacarpal" in b.name)
    wrists = sorted(b.name for b in rig.data.bones if b.name.startswith("wrist."))
    fingers = sorted(b.name for b in rig.data.bones if b.name.startswith("finger"))

    shape_key_summary = {}
    for o in (mb, brows, lashes):
        kbs = o.data.shape_keys.key_blocks if o.data.shape_keys else []
        nb = [k for k in kbs if k.name != "Basis"]
        nz = [k.name for k in nb if abs(k.value) > 1e-6]
        shape_key_summary[o.name] = {
            "active_slot": o.active_shape_key.name if o.active_shape_key else None,
            "total_keys": len(kbs),
            "non_basis_count": len(nb),
            "non_zero_keys": nz,
        }

    report = {
        "milestone": "Native MPFB2 Presenter (default_no_toes)",
        "blend_file": bpy.data.filepath,
        "blender_version": bpy.app.version_string,
        "current_frame": scene.frame_current,
        "rig_preset": "default_no_toes",
        "armature_name": rig.name,
        "armature_count": sum(1 for o in scene.objects if o.type == "ARMATURE"),
        "total_bones": len(rig.data.bones),
        "deform_bones": sum(1 for b in rig.data.bones if b.use_deform),
        "pose_position": rig.data.pose_position,
        "action_name": act.name if act else None,
        "action_fcurves": len(act.fcurves) if act else 0,
        "action_frame_range": [round(float(x), 2) for x in act.frame_range] if act else None,
        "arm_and_twist_bones": arm_twist,
        "wrist_bones": wrists,
        "metacarpal_bones": metacarpals,
        "finger_bones": fingers,
        "all_preserve_volume_false": all(v is False for v in pv_flags.values()),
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
        "weights_per_mesh": weights_report,
        "shape_keys": shape_key_summary,
        "expression_sync_test": expr_test,
        "hide_under_top_mask_needed": False,
        "verification_renders": [
            "native_rest_front.png",
            "native_rest_side.png",
            "native_f15_side.png",
            "native_f30_front_and_hand.png",
            "native_f45_front_and_hand.png",
            "native_f65_upperbody.png",
            "native_f85_upperbody.png",
            "native_f105_upperbody.png",
            "native_f105_hands.png",
            "native_face_expr_test.png",
        ],
    }

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved audit report to {report_path}")
    return report


if __name__ == "__main__":
    run_audit()
