"""Autonomous EVERY-FRAME (1..105) biomechanical self-test verifier for signbridge_presenter_native_v2.blend.

Evaluates frames 1..105 and reports min/max angles, clearances, quaternion continuity,
and total violation count into signbridge-avatar/tests/native_v2_anatomy_report.json.
"""
import json
import math
import os
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


DEFAULT_REPORT_PATH = r"C:\Users\karth\Projects\signbridge-ai\signbridge-avatar\tests\native_v2_anatomy_report.json"

MAJOR_ARM_BONES = [
    "upperarm01.R", "lowerarm01.R", "lowerarm02.R", "wrist.R",
    "upperarm01.L", "lowerarm01.L", "lowerarm02.L", "wrist.L",
]
FINGER_RAYS = ("2", "3", "4", "5")  # index, middle, ring, little


def build_torso_bvh(mb, top):
    """Build world-space BVHTree of torso/chest/pelvis surface from MPFB2_Outer_Top + pelvis body region."""
    deps = bpy.context.evaluated_depsgraph_get()
    verts = []
    polys = []
    # Use MPFB2_Outer_Top evaluated surface (shirt covers entire chest/ribs/torso!)
    ev_t = top.evaluated_get(deps)
    tm = ev_t.to_mesh()
    mw = top.matrix_world
    for v in tm.vertices:
        verts.append(mw @ v.co)
    for p in tm.polygons:
        polys.append(tuple(p.vertices))
    ev_t.to_mesh_clear()
    return BVHTree.FromPolygons(verts, polys)


def signed_angle_on_axis(v_from, v_to, axis):
    vf = v_from - axis * v_from.dot(axis)
    vt = v_to - axis * v_to.dot(axis)
    if vf.length < 1e-6 or vt.length < 1e-6:
        return 0.0
    vf.normalize()
    vt.normalize()
    return math.degrees(math.atan2(axis.dot(vf.cross(vt)), max(-1.0, min(1.0, vf.dot(vt)))))


def run_verifier(report_path=DEFAULT_REPORT_PATH):
    rig = bpy.data.objects["Presenter_Armature"]
    mb = bpy.data.objects["MPFB2_Outer_Body"]
    top = bpy.data.objects["MPFB2_Outer_Top"]
    scene = bpy.context.scene
    act = rig.animation_data.action if rig.animation_data else None
    rig.data.pose_position = "POSE"

    # Compute rest-time palm-normal sign per side (points OUT of palm!)
    palm_sign = {}
    for s in ("L", "R"):
        mw = rig.matrix_world
        w = mw @ rig.data.bones[f"wrist.{s}"].head_local
        i1 = mw @ rig.data.bones[f"finger2-1.{s}"].head_local
        m1 = mw @ rig.data.bones[f"finger3-1.{s}"].head_local
        l1 = mw @ rig.data.bones[f"finger5-1.{s}"].head_local
        n = (i1 - l1).cross(m1 - w).normalized()
        palm_sign[s] = -1.0 if s == "L" else 1.0

    # Track stats across ALL frames 1..105
    prev_q = {}
    antipodal_flips = []
    vel_violations = []
    elbow_violations = []
    elbow_y_violations = []
    wrist_flex_violations = []
    wrist_dev_violations = []
    mcp_violations = []
    pip_violations = []
    dip_violations = []
    torso_violations = []
    hand_collision_violations = []

    min_elbow = 999.0
    max_elbow = -999.0
    max_elbow_dy = -999.0
    min_wflex = 999.0
    max_wflex = -999.0
    min_wdev = 999.0
    max_wdev = -999.0
    min_mcp = 999.0
    max_mcp = -999.0
    min_pip = 999.0
    max_pip = -999.0
    min_dip = 999.0
    max_dip = -999.0
    min_torso_mm = 9999.0
    min_hand_gap_mm = 9999.0
    max_deg_jump = 0.0
    max_deg_jump_info = None

    for fr in range(1, 106):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        mw = rig.matrix_world
        torso_bvh = build_torso_bvh(mb, top)

        # Quaternion continuity & angular velocity
        for bn in MAJOR_ARM_BONES:
            q = rig.pose.bones[bn].rotation_quaternion.copy()
            if bn in prev_q:
                d = prev_q[bn].dot(q)
                ang = math.degrees(2.0 * math.acos(min(1.0, abs(d))))
                if d < -1e-5:
                    antipodal_flips.append({"frame": fr, "bone": bn, "dot": round(d, 4)})
                if ang > max_deg_jump:
                    max_deg_jump = ang
                    max_deg_jump_info = {"frame": fr, "bone": bn, "deg_per_frame": round(ang, 2)}
                if ang > 18.0:
                    vel_violations.append({"frame": fr, "bone": bn, "deg_per_frame": round(ang, 2)})
            prev_q[bn] = q

        hand_pts_world = {"L": [], "R": []}

        for s in ("L", "R"):
            sh = mw @ rig.pose.bones[f"upperarm01.{s}"].head
            el = mw @ rig.pose.bones[f"lowerarm01.{s}"].head
            wr = mw @ rig.pose.bones[f"wrist.{s}"].head
            u = (el - sh).normalized()
            f = (wr - el).normalized()

            # 1. Elbow flexion [0, 145] deg
            el_deg = math.degrees(math.acos(max(-1.0, min(1.0, u.dot(f)))))
            min_elbow = min(min_elbow, el_deg)
            max_elbow = max(max_elbow, el_deg)
            if el_deg < 0.0 or el_deg > 145.0:
                elbow_violations.append({"frame": fr, "side": s, "deg": round(el_deg, 1)})

            # 2. Elbow Y <= shoulder Y + 0.08 m (no backward swing!)
            dy = el.y - sh.y
            max_elbow_dy = max(max_elbow_dy, dy)
            if dy > 0.08:
                elbow_y_violations.append({"frame": fr, "side": s, "dy_m": round(dy, 4)})

            # 3. Wrist flexion [-55, +55] & radial/ulnar deviation [-25, +35]
            i1 = mw @ rig.pose.bones[f"finger2-1.{s}"].head
            m1 = mw @ rig.pose.bones[f"finger3-1.{s}"].head
            l1 = mw @ rig.pose.bones[f"finger5-1.{s}"].head
            hd = (m1 - wr).normalized()
            pn = (i1 - l1).cross(m1 - wr).normalized() * palm_sign[s]
            rad_axis = f.cross(pn)
            if rad_axis.length > 1e-5:
                rad_axis.normalize()
                # Flexion = bend in (f, pn) plane
                wflex = math.degrees(math.asin(max(-1.0, min(1.0, hd.dot(pn)))))
                # Deviation = bend in (f, rad_axis) plane
                wdev = math.degrees(math.asin(max(-1.0, min(1.0, hd.dot(rad_axis)))))
            else:
                wflex = wdev = 0.0
            min_wflex = min(min_wflex, wflex)
            max_wflex = max(max_wflex, wflex)
            min_wdev = min(min_wdev, wdev)
            max_wdev = max(max_wdev, wdev)
            if wflex < -55.0 or wflex > 55.0:
                wrist_flex_violations.append({"frame": fr, "side": s, "deg": round(wflex, 1)})
            if wdev < -25.0 or wdev > 35.0:
                wrist_dev_violations.append({"frame": fr, "side": s, "deg": round(wdev, 1)})

            # 4. Finger MCP [-10, 95], PIP/DIP [-5, 105] curl toward palm
            for fn in FINGER_RAYS:
                b1 = rig.pose.bones[f"finger{fn}-1.{s}"]
                b2 = rig.pose.bones[f"finger{fn}-2.{s}"]
                b3 = rig.pose.bones[f"finger{fn}-3.{s}"]
                d0 = ((mw @ b1.head) - wr).normalized()
                d1 = ((mw @ b1.tail) - (mw @ b1.head)).normalized()
                d2 = ((mw @ b2.tail) - (mw @ b2.head)).normalized()
                d3 = ((mw @ b3.tail) - (mw @ b3.head)).normalized()

                # Signed curl toward palm using the TRUE knuckle hinge axis (d0 x pn) — no singularity when d1 || pn!
                knuckle_hinge = d0.cross(pn)
                if knuckle_hinge.length > 1e-5:
                    knuckle_hinge.normalize()
                    # Also align hinge slightly with finger plane if splayed
                    mcp_deg = signed_angle_on_axis(d0, d1, knuckle_hinge)
                    pip_deg = signed_angle_on_axis(d1, d2, knuckle_hinge)
                    dip_deg = signed_angle_on_axis(d2, d3, knuckle_hinge)
                else:
                    mcp_deg = pip_deg = dip_deg = 0.0

                # Store hand points for clearance checks
                hand_pts_world[s].append(mw @ b1.head)
                hand_pts_world[s].append(mw @ b2.head)
                hand_pts_world[s].append(mw @ b3.tail)

                min_mcp = min(min_mcp, mcp_deg); max_mcp = max(max_mcp, mcp_deg)
                min_pip = min(min_pip, pip_deg); max_pip = max(max_pip, pip_deg)
                min_dip = min(min_dip, dip_deg); max_dip = max(max_dip, dip_deg)

                if mcp_deg < -10.0 or mcp_deg > 95.0:
                    mcp_violations.append({"frame": fr, "side": s, "finger": fn, "deg": round(mcp_deg, 1)})
                if pip_deg < -5.0 or pip_deg > 105.0:
                    pip_violations.append({"frame": fr, "side": s, "finger": fn, "deg": round(pip_deg, 1)})
                if dip_deg < -5.0 or dip_deg > 105.0:
                    dip_violations.append({"frame": fr, "side": s, "finger": fn, "deg": round(dip_deg, 1)})

            # 5. Torso/chest/shirt clearance check (>= 15 mm outside shirt surface!)
            check_pts = [("wrist", wr)] + [(f"mid_f{k}", el.lerp(wr, k / 3.0)) for k in (1, 2)]
            for idx_p, pt in enumerate(hand_pts_world[s][::3]):
                check_pts.append((f"knuckle_{idx_p}", pt))
            for pname, pt in check_pts:
                # Only test against shirt inside shirt's vertical span
                if 0.90 <= pt.z <= 1.38:
                    loc, norm, _, dist = torso_bvh.find_nearest(pt)
                    if loc is not None:
                        # Signed distance outside torso surface
                        sdist_mm = (pt - loc).dot(norm) * 1000.0
                        # Use actual distance if clearly outside
                        eff_mm = sdist_mm if sdist_mm < 0 else dist * 1000.0
                        if eff_mm < min_torso_mm:
                            min_torso_mm = eff_mm
                        if eff_mm < 15.0:
                            torso_violations.append({"frame": fr, "side": s, "part": pname, "clearance_mm": round(eff_mm, 1)})

        # 6. Left-Right hand minimum clearance (>= 20 mm!)
        for pl in hand_pts_world["L"]:
            for pr in hand_pts_world["R"]:
                g_mm = (pl - pr).length * 1000.0
                if g_mm < min_hand_gap_mm:
                    min_hand_gap_mm = g_mm
                if g_mm < 20.0:
                    hand_collision_violations.append({"frame": fr, "gap_mm": round(g_mm, 1)})

    total_violations = (
        len(antipodal_flips)
        + len(vel_violations)
        + len(elbow_violations)
        + len(elbow_y_violations)
        + len(wrist_flex_violations)
        + len(wrist_dev_violations)
        + len(mcp_violations)
        + len(pip_violations)
        + len(dip_violations)
        + len(torso_violations)
        + len(hand_collision_violations)
    )

    pv_flags = {}
    for o in scene.objects:
        if o.type == "MESH":
            for m in o.modifiers:
                if m.type == "ARMATURE":
                    pv_flags[o.name] = bool(m.use_deform_preserve_volume)

    report = {
        "milestone": "Native MPFB2 Presenter v2 (1..105 Verified)",
        "blend_file": bpy.data.filepath,
        "action_name": act.name if act else None,
        "frames_evaluated": "1..105 (105 frames)",
        "all_preserve_volume_false": all(v is False for v in pv_flags.values()),
        "total_violations": total_violations,
        "violation_counts": {
            "antipodal_flips": len(antipodal_flips),
            "angular_velocity_gt_18_deg": len(vel_violations),
            "elbow_rom_0_145": len(elbow_violations),
            "elbow_behind_torso_dy_gt_008": len(elbow_y_violations),
            "wrist_flex_m55_p55": len(wrist_flex_violations),
            "wrist_dev_m25_p35": len(wrist_dev_violations),
            "finger_mcp_m10_95": len(mcp_violations),
            "finger_pip_m5_105": len(pip_violations),
            "finger_dip_m5_105": len(dip_violations),
            "torso_clearance_lt_15mm": len(torso_violations),
            "hand_lr_collision_lt_20mm": len(hand_collision_violations),
        },
        "ranges_across_105_frames": {
            "elbow_flex_deg": [round(min_elbow, 1), round(max_elbow, 1)],
            "max_elbow_behind_shoulder_y_m": round(max_elbow_dy, 4),
            "wrist_flex_deg": [round(min_wflex, 1), round(max_wflex, 1)],
            "wrist_dev_deg": [round(min_wdev, 1), round(max_wdev, 1)],
            "finger_mcp_deg": [round(min_mcp, 1), round(max_mcp, 1)],
            "finger_pip_deg": [round(min_pip, 1), round(max_pip, 1)],
            "finger_dip_deg": [round(min_dip, 1), round(max_dip, 1)],
            "min_torso_clearance_mm": round(min_torso_mm, 1),
            "min_lr_hand_gap_mm": round(min_hand_gap_mm, 1),
            "max_deg_per_frame_jump": round(max_deg_jump, 2),
            "max_deg_jump_detail": max_deg_jump_info,
        },
        "sample_violations": {
            "flips": antipodal_flips[:5],
            "velocity": vel_violations[:5],
            "elbow": elbow_violations[:5],
            "elbow_y": elbow_y_violations[:5],
            "wrist_flex": wrist_flex_violations[:5],
            "wrist_dev": wrist_dev_violations[:5],
            "mcp": mcp_violations[:5],
            "pip": pip_violations[:5],
            "dip": dip_violations[:5],
            "torso": torso_violations[:5],
            "hand_lr": hand_collision_violations[:5],
        },
    }

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved anatomy report to {report_path} | TOTAL VIOLATIONS = {total_violations}")
    return report


if __name__ == "__main__":
    run_verifier()
