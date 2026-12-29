import json
import math
import traceback
from pathlib import Path

import bpy
from mathutils import Matrix, Quaternion, Vector

REPO = Path(r"C:\Users\karth\Projects\signbridge-ai")
RIG_BLEND = REPO / r"signbridge-avatar\blender\signbridge_rig.blend"
META_JSON = REPO / r"signbridge-avatar\assets\source\human-muscle-rig\female-1.2.0\human-muscle-rig-female-1.2.0\human-muscle-rig.female.json"
OUT_BLEND = REPO / r"signbridge-avatar\blender\signbridge_m4_poses.blend"
OUT_REPORT = REPO / r"signbridge-avatar\tests\m4_poses_report.json"
ERROR_LOG = REPO / r"signbridge-avatar\tests\m4_error.log"


def gltf_axis_to_blender(axis):
    # source metadata axes: +X left, +Y up, +Z front -> Blender Z-up: (x, -z, y)
    return Vector((axis[0], -axis[2], axis[1])).normalized()


def apply_dof_deg(arm, joint_map, pose_dict, joint_name, dof_name, deg):
    j = joint_map.get(joint_name)
    if not j:
        return
    axis_gltf = j.get("dof", {}).get(dof_name)
    if not axis_gltf:
        return
    b = arm.data.bones.get(joint_name)
    if not b:
        return
    axis_arm = gltf_axis_to_blender(axis_gltf)
    axis_local = b.matrix_local.to_3x3().inverted() @ axis_arm
    q_step = Quaternion(axis_local.normalized(), math.radians(deg))
    q_prev = pose_dict.get(joint_name, Quaternion((1.0, 0.0, 0.0, 0.0)))
    pose_dict[joint_name] = q_step @ q_prev


def apply_world_axis_deg(arm, pose_dict, joint_name, axis_gltf, deg):
    b = arm.data.bones.get(joint_name)
    if not b:
        return
    axis_arm = gltf_axis_to_blender(axis_gltf)
    axis_local = b.matrix_local.to_3x3().inverted() @ axis_arm
    q_step = Quaternion(axis_local.normalized(), math.radians(deg))
    q_prev = pose_dict.get(joint_name, Quaternion((1.0, 0.0, 0.0, 0.0)))
    pose_dict[joint_name] = q_step @ q_prev


def apply_arm_pose(arm, joint_map, drivers, pose_dict, side, flexion=0.0, abduction=0.0, horizontal=0.0, rotation=0.0, elbow=0.0, supination=0.0, wrist_flex=0.0, wrist_dev=0.0):
    sfx = "l" if side == "left" else "r"
    ua = f"upper_arm_{sfx}"
    apply_dof_deg(arm, joint_map, pose_dict, ua, "flexion", flexion)
    apply_dof_deg(arm, joint_map, pose_dict, ua, "abduction", abduction)
    apply_dof_deg(arm, joint_map, pose_dict, ua, "horizontal", horizontal)
    apply_dof_deg(arm, joint_map, pose_dict, ua, "rotation", rotation)

    sr = drivers.get("shoulder_rhythm", {})
    arm_elev = max(abs(flexion), abs(abduction))
    if sr and arm_elev > sr.get("from", 30):
        delta = min(sr.get("limit", 55), (arm_elev - sr.get("from", 30)) * sr.get("share", 0.36))
        split = sr.get("split", {})
        if "girdle.lift" in split:
            apply_dof_deg(arm, joint_map, pose_dict, f"girdle_{sfx}", "lift", delta * split["girdle.lift"])
        if "acromion.turn" in split:
            apply_dof_deg(arm, joint_map, pose_dict, f"acromion_{sfx}", "turn", delta * split["acromion.turn"])

    apply_dof_deg(arm, joint_map, pose_dict, f"forearm_{sfx}", "flexion", elbow)
    apply_dof_deg(arm, joint_map, pose_dict, f"radius_{sfx}", "supination", supination)
    apply_dof_deg(arm, joint_map, pose_dict, f"hand_{sfx}", "flexion", wrist_flex)
    apply_dof_deg(arm, joint_map, pose_dict, f"hand_{sfx}", "deviation", wrist_dev)


def curl_finger(arm, joint_map, pose_dict, side, finger, d1, d2, d3):
    sfx = "l" if side == "left" else "r"
    apply_dof_deg(arm, joint_map, pose_dict, f"{finger}_01_{sfx}", "flexion", d1)
    apply_dof_deg(arm, joint_map, pose_dict, f"{finger}_02_{sfx}", "flexion", d2)
    apply_dof_deg(arm, joint_map, pose_dict, f"{finger}_03_{sfx}", "flexion", d3)


def apply_thumb(arm, joint_map, pose_dict, side, flex1=0.0, abd1=0.0, rot1=0.0, flex2=0.0, flex3=0.0):
    sfx = "l" if side == "left" else "r"
    apply_dof_deg(arm, joint_map, pose_dict, f"thumb_01_{sfx}", "flexion", flex1)
    apply_dof_deg(arm, joint_map, pose_dict, f"thumb_01_{sfx}", "abduction", abd1)
    apply_dof_deg(arm, joint_map, pose_dict, f"thumb_01_{sfx}", "rotation", rot1)
    apply_dof_deg(arm, joint_map, pose_dict, f"thumb_02_{sfx}", "flexion", flex2)
    apply_dof_deg(arm, joint_map, pose_dict, f"thumb_03_{sfx}", "flexion", flex3)


def fk_bone_matrix(arm, bone_name, pose_dict, cache):
    if bone_name in cache:
        return cache[bone_name]
    b = arm.data.bones[bone_name]
    q = pose_dict.get(bone_name)
    m_basis = q.to_matrix().to_4x4() if q is not None else Matrix.Identity(4)
    if b.parent is None:
        m = b.matrix_local @ m_basis
    else:
        m_parent = fk_bone_matrix(arm, b.parent.name, pose_dict, cache)
        rest_rel = b.parent.matrix_local.inverted() @ b.matrix_local
        m = m_parent @ rest_rel @ m_basis
    cache[bone_name] = m
    return m


def fk_head_world(arm, bone_name, pose_dict):
    m = fk_bone_matrix(arm, bone_name, pose_dict, {})
    return arm.matrix_world @ m.to_translation()


def fk_tip_world(arm, bone_name, pose_dict):
    b = arm.data.bones[bone_name]
    m = fk_bone_matrix(arm, bone_name, pose_dict, {})
    return arm.matrix_world @ (m @ Vector((0.0, b.length, 0.0)))


def dist_mm(a, b):
    return round(float((a - b).length * 1000.0), 1)


def dof_limit(joint_map, joint_name, dof_name, default_lo, default_hi):
    lim = joint_map.get(joint_name, {}).get("limits", {}).get(dof_name, {}).get("limit")
    if isinstance(lim, list) and len(lim) == 2:
        return lim[0], lim[1]
    return default_lo, default_hi


def linspace(lo, hi, n):
    if n <= 1:
        return [round(float(lo), 1)]
    return [round(lo + (hi - lo) * i / (n - 1), 1) for i in range(n)]


def probe_thumb_dofs(arm, joint_map):
    base = {}
    t0 = fk_tip_world(arm, "thumb_03_r", base)
    i0 = fk_tip_world(arm, "index_03_r", base)
    l0 = fk_tip_world(arm, "little_03_r", base)
    palm0 = fk_head_world(arm, "middle_01_r", base)
    probes = {
        "_rest_mm": {
            "d_index_mm": dist_mm(t0, i0),
            "d_little_mm": dist_mm(t0, l0),
            "d_palm_mm": dist_mm(t0, palm0),
        }
    }
    for jname, dof in [
        ("thumb_01_r", "flexion"),
        ("thumb_01_r", "abduction"),
        ("thumb_01_r", "rotation"),
        ("thumb_02_r", "flexion"),
        ("thumb_03_r", "flexion"),
    ]:
        lo, hi = dof_limit(joint_map, jname, dof, -30, 30)
        res = {}
        for tag, val in (("min", lo), ("plus20", min(20, hi)), ("minus20", max(-20, lo)), ("max", hi)):
            p = {}
            apply_dof_deg(arm, joint_map, p, jname, dof, val)
            t = fk_tip_world(arm, "thumb_03_r", p)
            res[f"{tag}({val})"] = {
                "d_index_mm": dist_mm(t, i0),
                "d_little_mm": dist_mm(t, l0),
                "d_palm_mm": dist_mm(t, palm0),
            }
        probes[f"{jname}.{dof}"] = res
    return probes


def solve_best_thumb(arm, joint_map, target_bone, finger_setup_fn, target_at_head=False):
    f1_lo, f1_hi = dof_limit(joint_map, "thumb_01_r", "flexion", -20, 50)
    a1_lo, a1_hi = dof_limit(joint_map, "thumb_01_r", "abduction", -10, 60)
    r1_lo, r1_hi = dof_limit(joint_map, "thumb_01_r", "rotation", -20, 45)
    f2_lo, f2_hi = dof_limit(joint_map, "thumb_02_r", "flexion", -10, 80)
    f3_lo, f3_hi = dof_limit(joint_map, "thumb_03_r", "flexion", -10, 80)

    base_p = {}
    finger_setup_fn(base_p)
    target_pos = fk_head_world(arm, target_bone, base_p) if target_at_head else fk_tip_world(arm, target_bone, base_p)

    best_lim = None
    for f1 in linspace(f1_lo, f1_hi, 6):
        for a1 in linspace(a1_lo, a1_hi, 6):
            for r1 in linspace(r1_lo, r1_hi, 6):
                for f23 in (0.0, 0.35, 0.65, 0.95):
                    f2 = round(max(0.0, f2_hi) * f23, 1)
                    f3 = round(max(0.0, f3_hi) * f23, 1)
                    p = dict(base_p)
                    apply_thumb(arm, joint_map, p, "right", flex1=f1, abd1=a1, rot1=r1, flex2=f2, flex3=f3)
                    d = (fk_tip_world(arm, "thumb_03_r", p) - target_pos).length * 1000.0
                    if best_lim is None or d < best_lim[0]:
                        best_lim = (d, (f1, a1, r1, f2, f3))

    best_wide = best_lim
    if best_lim[0] > 25.0:
        for f1 in linspace(-60, 60, 7):
            for a1 in linspace(-60, 60, 7):
                for r1 in linspace(-60, 60, 5):
                    for f23 in (0.0, 0.5, 0.9):
                        f2 = round(max(0.0, f2_hi) * f23, 1)
                        f3 = round(max(0.0, f3_hi) * f23, 1)
                        p = dict(base_p)
                        apply_thumb(arm, joint_map, p, "right", flex1=f1, abd1=a1, rot1=r1, flex2=f2, flex3=f3)
                        d = (fk_tip_world(arm, "thumb_03_r", p) - target_pos).length * 1000.0
                        if d < best_wide[0]:
                            best_wide = (d, (f1, a1, r1, f2, f3))

    keys = ("flex1", "abd1", "rot1", "flex2", "flex3")
    return {
        "within_metadata_limit": {
            "dist_mm": round(best_lim[0], 1),
            "params": dict(zip(keys, best_lim[1])),
        },
        "diagnostic_wide_range": {
            "dist_mm": round(best_wide[0], 1),
            "params": dict(zip(keys, best_wide[1])),
        },
    }


def solve_two_hand_contact(arm, joint_map, drivers):
    best = None
    for horiz in range(0, 32, 2):
        for rot in (-20, -10, 0, 10, 20):
            for flex in (40, 48, 56):
                p = {}
                apply_arm_pose(arm, joint_map, drivers, p, "right", flexion=flex, abduction=10, horizontal=horiz, rotation=rot, elbow=88, supination=-75)
                apply_arm_pose(arm, joint_map, drivers, p, "left", flexion=flex, abduction=10, horizontal=horiz, rotation=rot, elbow=88, supination=-75)
                apply_dof_deg(arm, joint_map, p, "spine_03", "flexion", 4.0)
                apply_dof_deg(arm, joint_map, p, "head", "flexion", 5.0)
                hr = fk_head_world(arm, "hand_r", p)
                hl = fk_head_world(arm, "hand_l", p)
                if hr.x > -0.03 or hl.x < 0.03:
                    continue
                gap = (hr - hl).length * 1000.0
                score = abs(gap - 90.0)
                if best is None or score < best[0]:
                    best = (score, gap, horiz, rot, flex)
    if best is None:
        return {"horiz": 10, "rot": 0, "flex": 48, "wrist_gap_mm": None}
    return {"horiz": best[2], "rot": best[3], "flex": best[4], "wrist_gap_mm": round(best[1], 1)}


def reset_pose(arm):
    ident = Quaternion((1.0, 0.0, 0.0, 0.0))
    zero = Vector((0.0, 0.0, 0.0))
    for pb in arm.pose.bones:
        pb.rotation_quaternion = ident
        pb.location = zero


def set_collection_visible(name, visible):
    col = bpy.data.collections.get(name)
    if col is None:
        return
    col.hide_viewport = not visible
    col.hide_render = not visible
    for obj in col.objects:
        obj.hide_set(not visible)
        obj.hide_render = not visible


def main():
    if not RIG_BLEND.exists():
        raise FileNotFoundError(f"Missing M3 blend file: {RIG_BLEND}")

    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    joint_map = {j["name"]: j for j in meta.get("joints", [])}
    drivers = meta.get("drivers", {})

    bpy.ops.wm.open_mainfile(filepath=str(RIG_BLEND))
    arm = bpy.data.objects["Armature"]

    set_collection_visible("ANATOMY_MUSCLES", True)
    set_collection_visible("ANATOMY_BONES", True)
    set_collection_visible("ANATOMY_CONNECTIVE", False)
    set_collection_visible("AVATAR_SKIN", True)

    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"

    thumb_probes = probe_thumb_dofs(arm, joint_map)

    def pinch_fingers(p):
        curl_finger(arm, joint_map, p, "right", "index", 55, 65, 45)
        for f in ("middle", "ring", "little"):
            curl_finger(arm, joint_map, p, "right", f, 12, 10, 8)

    def opp_fingers(p):
        for f in ("index", "middle", "ring"):
            curl_finger(arm, joint_map, p, "right", f, 10, 8, 5)
        curl_finger(arm, joint_map, p, "right", "little", 30, 35, 25)

    def fist_fingers(p):
        for f in ("index", "middle", "ring", "little"):
            curl_finger(arm, joint_map, p, "right", f, 85, 95, 70)

    pinch_sol = solve_best_thumb(arm, joint_map, "index_03_r", pinch_fingers, target_at_head=False)
    opp_sol = solve_best_thumb(arm, joint_map, "little_03_r", opp_fingers, target_at_head=False)
    fist_thumb_sol = solve_best_thumb(arm, joint_map, "middle_02_r", fist_fingers, target_at_head=True)
    contact_sol = solve_two_hand_contact(arm, joint_map, drivers)

    pinch_params = pinch_sol["within_metadata_limit"]["params"]
    opp_params = opp_sol["within_metadata_limit"]["params"]
    fist_params = fist_thumb_sol["within_metadata_limit"]["params"]

    arm.animation_data_clear()
    action = bpy.data.actions.new(name="SignBridge_M4_Prototype_v2")
    arm.animation_data_create()
    arm.animation_data.action = action

    def build_pose(pose_name):
        p = {}
        if pose_name == "0_rest":
            return p
        if pose_name == "1_open_palm":
            apply_arm_pose(arm, joint_map, drivers, p, "right", flexion=25, abduction=10, elbow=95, supination=-75)
            apply_arm_pose(arm, joint_map, drivers, p, "left", flexion=10, abduction=5, elbow=20)
            apply_thumb(arm, joint_map, p, "right", flex1=0, abd1=25, rot1=0, flex2=0, flex3=0)
            return p
        if pose_name == "2_fist":
            apply_arm_pose(arm, joint_map, drivers, p, "right", flexion=25, abduction=10, elbow=95, supination=-75)
            apply_arm_pose(arm, joint_map, drivers, p, "left", flexion=10, abduction=5, elbow=20)
            fist_fingers(p)
            apply_thumb(arm, joint_map, p, "right", **fist_params)
            return p
        if pose_name == "3_index_point":
            apply_arm_pose(arm, joint_map, drivers, p, "right", flexion=30, abduction=12, elbow=95, supination=-85)
            apply_arm_pose(arm, joint_map, drivers, p, "left", flexion=10, abduction=5, elbow=20)
            for f in ("middle", "ring", "little"):
                curl_finger(arm, joint_map, p, "right", f, 85, 95, 70)
            apply_thumb(arm, joint_map, p, "right", **fist_params)
            return p
        if pose_name == "4_v_handshape":
            apply_arm_pose(arm, joint_map, drivers, p, "right", flexion=30, abduction=12, elbow=95, supination=-85)
            apply_arm_pose(arm, joint_map, drivers, p, "left", flexion=10, abduction=5, elbow=20)
            apply_world_axis_deg(arm, p, "index_01_r", [0.0, 0.0, 1.0], -14.0)
            apply_world_axis_deg(arm, p, "middle_01_r", [0.0, 0.0, 1.0], 14.0)
            for f in ("ring", "little"):
                curl_finger(arm, joint_map, p, "right", f, 85, 95, 70)
            apply_thumb(arm, joint_map, p, "right", **fist_params)
            return p
        if pose_name == "5_thumb_index_pinch":
            apply_arm_pose(arm, joint_map, drivers, p, "right", flexion=30, abduction=12, elbow=95, supination=-70)
            apply_arm_pose(arm, joint_map, drivers, p, "left", flexion=10, abduction=5, elbow=20)
            pinch_fingers(p)
            apply_thumb(arm, joint_map, p, "right", **pinch_params)
            return p
        if pose_name == "6_thumb_opposition":
            apply_arm_pose(arm, joint_map, drivers, p, "right", flexion=30, abduction=10, elbow=95, supination=-90)
            apply_arm_pose(arm, joint_map, drivers, p, "left", flexion=10, abduction=5, elbow=20)
            opp_fingers(p)
            apply_thumb(arm, joint_map, p, "right", **opp_params)
            return p
        if pose_name == "7_two_hand_contact":
            apply_arm_pose(
                arm, joint_map, drivers, p, "right",
                flexion=contact_sol["flex"], abduction=10,
                horizontal=contact_sol["horiz"], rotation=contact_sol["rot"],
                elbow=88, supination=-75,
            )
            apply_arm_pose(
                arm, joint_map, drivers, p, "left",
                flexion=contact_sol["flex"], abduction=10,
                horizontal=contact_sol["horiz"], rotation=contact_sol["rot"],
                elbow=88, supination=-75,
            )
            apply_dof_deg(arm, joint_map, p, "spine_03", "flexion", 4.0)
            apply_dof_deg(arm, joint_map, p, "head", "flexion", 5.0)
            return p
        return p

    poses = [
        (1, "0_rest"),
        (15, "1_open_palm"),
        (30, "2_fist"),
        (45, "3_index_point"),
        (60, "4_v_handshape"),
        (75, "5_thumb_index_pinch"),
        (90, "6_thumb_opposition"),
        (105, "7_two_hand_contact"),
    ]

    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 105
    scene.render.fps = 30

    metrics = {}
    for frame, pose_name in poses:
        scene.frame_set(frame)
        reset_pose(arm)
        pose_dict = build_pose(pose_name)
        for bname, q in pose_dict.items():
            pb = arm.pose.bones.get(bname)
            if pb:
                pb.rotation_quaternion = q
        bpy.context.view_layer.update()

        for pb in arm.pose.bones:
            pb.keyframe_insert(data_path="rotation_quaternion", frame=frame)

        t_r = arm.matrix_world @ arm.pose.bones["thumb_03_r"].tail
        i_r = arm.matrix_world @ arm.pose.bones["index_03_r"].tail
        m_r = arm.matrix_world @ arm.pose.bones["middle_03_r"].tail
        l_r = arm.matrix_world @ arm.pose.bones["little_03_r"].tail
        h_r = arm.matrix_world @ arm.pose.bones["hand_r"].head
        h_l = arm.matrix_world @ arm.pose.bones["hand_l"].head

        metrics[pose_name] = {
            "frame": frame,
            "thumb_to_index_tip_mm_r": dist_mm(t_r, i_r),
            "index_to_middle_tip_mm_r": dist_mm(i_r, m_r),
            "thumb_to_little_tip_mm_r": dist_mm(t_r, l_r),
            "palm_to_palm_wrist_mm": dist_mm(h_r, h_l),
            "hand_r_world_m": [round(float(x), 4) for x in h_r],
            "hand_l_world_m": [round(float(x), 4) for x in h_l],
        }

    scene.frame_set(60)
    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    right_dofs = {
        j["name"]: {"dof": j.get("dof", {}), "limits": j.get("limits", {})}
        for j in meta.get("joints", [])
        if j["name"] in (
            "thumb_01_r", "thumb_02_r", "thumb_03_r",
            "index_01_r", "index_02_r", "index_03_r",
            "middle_01_r", "ring_01_r", "little_01_r", "little_03_r",
            "girdle_r", "acromion_r", "scapula_r", "shoulder_r", "upper_arm_r", "radius_r", "hand_r",
        )
    }

    report = {
        "source_blend": str(RIG_BLEND),
        "output_blend": str(OUT_BLEND),
        "action_name": action.name,
        "blender_version": bpy.app.version_string,
        "solved_params": {
            "pinch": pinch_sol,
            "opposition_to_little": opp_sol,
            "fist_thumb": fist_thumb_sol,
            "two_hand_contact": contact_sol,
        },
        "thumb_dof_probes": thumb_probes,
        "right_joint_dofs": right_dofs,
        "poses": metrics,
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"solved_params": report["solved_params"], "poses": metrics}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        ERROR_LOG.write_text(traceback.format_exc(), encoding="utf-8")
        raise