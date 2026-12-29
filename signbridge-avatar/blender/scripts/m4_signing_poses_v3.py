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
OUT_REPORT = REPO / r"signbridge-avatar\tests\m4_poses_v3_report.json"
ERROR_LOG = REPO / r"signbridge-avatar\tests\m4_v3_error.log"


def gltf_axis_to_blender(axis):
    # source metadata axes: +X left, +Y up, +Z front -> Blender Z-up: (x, -z, y)
    return Vector((axis[0], -axis[2], axis[1])).normalized()


def gltf_point_to_blender(pt):
    return Vector((pt[0], -pt[2], pt[1]))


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


def fk_head_world(arm, bone_name, pose_dict, cache=None):
    if cache is None:
        cache = {}
    return arm.matrix_world @ fk_bone_matrix(arm, bone_name, pose_dict, cache).to_translation()


def fk_tip_world(arm, bone_name, pose_dict, cache=None):
    if cache is None:
        cache = {}
    b = arm.data.bones[bone_name]
    m = fk_bone_matrix(arm, bone_name, pose_dict, cache)
    return arm.matrix_world @ (m @ Vector((0.0, b.length, 0.0)))


def apply_arm_pose(arm, joint_map, drivers, pose_dict, side, flexion=0.0, abduction=0.0, horizontal=0.0, rotation=0.0, elbow=0.0, supination=0.0, wrist_flex=0.0, wrist_dev=0.0, shoulder_elev=0.0):
    sfx = "l" if side == "left" else "r"
    ua = f"upper_arm_{sfx}"
    apply_dof_deg(arm, joint_map, pose_dict, ua, "flexion", flexion)
    apply_dof_deg(arm, joint_map, pose_dict, ua, "abduction", abduction)
    apply_dof_deg(arm, joint_map, pose_dict, ua, "horizontal", horizontal)
    apply_dof_deg(arm, joint_map, pose_dict, ua, "rotation", rotation)

    if shoulder_elev != 0.0:
        apply_dof_deg(arm, joint_map, pose_dict, f"shoulder_{sfx}", "elevation", shoulder_elev)
        with_map = drivers.get("with", {})
        if "acromion.level" in with_map and "shoulder.elevation" in with_map["acromion.level"]:
            factor = with_map["acromion.level"]["shoulder.elevation"]
            apply_dof_deg(arm, joint_map, pose_dict, f"acromion_{sfx}", "level", shoulder_elev * factor)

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


def apply_drivers_ease_and_keeps(arm, meta_joints, drivers, pose_dict):
    ident = Quaternion((1.0, 0.0, 0.0, 0.0))
    bone_map = arm.data.bones

    # 1. clavicle follow scapula AC-joint point
    follow_list = drivers.get("follow", [])
    cache = {}
    applied_follow = []
    for f in follow_list:
        j_base = f.get("joint")
        of_base = f.get("of")
        pt_meta = f.get("point")
        if not j_base or not of_base or not pt_meta:
            continue
        for sfx, x_sign in (("r", 1.0), ("l", -1.0)):
            clav_name = f"{j_base}_{sfx}"
            scap_name = f"{of_base}_{sfx}"
            if clav_name not in bone_map or scap_name not in bone_map:
                continue
            b_clav = bone_map[clav_name]
            b_scap = bone_map[scap_name]
            pt_arm = gltf_point_to_blender((pt_meta[0] * x_sign, pt_meta[1], pt_meta[2]))
            v_rest = pt_arm - b_clav.head_local
            if v_rest.length < 1e-6:
                continue
            pt_in_scap = b_scap.matrix_local.inverted() @ pt_arm
            m_clav_cur = fk_bone_matrix(arm, clav_name, pose_dict, cache)
            m_scap_cur = fk_bone_matrix(arm, scap_name, pose_dict, cache)
            v_cur = (m_scap_cur @ pt_in_scap) - m_clav_cur.to_translation()
            if v_cur.length < 1e-6:
                continue
            r_clav_cur = m_clav_cur.to_3x3()
            r_clav_rest = b_clav.matrix_local.to_3x3()
            v_no_follow = (r_clav_cur @ r_clav_rest.inverted()) @ v_rest
            q_delta_arm = v_no_follow.normalized().rotation_difference(v_cur.normalized())
            r_new_basis = r_clav_cur.inverted() @ q_delta_arm.to_matrix() @ r_clav_cur @ (pose_dict.get(clav_name, ident).to_matrix())
            pose_dict[clav_name] = r_new_basis.to_quaternion().normalized()
            cache.pop(clav_name, None)
            applied_follow.append(clav_name)

    # 2. ease helper joints (partial armature-space delta rotation of `of` bone)
    applied_ease = []
    for j in meta_joints:
        ease = j.get("ease")
        if not ease:
            continue
        b_name = j["name"]
        of_name = ease.get("of")
        share = float(ease.get("share", 0.0))
        if b_name not in bone_map or of_name not in bone_map:
            continue
        q_of_basis = pose_dict.get(of_name, ident)
        r_of_rest = bone_map[of_name].matrix_local.to_3x3()
        r_b_rest = bone_map[b_name].matrix_local.to_3x3()
        q_of_arm = (r_of_rest @ q_of_basis.to_matrix() @ r_of_rest.inverted()).to_quaternion().normalized()
        q_part_arm = ident.slerp(q_of_arm, share).normalized()
        q_b_basis = (r_b_rest.inverted() @ q_part_arm.to_matrix() @ r_b_rest).to_quaternion().normalized()
        pose_dict[b_name] = q_b_basis
        applied_ease.append(b_name)

    # 3. keeps joints (preserve orientation delta of kept bone in armature space)
    cache = {}
    applied_keeps = []
    for j in meta_joints:
        keeps_name = j.get("keeps")
        if not keeps_name:
            continue
        b_name = j["name"]
        if b_name not in bone_map or keeps_name not in bone_map:
            continue
        b = bone_map[b_name]
        if b.parent is None:
            continue
        p_name = b.parent.name
        r_b_rest = b.matrix_local.to_3x3()
        r_p_rest = b.parent.matrix_local.to_3x3()
        r_k_rest = bone_map[keeps_name].matrix_local.to_3x3()
        r_p_pose = fk_bone_matrix(arm, p_name, pose_dict, cache).to_3x3()
        r_k_pose = fk_bone_matrix(arm, keeps_name, pose_dict, cache).to_3x3()
        r_b_basis = r_b_rest.inverted() @ r_p_rest @ r_p_pose.inverted() @ r_k_pose @ r_k_rest.inverted() @ r_b_rest
        pose_dict[b_name] = r_b_basis.to_quaternion().normalized()
        cache.pop(b_name, None)
        applied_keeps.append(b_name)

    return {"follow": applied_follow, "ease": len(applied_ease), "keeps": len(applied_keeps)}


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


def dist_mm(a, b):
    return round(float((a - b).length * 1000.0), 1)


def solve_upright_two_hand_contact(arm, joint_map, drivers):
    fingers = ("thumb", "index", "middle", "ring", "little")
    best = None
    for flex in (18, 26, 34, 42):
        for abd in (6, 12, 18):
            for horiz in (-6, 0, 6, 12, 18):
                for rot in (-15, 0, 15, 30):
                    for elbow in (85, 95, 105):
                        for sup in (-90, -105, -120):
                            for w_flex in (-15, 0, 15):
                                p = {}
                                apply_arm_pose(
                                    arm, joint_map, drivers, p, "right",
                                    flexion=flex, abduction=abd, horizontal=horiz,
                                    rotation=rot, elbow=elbow, supination=sup, wrist_flex=w_flex,
                                )
                                apply_arm_pose(
                                    arm, joint_map, drivers, p, "left",
                                    flexion=flex, abduction=abd, horizontal=horiz,
                                    rotation=rot, elbow=elbow, supination=sup, wrist_flex=w_flex,
                                )
                                apply_dof_deg(arm, joint_map, p, "spine_03", "flexion", 3.0)
                                apply_dof_deg(arm, joint_map, p, "head", "flexion", 4.0)
                                cache = {}
                                hr = fk_head_world(arm, "hand_r", p, cache)
                                hl = fk_head_world(arm, "hand_l", p, cache)
                                if hr.y > -0.22 or hr.z < 1.00 or hr.z > 1.28:
                                    continue
                                if hr.x > -0.025 or hl.x < 0.025:
                                    continue
                                min_tip_clear = 999.0
                                upright_ok = True
                                for f in fingers:
                                    tr = fk_tip_world(arm, f"{f}_03_r", p, cache)
                                    tl = fk_tip_world(arm, f"{f}_03_l", p, cache)
                                    if tr.x > -0.008 or tl.x < 0.008:
                                        upright_ok = False
                                        break
                                    min_tip_clear = min(min_tip_clear, abs(tr.x) * 1000.0, abs(tl.x) * 1000.0)
                                if not upright_ok:
                                    continue
                                mr = fk_tip_world(arm, "middle_03_r", p, cache)
                                tip_dx = abs(mr.x - hr.x)
                                tip_dz = mr.z - hr.z
                                if tip_dz < 0.05 or tip_dx > 0.06:
                                    continue
                                pr = fk_head_world(arm, "middle_01_r", p, cache)
                                pl = fk_head_world(arm, "middle_01_l", p, cache)
                                palm_gap_mm = (pr - pl).length * 1000.0
                                wrist_gap_mm = (hr - hl).length * 1000.0
                                if palm_gap_mm < 35.0 or palm_gap_mm > 140.0:
                                    continue
                                score = abs(palm_gap_mm - 55.0) + abs(wrist_gap_mm - 75.0) * 0.5 + tip_dx * 250.0 - tip_dz * 120.0
                                if best is None or score < best[0]:
                                    best = (score, {
                                        "flex": flex, "abd": abd, "horiz": horiz,
                                        "rot": rot, "elbow": elbow, "sup": sup, "wrist_flex": w_flex,
                                        "wrist_gap_mm": round(wrist_gap_mm, 1),
                                        "palm_gap_mm": round(palm_gap_mm, 1),
                                        "min_tip_midline_clear_mm": round(min_tip_clear, 1),
                                        "tip_dz_m": round(tip_dz, 4),
                                        "tip_dx_m": round(tip_dx, 4),
                                    })
    if best is None:
        return {"fallback": True, "flex": 30, "abd": 12, "horiz": 6, "rot": 0, "elbow": 95, "sup": -90, "wrist_flex": 0}
    return best[1]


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


def ensure_review_camera(scene):
    cam_obj = bpy.data.objects.get("Review_Camera")
    if cam_obj is None:
        cam_data = bpy.data.cameras.new(name="Review_Camera")
        cam_obj = bpy.data.objects.new(name="Review_Camera", object_data=cam_data)
        scene.collection.objects.link(cam_obj)
    cam_obj.data.lens = 50.0
    cam_obj.location = Vector((0.0, -2.1, 1.15))
    target = Vector((0.0, -0.15, 1.12))
    direction = target - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj


def main():
    if not RIG_BLEND.exists():
        raise FileNotFoundError(f"Missing M3 blend file: {RIG_BLEND}")

    meta = json.loads(META_JSON.read_text(encoding="utf-8"))
    meta_joints = meta.get("joints", [])
    joint_map = {j["name"]: j for j in meta_joints}
    drivers = meta.get("drivers", {})

    pinch_params = {"flex1": -20.0, "abd1": 4.0, "rot1": -7.0, "flex2": 66.5, "flex3": 85.5}
    opp_params = {"flex1": 36.0, "abd1": 32.0, "rot1": -20.0, "flex2": 66.5, "flex3": 85.5}
    fist_params = {"flex1": 50.0, "abd1": 4.0, "rot1": -20.0, "flex2": 24.5, "flex3": 31.5}

    bpy.ops.wm.open_mainfile(filepath=str(RIG_BLEND))
    arm = bpy.data.objects["Armature"]

    arm.data.display_type = "STICK"
    set_collection_visible("AVATAR_RIG", False)
    set_collection_visible("ANATOMY_MUSCLES", True)
    set_collection_visible("ANATOMY_BONES", True)
    set_collection_visible("ANATOMY_CONNECTIVE", False)
    set_collection_visible("AVATAR_SKIN", True)

    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"

    contact_sol = solve_upright_two_hand_contact(arm, joint_map, drivers)

    arm.animation_data_clear()
    action = bpy.data.actions.new(name="SignBridge_M4_Prototype_v3")
    arm.animation_data_create()
    arm.animation_data.action = action

    def build_pose(pose_name):
        p = {}
        if pose_name == "0_rest":
            return p, apply_drivers_ease_and_keeps(arm, meta_joints, drivers, p)
        if pose_name == "1_open_palm":
            apply_arm_pose(arm, joint_map, drivers, p, "right", flexion=25, abduction=10, elbow=95, supination=-75)
            apply_arm_pose(arm, joint_map, drivers, p, "left", flexion=10, abduction=5, elbow=20)
            apply_thumb(arm, joint_map, p, "right", flex1=0, abd1=25, rot1=0, flex2=0, flex3=0)
        elif pose_name == "2_fist":
            apply_arm_pose(arm, joint_map, drivers, p, "right", flexion=25, abduction=10, elbow=95, supination=-75)
            apply_arm_pose(arm, joint_map, drivers, p, "left", flexion=10, abduction=5, elbow=20)
            for f in ("index", "middle", "ring", "little"):
                curl_finger(arm, joint_map, p, "right", f, 85, 95, 70)
            apply_thumb(arm, joint_map, p, "right", **fist_params)
        elif pose_name == "3_index_point":
            apply_arm_pose(arm, joint_map, drivers, p, "right", flexion=30, abduction=12, elbow=95, supination=-85)
            apply_arm_pose(arm, joint_map, drivers, p, "left", flexion=10, abduction=5, elbow=20)
            for f in ("middle", "ring", "little"):
                curl_finger(arm, joint_map, p, "right", f, 85, 95, 70)
            apply_thumb(arm, joint_map, p, "right", **fist_params)
        elif pose_name == "4_v_handshape":
            apply_arm_pose(arm, joint_map, drivers, p, "right", flexion=30, abduction=12, elbow=95, supination=-85)
            apply_arm_pose(arm, joint_map, drivers, p, "left", flexion=10, abduction=5, elbow=20)
            apply_world_axis_deg(arm, p, "index_01_r", [0.0, 0.0, 1.0], -14.0)
            apply_world_axis_deg(arm, p, "middle_01_r", [0.0, 0.0, 1.0], 14.0)
            for f in ("ring", "little"):
                curl_finger(arm, joint_map, p, "right", f, 85, 95, 70)
            apply_thumb(arm, joint_map, p, "right", **fist_params)
        elif pose_name == "5_thumb_index_pinch":
            apply_arm_pose(arm, joint_map, drivers, p, "right", flexion=30, abduction=12, elbow=95, supination=-70)
            apply_arm_pose(arm, joint_map, drivers, p, "left", flexion=10, abduction=5, elbow=20)
            curl_finger(arm, joint_map, p, "right", "index", 55, 65, 45)
            for f in ("middle", "ring", "little"):
                curl_finger(arm, joint_map, p, "right", f, 12, 10, 8)
            apply_thumb(arm, joint_map, p, "right", **pinch_params)
        elif pose_name == "6_thumb_opposition":
            apply_arm_pose(arm, joint_map, drivers, p, "right", flexion=30, abduction=10, elbow=95, supination=-90)
            apply_arm_pose(arm, joint_map, drivers, p, "left", flexion=10, abduction=5, elbow=20)
            for f in ("index", "middle", "ring"):
                curl_finger(arm, joint_map, p, "right", f, 10, 8, 5)
            curl_finger(arm, joint_map, p, "right", "little", 30, 35, 25)
            apply_thumb(arm, joint_map, p, "right", **opp_params)
        elif pose_name == "7_two_hand_contact":
            apply_arm_pose(
                arm, joint_map, drivers, p, "right",
                flexion=contact_sol["flex"], abduction=contact_sol["abd"],
                horizontal=contact_sol["horiz"], rotation=contact_sol["rot"],
                elbow=contact_sol["elbow"], supination=contact_sol["sup"],
                wrist_flex=contact_sol["wrist_flex"],
            )
            apply_arm_pose(
                arm, joint_map, drivers, p, "left",
                flexion=contact_sol["flex"], abduction=contact_sol["abd"],
                horizontal=contact_sol["horiz"], rotation=contact_sol["rot"],
                elbow=contact_sol["elbow"], supination=contact_sol["sup"],
                wrist_flex=contact_sol["wrist_flex"],
            )
            apply_dof_deg(arm, joint_map, p, "spine_03", "flexion", 3.0)
            apply_dof_deg(arm, joint_map, p, "head", "flexion", 4.0)

        stats = apply_drivers_ease_and_keeps(arm, meta_joints, drivers, p)
        return p, stats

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
    ensure_review_camera(scene)

    metrics = {}
    driver_stats = None
    for frame, pose_name in poses:
        scene.frame_set(frame)
        reset_pose(arm)
        pose_dict, stats = build_pose(pose_name)
        if frame == 15:
            driver_stats = stats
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
        p_r = arm.matrix_world @ arm.pose.bones["middle_01_r"].head
        p_l = arm.matrix_world @ arm.pose.bones["middle_01_l"].head

        tips_crossed = any(
            (arm.matrix_world @ arm.pose.bones[f"{f}_03_r"].tail).x > 0.0
            or (arm.matrix_world @ arm.pose.bones[f"{f}_03_l"].tail).x < 0.0
            for f in ("thumb", "index", "middle", "ring", "little")
        )
        min_mid_clear = min(
            min(abs((arm.matrix_world @ arm.pose.bones[f"{f}_03_r"].tail).x),
                abs((arm.matrix_world @ arm.pose.bones[f"{f}_03_l"].tail).x)) * 1000.0
            for f in ("thumb", "index", "middle", "ring", "little")
        )

        metrics[pose_name] = {
            "frame": frame,
            "thumb_to_index_tip_mm_r": dist_mm(t_r, i_r),
            "index_to_middle_tip_mm_r": dist_mm(i_r, m_r),
            "thumb_to_little_tip_mm_r": dist_mm(t_r, l_r),
            "wrist_gap_mm": dist_mm(h_r, h_l),
            "palm_gap_mm": dist_mm(p_r, p_l),
            "tips_crossed_midline": tips_crossed,
            "min_fingertip_midline_clear_mm": round(min_mid_clear, 1),
            "hand_r_world_m": [round(float(x), 4) for x in h_r],
            "hand_l_world_m": [round(float(x), 4) for x in h_l],
        }

    scene.frame_set(105)
    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    report = {
        "source_blend": str(RIG_BLEND),
        "output_blend": str(OUT_BLEND),
        "action_name": action.name,
        "blender_version": bpy.app.version_string,
        "driver_stats": driver_stats,
        "two_hand_contact_solution": contact_sol,
        "poses": metrics,
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        ERROR_LOG.write_text(traceback.format_exc(), encoding="utf-8")
        raise