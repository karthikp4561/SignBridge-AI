import json
import traceback
from pathlib import Path
import bpy

REPO = Path(r"C:\Users\karth\Projects\signbridge-ai")
RAW_BLEND = REPO / r"signbridge-avatar\blender\signbridge_m1_raw.blend"
OUT_BLEND = REPO / r"signbridge-avatar\blender\signbridge_anatomy.blend"
OUT_REPORT = REPO / r"signbridge-avatar\tests\m2_layers_report.json"
ERROR_LOG = REPO / r"signbridge-avatar\tests\m2_error.log"

# (collection_name, object_name, default_visible)
LAYER_MAP = {
    "shell": ("AVATAR_SKIN", "HMR_Shell_Head", True),
    "muscles": ("ANATOMY_MUSCLES", "HMR_Muscles", False),
    "bones": ("ANATOMY_BONES", "HMR_Bones", False),
    "connective": ("ANATOMY_CONNECTIVE", "HMR_Connective", False),
}

EMPTY_COLLECTIONS = ["ANATOMY_FAT", "AVATAR_FACE"]


def get_or_create_collection(name, parent):
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        parent.children.link(col)
    return col


def link_exclusively(obj, target_col):
    for col in list(obj.users_collection):
        col.objects.unlink(obj)
    target_col.objects.link(obj)


def set_collection_visibility(col, visible):
    col.hide_viewport = not visible
    col.hide_render = not visible
    for obj in col.objects:
        obj.hide_set(not visible)
        obj.hide_render = not visible


def main():
    if not RAW_BLEND.exists():
        raise FileNotFoundError(f"Missing M1 blend file: {RAW_BLEND}")

    bpy.ops.wm.open_mainfile(filepath=str(RAW_BLEND))
    scene = bpy.context.scene
    root_col = scene.collection

    removed = []
    ico = bpy.data.objects.get("Icosphere")
    if ico is not None and ico.type == "MESH" and len(ico.vertex_groups) == 0:
        bpy.data.objects.remove(ico, do_unlink=True)
        removed.append("Icosphere")

    body = bpy.data.objects.get("human-muscle-rig.female")
    if body is None or body.type != "MESH":
        raise RuntimeError("Expected mesh object 'human-muscle-rig.female' not found.")

    armature = body.parent if (body.parent and body.parent.type == "ARMATURE") else None
    if armature is None:
        armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
        armature = armatures[0] if armatures else None

    rig_col = get_or_create_collection("AVATAR_RIG", root_col)
    if armature is not None:
        link_exclusively(armature, rig_col)

    created_cols = {}
    for _, (col_name, _, _) in LAYER_MAP.items():
        created_cols[col_name] = get_or_create_collection(col_name, root_col)
    for col_name in EMPTY_COLLECTIONS:
        created_cols[col_name] = get_or_create_collection(col_name, root_col)

    bpy.ops.object.select_all(action="DESELECT")
    slot_names = [
        (s.material.name if s.material else f"slot_{i}")
        for i, s in enumerate(body.material_slots)
    ]

    bpy.context.view_layer.objects.active = body
    body.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.separate(type="MATERIAL")
    bpy.ops.object.mode_set(mode="OBJECT")

    separated_objs = [o for o in bpy.context.selected_objects if o.type == "MESH"]
    layer_summary = {}

    for obj in separated_objs:
        mat_name = "unmapped"
        keep_mat = None
        if obj.data.polygons:
            m_idx = obj.data.polygons[0].material_index
            if 0 <= m_idx < len(obj.material_slots) and obj.material_slots[m_idx].material:
                keep_mat = obj.material_slots[m_idx].material
                mat_name = keep_mat.name.lower()

        if mat_name in LAYER_MAP:
            col_name, new_name, default_vis = LAYER_MAP[mat_name]
            obj.name = new_name
            obj.data.name = f"{new_name}_Mesh"
            link_exclusively(obj, created_cols[col_name])
        else:
            col_name = "AVATAR_UNMAPPED"
            default_vis = False
            col = get_or_create_collection(col_name, root_col)
            link_exclusively(obj, col)

        if keep_mat is not None and len(obj.material_slots) > 1:
            obj.data.materials.clear()
            obj.data.materials.append(keep_mat)
            if obj.data.polygons:
                obj.data.polygons.foreach_set("material_index", [0] * len(obj.data.polygons))

        obj.data.calc_loop_triangles()
        arm_mods = [m.object.name for m in obj.modifiers if m.type == "ARMATURE" and m.object]
        layer_summary[obj.name] = {
            "material": mat_name,
            "collection": col_name,
            "default_visible": default_vis,
            "vertices": len(obj.data.vertices),
            "triangles": len(obj.data.loop_triangles),
            "vertex_groups": len(obj.vertex_groups),
            "uv_layers": [u.name for u in obj.data.uv_layers],
            "armature_modifiers": arm_mods,
            "parent": obj.parent.name if obj.parent else None,
        }

    for _, (col_name, _, default_vis) in LAYER_MAP.items():
        set_collection_visibility(created_cols[col_name], default_vis)
    for col_name in EMPTY_COLLECTIONS:
        set_collection_visibility(created_cols[col_name], col_name == "AVATAR_FACE")

    OUT_BLEND.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))

    report = {
        "source_blend": str(RAW_BLEND),
        "output_blend": str(OUT_BLEND),
        "blender_version": bpy.app.version_string,
        "removed_helpers": removed,
        "original_material_slots": slot_names,
        "armature_name": armature.name if armature else None,
        "armature_bone_count": len(armature.data.bones) if armature else 0,
        "empty_placeholder_collections": EMPTY_COLLECTIONS,
        "layers": layer_summary,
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