import json
import sys
import traceback
from collections import Counter
from pathlib import Path

import bpy

REPO = Path(r"C:\Users\karth\Projects\signbridge-ai")
DEFAULT_GLB = REPO / r"signbridge-avatar\assets\source\human-muscle-rig\female-1.2.0\human-muscle-rig-female-1.2.0\human-muscle-rig.female.glb"
DEFAULT_JSON = REPO / r"signbridge-avatar\tests\anatomy_audit.json"
DEFAULT_BLEND = REPO / r"signbridge-avatar\blender\signbridge_m1_raw.blend"
ERROR_LOG = REPO / r"signbridge-avatar\tests\m1_audit_error.log"


def parse_args():
    argv = sys.argv
    if "--" in argv:
        args = argv[argv.index("--") + 1:]
        if len(args) >= 2:
            glb_path = Path(args[0]).resolve()
            out_json = Path(args[1]).resolve()
            out_blend = Path(args[2]).resolve() if len(args) >= 3 else None
            return glb_path, out_json, out_blend
    return DEFAULT_GLB, DEFAULT_JSON, DEFAULT_BLEND


def classify_mesh(name, collection_names):
    combined = (name + " " + " ".join(collection_names)).lower()
    if any(k in combined for k in ("skin", "epiderm", "body_surface", "cover_skin")):
        return "skin"
    if any(k in combined for k in ("fat", "subcut", "adipose")):
        return "fat"
    if any(k in combined for k in ("tendon", "fascia", "ligament", "aponeuro", "retinac", "cartilage", "capsule", "connective")):
        return "connective"
    if any(k in combined for k in ("eye", "iris", "pupil", "cornea", "sclera", "teeth", "tooth", "tongue", "lash", "brow", "hair", "ear")):
        return "face_feature"
    if any(k in combined for k in ("shirt", "pant", "jean", "cloth", "shoe", "outfit", "garment", "dress")):
        return "clothing"
    if any(k in combined for k in ("bone", "vertebra", "rib", "skull", "cranium", "mandible", "femur", "tibia", "fibula", "humerus", "radius", "ulna", "scapula", "clavicle", "pelvis", "ilium", "ischium", "pubis", "sacrum", "coccyx", "sternum", "patella", "carpal", "metacarpal", "phalanx", "tarsal", "metatarsal", "hyoid", "os_")):
        return "bone"
    if any(k in combined for k in ("muscle", "bicep", "tricep", "deltoid", "pectoral", "glute", "quadricep", "hamstring", "gastroc", "soleus", "rectus", "oblique", "trapez", "latiss", "serratus", "flexor", "extensor", "adductor", "abductor", "iliopsoas", "sartorius", "gracilis", "tensor", "masseter", "sternocleido", "erector", "spinae", "multifidus", "rhomboid", "infraspin", "supraspin", "teres", "pronator", "supinator", "lumbrical", "interosse", "thenar", "hypothenar", "diaphragm", "mammary", "gland")):
        return "muscle"
    return "unclassified"


def main():
    glb_path, out_json, out_blend = parse_args()
    if not glb_path.exists():
        raise FileNotFoundError(f"GLB not found: {glb_path}")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))

    meshes = []
    armatures = []
    category_counts = Counter()
    total_verts = 0
    total_tris = 0
    shape_keys_found = {}

    for obj in sorted(bpy.data.objects, key=lambda o: o.name):
        if obj.type == "MESH":
            mesh = obj.data
            verts = len(mesh.vertices)
            mesh.calc_loop_triangles()
            tris = len(mesh.loop_triangles)
            total_verts += verts
            total_tris += tris

            cols = [c.name for c in obj.users_collection]
            cat = classify_mesh(obj.name, cols)
            category_counts[cat] += 1

            sk_names = []
            if mesh.shape_keys and mesh.shape_keys.key_blocks:
                sk_names = [kb.name for kb in mesh.shape_keys.key_blocks]
                shape_keys_found[obj.name] = sk_names

            meshes.append({
                "name": obj.name,
                "category_guess": cat,
                "collections": cols,
                "vertices": verts,
                "triangles": tris,
                "material_slots": [s.material.name for s in obj.material_slots if s.material],
                "shape_key_count": len(sk_names),
                "vertex_group_count": len(obj.vertex_groups),
                "parent": obj.parent.name if obj.parent else None,
            })
        elif obj.type == "ARMATURE":
            bones = [
                {
                    "name": b.name,
                    "parent": b.parent.name if b.parent else None,
                    "use_deform": bool(b.use_deform),
                    "length": round(float(b.length), 5),
                }
                for b in obj.data.bones
            ]
            armatures.append({
                "name": obj.name,
                "bone_count": len(bones),
                "deform_bone_count": sum(1 for b in bones if b["use_deform"]),
                "bones": bones,
            })

    all_bone_names = [b["name"] for a in armatures for b in a["bones"]]
    finger_kw = ("thumb", "index", "middle", "ring", "pinky", "little", "pollex", "pollic", "digit", "phal", "metacarp", "carp", "cmc", "mcp", "pip", "dip")
    arm_kw = ("shoulder", "clavic", "scapul", "upper_arm", "humer", "elbow", "forearm", "radi", "uln", "wrist", "hand", "twist", "acromio", "glenohum")
    face_kw = ("head", "neck", "cervic", "crani", "jaw", "mandib", "eye", "ocul", "brow", "lid", "lip", "mouth", "cheek", "face")

    materials_info = [{"name": m.name, "use_nodes": bool(m.use_nodes)} for m in sorted(bpy.data.materials, key=lambda m: m.name)]
    images_info = [{"name": i.name, "size": list(i.size), "packed": i.packed_file is not None} for i in sorted(bpy.data.images, key=lambda i: i.name)]
    actions = [{"name": a.name, "frame_range": [round(float(a.frame_range[0]), 2), round(float(a.frame_range[1]), 2)]} for a in sorted(bpy.data.actions, key=lambda a: a.name)]

    report = {
        "source_glb": str(glb_path),
        "source_size_mb": round(glb_path.stat().st_size / (1024 * 1024), 2),
        "blender_version": bpy.app.version_string,
        "summary": {
            "total_mesh_objects": len(meshes),
            "total_armatures": len(armatures),
            "total_bones": len(all_bone_names),
            "total_deform_bones": sum(a["deform_bone_count"] for a in armatures),
            "total_vertices": total_verts,
            "total_triangles": total_tris,
            "total_materials": len(materials_info),
            "total_images": len(images_info),
            "total_actions": len(actions),
            "meshes_with_shape_keys": len(shape_keys_found),
            "category_guess_counts": dict(category_counts),
        },
        "signing_readiness_checks": {
            "finger_related_bones_count": sum(1 for n in all_bone_names if any(k in n.lower() for k in finger_kw)),
            "finger_related_bones": [n for n in all_bone_names if any(k in n.lower() for k in finger_kw)],
            "arm_shoulder_wrist_bones": [n for n in all_bone_names if any(k in n.lower() for k in arm_kw)],
            "head_neck_face_bones": [n for n in all_bone_names if any(k in n.lower() for k in face_kw)],
            "shape_keys_by_mesh": shape_keys_found,
        },
        "note_on_206_bones": "Category guesses are heuristic name checks; inspect meshes and armatures directly before reporting any anatomical bone count vs. 206.",
        "actions": actions,
        "materials": materials_info,
        "images": images_info,
        "armatures": armatures,
        "meshes": meshes,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote audit JSON: {out_json}")
    print(json.dumps(report["summary"], indent=2))

    if out_blend is not None:
        out_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
        print(f"Saved Blender scene: {out_blend}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        ERROR_LOG.parent.mkdir(parents=True, exist_ok=True)
        ERROR_LOG.write_text(traceback.format_exc(), encoding="utf-8")
        raise