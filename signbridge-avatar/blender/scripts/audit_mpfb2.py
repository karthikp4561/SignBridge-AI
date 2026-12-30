"""M5A audit script for signbridge_mpfb2_outer.blend (final locked M5A baseline).

Writes a JSON report to signbridge-avatar/tests/m5a_mpfb2_audit.json.
Can be run inside Blender's Python MCP/Scripting tab or headlessly:
    blender --background signbridge_mpfb2_outer.blend --python audit_mpfb2.py
"""
import json
import os
import bpy


DEFAULT_REPORT_PATH = r"C:\Users\karth\Projects\signbridge-ai\signbridge-avatar\tests\m5a_mpfb2_audit.json"

MPFB_USER_DATA = r"C:\Users\karth\AppData\Roaming\Blender Foundation\Blender\4.5\extensions\.user\blender_org\mpfb\data"

SELECTED_CC0_ASSETS = {
    "skin": f"{MPFB_USER_DATA}\\skins\\cutoff3d_indian_female_skin\\cutoff3d_indian_female_skin.mhmat (skins01)",
    "eyes_mesh": f"{MPFB_USER_DATA}\\eyes\\high-poly\\high-poly.mhclo (makehuman_system_assets)",
    "eyes_material": f"{MPFB_USER_DATA}\\eyes\\materials\\brown.mhmat (makehuman_system_assets)",
    "eyebrows": f"{MPFB_USER_DATA}\\eyebrows\\eyebrow001\\eyebrow001.mhclo (makehuman_system_assets, BrowHairTint MULTIPLY [0.26, 0.17, 0.12, 1.0])",
    "eyelashes": f"{MPFB_USER_DATA}\\eyelashes\\eyelashes01\\eyelashes01.mhclo (makehuman_system_assets)",
    "hair": f"{MPFB_USER_DATA}\\hair\\rehmanpolanski_hair_bun_brown\\rehmanpolanski_hair_bun_brown.mhclo (hair01)",
    "top": f"{MPFB_USER_DATA}\\clothes\\toigo_basic_tucked_t-shirt\\toigo_basic_tucked_t-shirt.mhclo (shirts01, tinted deep teal-slate + 4.5mm normal offset)",
    "pants": f"{MPFB_USER_DATA}\\clothes\\toigo_wool_pants\\toigo_wool_pants.mhclo (pants01)",
    "shoes": f"{MPFB_USER_DATA}\\clothes\\shoes02\\shoes02.mhclo (makehuman_system_assets)",
    "faceunits": f"{MPFB_USER_DATA}\\targets\\faceunits\\*.target (faceunits01, 52 units)",
}

PRIOR_MINDFRONT_TOTALS = {
    "eyebrows_asset": "eyebrows01/mindfront_eyebrows_01 (9,468 verts, 14,202 tris)",
    "eyelashes_asset": "eyelashes01/mindfront_eyelashes_01 (11,088 verts, 16,632 tris)",
    "raw_vertices": 47659,
    "raw_triangles": 82716,
    "evaluated_vertices": 39635,
    "evaluated_triangles": 67972,
}


def mesh_world_bounds_and_tris(obj, depsgraph):
    ev = obj.evaluated_get(depsgraph)
    mesh = ev.to_mesh()
    mw = obj.matrix_world
    xs, ys, zs = [], [], []
    for v in mesh.vertices:
        p = mw @ v.co
        xs.append(p.x)
        ys.append(p.y)
        zs.append(p.z)
    tris = sum(max(0, len(poly.vertices) - 2) for poly in mesh.polygons)
    verts = len(mesh.vertices)
    polys = len(mesh.polygons)
    raw_verts = len(obj.data.vertices)
    raw_tris = sum(max(0, len(poly.vertices) - 2) for poly in obj.data.polygons)
    ev.to_mesh_clear()
    return {
        "evaluated_vertices": verts,
        "evaluated_polygons": polys,
        "evaluated_triangles": tris,
        "raw_vertices": raw_verts,
        "raw_triangles": raw_tris,
        "bounds_world": {
            "x_min": round(min(xs), 4),
            "x_max": round(max(xs), 4),
            "y_min": round(min(ys), 4),
            "y_max": round(max(ys), 4),
            "z_min": round(min(zs), 4),
            "z_max": round(max(zs), 4),
            "height_m": round(max(zs) - min(zs), 4),
        },
    }


def run_audit(report_path=DEFAULT_REPORT_PATH):
    deps = bpy.context.evaluated_depsgraph_get()
    objects_info = []
    armatures = []
    meshes_report = []

    all_xmin, all_xmax = float("inf"), float("-inf")
    all_ymin, all_ymax = float("inf"), float("-inf")
    all_zmin, all_zmax = float("inf"), float("-inf")
    total_eval_verts = 0
    total_eval_tris = 0
    total_raw_verts = 0
    total_raw_tris = 0

    for obj in sorted(bpy.context.scene.objects, key=lambda o: (o.type, o.name)):
        entry = {
            "name": obj.name,
            "type": obj.type,
            "parent": obj.parent.name if obj.parent else None,
            "scale": [round(float(c), 4) for c in obj.scale],
            "location": [round(float(c), 4) for c in obj.location],
        }
        objects_info.append(entry)

        if obj.type == "ARMATURE":
            armatures.append(obj.name)
        elif obj.type == "MESH":
            stats = mesh_world_bounds_and_tris(obj, deps)
            b = stats["bounds_world"]
            all_xmin = min(all_xmin, b["x_min"])
            all_xmax = max(all_xmax, b["x_max"])
            all_ymin = min(all_ymin, b["y_min"])
            all_ymax = max(all_ymax, b["y_max"])
            all_zmin = min(all_zmin, b["z_min"])
            all_zmax = max(all_zmax, b["z_max"])
            total_eval_verts += stats["evaluated_vertices"]
            total_eval_tris += stats["evaluated_triangles"]
            total_raw_verts += stats["raw_vertices"]
            total_raw_tris += stats["raw_triangles"]

            materials = [slot.material.name if slot.material else None for slot in obj.material_slots]
            sk_info = None
            if obj.data.shape_keys and obj.data.shape_keys.key_blocks:
                kbs = obj.data.shape_keys.key_blocks
                non_basis = [kb for kb in kbs if kb.name != "Basis"]
                non_zero = [
                    {"name": kb.name, "value": float(kb.value)}
                    for kb in non_basis
                    if abs(kb.value) > 1e-6
                ]
                sk_info = {
                    "total_keys": len(kbs),
                    "has_basis": any(kb.name == "Basis" for kb in kbs),
                    "non_basis_count": len(non_basis),
                    "non_zero_non_basis": non_zero,
                    "all_non_basis_zero": len(non_zero) == 0,
                    "sample_names": [kb.name for kb in non_basis[:5]],
                    "all_names": [kb.name for kb in non_basis],
                }

            meshes_report.append({
                "name": obj.name,
                "materials": materials,
                "modifiers": [
                    {
                        "name": m.name,
                        "type": m.type,
                        "vertex_group": getattr(m, "vertex_group", None),
                        "show_viewport": m.show_viewport,
                        "show_render": m.show_render,
                    }
                    for m in obj.modifiers
                ],
                "shape_keys": sk_info,
                **stats,
            })

    body_entry = next((m for m in meshes_report if m["name"] == "MPFB2_Outer_Body"), None)
    body_height_m = round(body_entry["bounds_world"]["z_max"] - all_zmin, 4) if body_entry else None
    teeth_meshes = [m["name"] for m in meshes_report if "teeth" in m["name"].lower() or "tooth" in m["name"].lower()]
    tongue_meshes = [m["name"] for m in meshes_report if "tongue" in m["name"].lower()]

    packed_images = [
        {"name": img.name, "size": list(img.size), "packed": bool(img.packed_file)}
        for img in sorted(bpy.data.images, key=lambda x: x.name)
        if img.source == "FILE"
    ]

    comparison = {
        "prior_mindfront": PRIOR_MINDFRONT_TOTALS,
        "raw_vertices_delta": total_raw_verts - PRIOR_MINDFRONT_TOTALS["raw_vertices"],
        "raw_vertices_pct_change": round(
            (total_raw_verts - PRIOR_MINDFRONT_TOTALS["raw_vertices"])
            / PRIOR_MINDFRONT_TOTALS["raw_vertices"]
            * 100.0,
            2,
        ),
        "raw_triangles_delta": total_raw_tris - PRIOR_MINDFRONT_TOTALS["raw_triangles"],
        "raw_triangles_pct_change": round(
            (total_raw_tris - PRIOR_MINDFRONT_TOTALS["raw_triangles"])
            / PRIOR_MINDFRONT_TOTALS["raw_triangles"]
            * 100.0,
            2,
        ),
        "evaluated_vertices_delta": total_eval_verts - PRIOR_MINDFRONT_TOTALS["evaluated_vertices"],
        "evaluated_vertices_pct_change": round(
            (total_eval_verts - PRIOR_MINDFRONT_TOTALS["evaluated_vertices"])
            / PRIOR_MINDFRONT_TOTALS["evaluated_vertices"]
            * 100.0,
            2,
        ),
        "evaluated_triangles_delta": total_eval_tris - PRIOR_MINDFRONT_TOTALS["evaluated_triangles"],
        "evaluated_triangles_pct_change": round(
            (total_eval_tris - PRIOR_MINDFRONT_TOTALS["evaluated_triangles"])
            / PRIOR_MINDFRONT_TOTALS["evaluated_triangles"]
            * 100.0,
            2,
        ),
    }

    report = {
        "milestone": "M5A (Locked)",
        "blend_file": bpy.data.filepath,
        "blender_version": bpy.app.version_string,
        "current_frame": bpy.context.scene.frame_current,
        "actions_count": len(bpy.data.actions),
        "actions": [a.name for a in bpy.data.actions],
        "armature_count": len(armatures),
        "armatures": armatures,
        "teeth_meshes": teeth_meshes,
        "tongue_meshes": tongue_meshes,
        "objects": objects_info,
        "meshes": meshes_report,
        "totals": {
            "mesh_count": len(meshes_report),
            "evaluated_vertices": total_eval_verts,
            "evaluated_triangles": total_eval_tris,
            "raw_vertices": total_raw_verts,
            "raw_triangles": total_raw_tris,
        },
        "comparison_vs_mindfront": comparison,
        "overall_bounds_world": {
            "x_min": round(all_xmin, 4),
            "x_max": round(all_xmax, 4),
            "y_min": round(all_ymin, 4),
            "y_max": round(all_ymax, 4),
            "z_min": round(all_zmin, 4),
            "z_max": round(all_zmax, 4),
            "total_height_incl_hair_m": round(all_zmax - all_zmin, 4),
            "body_crown_to_ground_m": body_height_m,
            "facing_direction": "-Y",
            "centered_on_x": abs((all_xmin + all_xmax) * 0.5) < 0.01,
            "feet_at_z0": abs(all_zmin) < 0.005,
        },
        "selected_cc0_assets": SELECTED_CC0_ASSETS,
        "textures": packed_images,
        "notes": [
            "Teeth and tongue meshes are NOT present (not added in M5A).",
            "Eyebrows and eyelashes swapped from mindfront_eyebrows_01/mindfront_eyelashes_01 to CC0 eyebrow001/eyelashes01 from makehuman_system_assets, reducing evaluated vertices by 50.9% and raw vertices by 42.3%.",
            "MPFB2_Outer_Eyebrows material uses a subtle dark-brown MULTIPLY tint [0.26, 0.17, 0.12, 1.0] to match hair/eyelash tone and remain readable at web-viewer distance.",
            "MPFB2_Outer_Top uses toigo_basic_tucked_t-shirt tinted deep teal-slate via MULTIPLY with a 4.5 mm outward normal offset applied to eliminate tiny chest/shoulder skin poke-through.",
        ],
    }

    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Audit report saved to {report_path}")
    return report


if __name__ == "__main__":
    run_audit()
