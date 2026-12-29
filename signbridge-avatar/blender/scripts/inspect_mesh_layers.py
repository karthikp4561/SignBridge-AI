import json
from collections import Counter
from pathlib import Path
import bpy

blend_path = Path(r"C:\Users\karth\Projects\signbridge-ai\signbridge-avatar\blender\signbridge_m1_raw.blend")
out_path = Path(r"C:\Users\karth\Projects\signbridge-ai\signbridge-avatar\tests\m1_mesh_layers.json")

bpy.ops.wm.open_mainfile(filepath=str(blend_path))
report = {}
for obj in bpy.data.objects:
    if obj.type != "MESH":
        continue
    mesh = obj.data
    mat_polys = Counter()
    for p in mesh.polygons:
        if p.material_index < len(obj.material_slots) and obj.material_slots[p.material_index].material:
            name = obj.material_slots[p.material_index].material.name
        else:
            name = "NONE"
        mat_polys[name] += 1
    report[obj.name] = {
        "vertices": len(mesh.vertices),
        "polygons": len(mesh.polygons),
        "polygons_by_material": dict(mat_polys),
        "uv_layers": [uv.name for uv in mesh.uv_layers],
        "color_attributes": [ca.name for ca in mesh.color_attributes],
        "attributes": [a.name for a in mesh.attributes],
        "vertex_groups_count": len(obj.vertex_groups),
        "dimensions_m": [round(float(x), 4) for x in obj.dimensions],
    }

out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")