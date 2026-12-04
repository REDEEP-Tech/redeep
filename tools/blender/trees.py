# Stylised trees for the Liberty Verde map style, built procedurally in Blender (no textures: colour and soft
# shading are baked into vertex colours, so thousands of instances stay cheap in deck.gl).
#   "C:\Program Files\Blender Foundation\Blender 5.2\blender.exe" -b --factory-startup --python tools/blender/trees.py
# Writes:
#   assets/trees/<name>.glb      one model per species (open in Blender to look at them)
#   assets/trees/trees.json      all species for the map: triangles with positions, normals, colours (metres, z up)
#   tools/blender/trees_preview.png   the five species side by side
import bpy, bmesh, json, math, os, random
from mathutils import Vector, Matrix, noise

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "assets", "trees")
os.makedirs(OUT, exist_ok=True)

def hsv(h, s, v):
    import colorsys
    return Vector(colorsys.hsv_to_rgb(h, s, v))

# Species: crown clusters (x, y, z, radius, vertical squash), trunk height/radius, base colour of the foliage.
SPECIES = {
    "latifoglia": dict(seed=3, trunk=(2.4, 0.22), branches=3, colour=hsv(0.22, 0.48, 0.55),
                       clusters=[(0, 0, 4.7, 2.0, 0.9), (1.25, 0.4, 4.1, 1.35, 0.85), (-1.15, -0.5, 4.2, 1.4, 0.85),
                                 (0.2, -1.2, 4.0, 1.25, 0.85), (-0.3, 1.1, 4.4, 1.3, 0.85), (0.3, 0.1, 5.9, 1.3, 0.8)]),
    "alta": dict(seed=7, trunk=(2.8, 0.2), branches=2, colour=hsv(0.24, 0.5, 0.5),
                 clusters=[(0, 0, 4.4, 1.45, 1.0), (0.5, 0.3, 5.8, 1.3, 1.0), (-0.45, -0.3, 6.9, 1.1, 1.0),
                           (0.6, -0.6, 3.6, 1.05, 0.9), (-0.7, 0.6, 3.9, 1.05, 0.9), (0.1, 0.1, 8.0, 0.8, 1.0)]),
    "pino": dict(seed=11, trunk=(5.4, 0.24), branches=4, colour=hsv(0.27, 0.45, 0.42),
                 clusters=[(0, 0, 6.4, 2.3, 0.42), (1.6, 0.5, 6.0, 1.5, 0.45), (-1.5, -0.6, 6.1, 1.6, 0.45),
                           (0.4, -1.6, 6.0, 1.4, 0.45), (-0.5, 1.5, 6.2, 1.5, 0.45)]),
    "conifera": dict(seed=13, trunk=(1.2, 0.2), branches=0, colour=hsv(0.33, 0.45, 0.36), cone=True,
                     clusters=[(0, 0, 1.6, 2.0, 0.55), (0, 0, 3.0, 1.65, 0.55), (0, 0, 4.3, 1.3, 0.55),
                               (0, 0, 5.5, 0.95, 0.55), (0, 0, 6.5, 0.6, 0.6)]),
    "alberello": dict(seed=17, trunk=(1.5, 0.13), branches=0, colour=hsv(0.2, 0.5, 0.6),
                      clusters=[(0, 0, 2.7, 1.15, 0.9), (0.65, 0.25, 2.35, 0.8, 0.85), (-0.6, -0.3, 2.45, 0.8, 0.85),
                                (0.1, 0.05, 3.4, 0.75, 0.85)]),
}
TRUNK = hsv(0.08, 0.45, 0.32)

def build(name, sp):
    rnd = random.Random(sp["seed"])
    bm = bmesh.new()
    lay = bm.verts.layers.float_color.new("Col")  # colour stored on the vertices (python refs die when bmesh grows)
    def setc(v, c): v[lay] = (min(1, c.x), min(1, c.y), min(1, c.z), 1.0)
    th, tr = sp["trunk"]
    top = max(c[2] + c[3] * c[4] for c in sp["clusters"])
    bottom = min(c[2] - c[3] * c[4] for c in sp["clusters"])
    # trunk: hexagonal, tapering, a little lean
    ret = bmesh.ops.create_cone(bm, cap_ends=False, segments=6, radius1=tr, radius2=tr * 0.65, depth=th,
                                matrix=Matrix.Translation((0, 0, th / 2)))
    for v in ret["verts"]:
        setc(v, TRUNK * (0.7 + 0.3 * v.co.z / th))
    # branches from the trunk top towards the side clusters
    for c in sp["clusters"][1:1 + sp["branches"]]:
        a = Vector((0, 0, th * 0.9)); b = Vector((c[0] * 0.7, c[1] * 0.7, c[2] - c[3] * 0.3))
        d = b - a; L = d.length
        rot = d.to_track_quat('Z', 'Y').to_matrix().to_4x4()
        ret = bmesh.ops.create_cone(bm, cap_ends=False, segments=5, radius1=tr * 0.55, radius2=tr * 0.3, depth=L,
                                    matrix=Matrix.Translation(a + d / 2) @ rot)
        for v in ret["verts"]:
            setc(v, TRUNK * 0.85)
    # crown: lumpy clusters (icosphere, 2 subdivisions, displaced by noise so they read as bunches of leaves)
    for i, (x, y, z, r, sq) in enumerate(sp["clusters"]):
        if sp.get("cone"):
            ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=9, radius1=r, radius2=r * 0.15, depth=r * 1.25,
                                        matrix=Matrix.Translation((x, y, z)))
        else:
            ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=r,
                                             matrix=Matrix.Translation((x, y, z)) @ Matrix.Diagonal((1, 1, sq, 1)))
        off = Vector((rnd.random() * 50, rnd.random() * 50, rnd.random() * 50))
        for v in ret["verts"]:
            n = (v.co - Vector((x, y, z))).normalized()
            d = noise.noise(v.co * 0.9 + off) * 0.2 + noise.noise(v.co * 2.6 + off) * 0.16
            v.co += n * d * r
            h = (v.co.z - bottom) / max(0.01, top - bottom)  # 0 bottom .. 1 top of the crown
            # soft light from above + darker underside/inside (fake ambient occlusion) + leafy grain
            k = 0.58 + 0.42 * h + 0.12 * n.z + noise.noise(v.co * 3.1 + off) * 0.09
            hue_shift = noise.noise(v.co * 0.6 + off * 2) * 0.035
            base = sp["colour"]
            c = hsv(0, 0, 0)
            import colorsys
            hh, ss, vv = colorsys.rgb_to_hsv(*base)
            c = Vector(colorsys.hsv_to_rgb((hh + hue_shift) % 1, ss * (1.05 - 0.15 * h), min(1, vv * k)))
            setc(v, c)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.normal_update()
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    attr = me.color_attributes["Col"]
    me.color_attributes.active_color = attr
    vcols = [Vector(attr.data[i].color[:3]) for i in range(len(me.vertices))]
    for p in me.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj, vcols

def to_srgb(x):
    x = max(0.0, min(1.0, x))
    return 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055

def mesh_json(obj, vcols):
    me = obj.data
    me.calc_loop_triangles() if hasattr(me, "calc_loop_triangles") else None
    pos, nor, colr = [], [], []
    for tri in me.loop_triangles:
        for li, vi in zip(tri.loops, tri.vertices):
            v = me.vertices[vi]
            n = me.corner_normals[li].vector if hasattr(me, "corner_normals") else v.normal
            pos += [round(v.co.x, 3), round(v.co.y, 3), round(v.co.z, 3)]
            nor += [round(n.x, 3), round(n.y, 3), round(n.z, 3)]
            c = vcols[vi]
            # Blender keeps float colours linear and shows them through sRGB: the map wants the shown (sRGB) colour
            colr += [round(to_srgb(c.x), 3), round(to_srgb(c.y), 3), round(to_srgb(c.z), 3)]
    return {"positions": pos, "normals": nor, "colors": colr, "triangles": len(me.loop_triangles)}

def main():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    out = {}
    objs = []
    for name, sp in SPECIES.items():
        obj, vcols = build(name, sp)
        out[name] = mesh_json(obj, vcols)
        objs.append(obj)
        # one GLB per species
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        try:
            bpy.ops.export_scene.gltf(filepath=os.path.join(OUT, name + ".glb"), export_format='GLB', use_selection=True)
        except Exception as e:
            print("GLB export failed", name, e)
        print("TREE", name, out[name]["triangles"], "triangles")
    with open(os.path.join(OUT, "trees.json"), "w") as f:
        json.dump(out, f, separators=(",", ":"))
    # preview: the species in a row, workbench with vertex colours
    for i, o in enumerate(objs):
        o.location = (i * 6.5 - 13, 0, 0)
    scn = bpy.context.scene
    scn.render.engine = 'BLENDER_WORKBENCH'
    scn.display.shading.light = 'STUDIO'
    scn.display.shading.color_type = 'VERTEX'
    scn.display.shading.show_shadows = True
    scn.display.shading.show_cavity = True
    scn.world = scn.world or bpy.data.worlds.new("w")
    scn.render.resolution_x, scn.render.resolution_y = 1600, 600
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scn.collection.objects.link(cam)
    cam.location = (0, -30, 13)
    cam.rotation_euler = (math.radians(70), 0, 0)
    cam.data.lens = 38
    scn.camera = cam
    ground = bpy.data.meshes.new("g")
    ground.from_pydata([(-40, -40, 0), (40, -40, 0), (40, 40, 0), (-40, 40, 0)], [], [(0, 1, 2, 3)])
    gobj = bpy.data.objects.new("ground", ground)
    scn.collection.objects.link(gobj)
    scn.render.filepath = os.path.join(ROOT, "tools", "blender", "trees_preview.png")
    bpy.ops.render.render(write_still=True)
    print("DONE", OUT)

main()
