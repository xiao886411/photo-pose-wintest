# -*- coding: utf-8 -*-
"""后台：打开烘焙好的 .blend，Workbench 渲染红人每一帧（小图），用来和原视频并排对比。
blender -b <baked.blend> --python tl_render.py -- <out_dir> <f0> <f1> <view: back|front>"""
import bpy, os, sys, math, json, traceback
from mathutils import Vector
a = sys.argv[sys.argv.index('--') + 1:]
OUT, F0, F1, VIEW = a[0], int(a[1]), int(a[2]), a[3]
R = {}
try:
    sc = bpy.context.scene
    ob = bpy.data.objects['红人骨骼控制器']
    # 只显示红人（骨架带的网格）
    keep = {ob} | {c for c in bpy.data.objects if c.parent == ob or any(m.type == 'ARMATURE' and m.object == ob for m in getattr(c, 'modifiers', []))}
    for o in sc.objects:
        if o.type == 'MESH':
            o.hide_render = o not in keep
    sc.frame_set(F0)
    pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    meshes = [o for o in keep if o.type == 'MESH']
    if meshes:
        pts = [m.matrix_world @ Vector(c) for m in meshes for c in m.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    ctr = (lo + hi) / 2; h = hi.z - lo.z
    # 角色朝向：骨架的 -Y（多数骨架朝 -Y）
    fwd = (ob.matrix_world.to_3x3() @ Vector((0, -1, 0))).normalized()
    d = fwd if VIEW == 'back' else -fwd      # 实测：这个骨架 +Y 朝后
    cam_d = bpy.data.cameras.new('cmp'); cam = bpy.data.objects.new('cmp', cam_d); sc.collection.objects.link(cam)
    cam_d.lens = 50
    dist = h * 2.6
    cam.location = ctr + d * dist + Vector((0, 0, h * 0.35))
    look = (ctr - cam.location).normalized()
    cam.rotation_euler = look.to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam
    sc.render.engine = 'BLENDER_WORKBENCH'
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 480, 540, 100
    sc.render.image_settings.file_format = 'PNG'
    os.makedirs(os.path.join(OUT, 'render'), exist_ok=True)
    n = 0
    for f in range(F0, F1 + 1):
        sc.frame_set(f)
        sc.render.filepath = os.path.join(OUT, 'render', 'r%04d.png' % f)
        bpy.ops.render.render(write_still=True)
        n += 1
    R['frames'] = n; R['ok'] = True
except Exception:
    R['error'] = traceback.format_exc()
json.dump(R, open(os.path.join(OUT, 'render_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
