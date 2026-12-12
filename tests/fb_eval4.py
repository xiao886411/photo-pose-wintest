# -*- coding: utf-8 -*-
"""照片摆姿 前后判定 + 穿模 回归测试（v0.2 和 v0.3 用同一个脚本、同一套测量）。
blender -b --factory-startup --python fb_eval.py -- <插件zip> <输出目录> <模型目录|download> <骨架.blend> <labels.json> <contact.py> <照片目录1>[,<照片目录2>...] [render=1]

只摆红人（不改动的那个）。每张照片测：
  · 每只手（和标了的膝盖）在身体前面还是后面：用 Blender 真算出来的骨骼和网格
      手腕高过躯干顶面（脖子根）→ 和头比；否则和躯干比；膝盖和骨盆比。d>0 = 在前面（单位 = 该部位半厚度）。
  · 穿模：Blender 真算出来的网格，按部位（躯干/骨盆/头/上臂/前臂/大腿/小腿）两两查
      分离轴深度（相对身高）+ BVHTree 三角面相交。部位对和 v0.3 插件里用的同一套（contact.py）。
  · 关节平均误差（和 v0.2 报告同一个指标）。
  · 出图：照片（带识别骨架）| 正面（照片相机方向）| 侧面（从角色左边看）。
"""
import bpy, os, sys, json, time, glob, traceback, importlib.util
import numpy as np
from mathutils import Matrix, Vector

a = sys.argv[sys.argv.index('--') + 1:]
ZIP, OUT, MODELS, RIGBLEND, LABELS, CONTACT_PY, PHOTOS = a[:7]
RENDER = not (len(a) > 7 and a[7] == 'render=0')
os.makedirs(OUT, exist_ok=True)
S = {'blender': bpy.app.version_string, 'platform': sys.platform, 'photos': {}, 'errors': []}
RED = '红人骨骼控制器'
spec = importlib.util.spec_from_file_location('pp_contact', CONTACT_PY)
C = importlib.util.module_from_spec(spec); spec.loader.exec_module(C)
# v0.4 测量：头的朝向参考 = 脸部 2D 点拟合（headpose.py，和 contact.py 同一个目录）
spec = importlib.util.spec_from_file_location('pp_headpose', os.path.join(os.path.dirname(CONTACT_PY), 'headpose.py'))
HP = importlib.util.module_from_spec(spec); spec.loader.exec_module(HP)
SEG = [('ua_l', 'LeftArm', 5, 7), ('fa_l', 'LeftForeArm', 7, 9), ('ua_r', 'RightArm', 6, 8), ('fa_r', 'RightForeArm', 8, 10),
       ('th_l', 'LeftUpLeg', 11, 13), ('sh_l', 'LeftLeg', 13, 15), ('th_r', 'RightUpLeg', 12, 14), ('sh_r', 'RightLeg', 14, 16)]


def limb_angles(rig, real, C2A, det):
    """每节肢体：照片里的 2D 方向 vs 角色（从照片相机方向看）投影的 2D 方向，夹角（度）。照片里很短（<3% 人高）的节不算。"""
    k2 = np.asarray(det['kp2d']); sc = np.asarray(det['score']); Hb = det['bbox'][3] - det['bbox'][1]
    out = {}
    for nm, lg, a, b in SEG:
        if sc[a] < 0.3 or sc[b] < 0.3 or not rig.has(lg):
            continue
        ph = k2[b] - k2[a]
        if np.linalg.norm(ph) < 0.03 * Hb:
            continue
        h, t = real[rig.real(lg)]
        c = C2A.T @ (np.asarray(t) - np.asarray(h)); fg = np.array([c[0], -c[2]])
        if np.linalg.norm(fg) < 1e-9:
            out[nm] = 90.0; continue
        out[nm] = float(np.degrees(np.arccos(np.clip(np.dot(ph, fg) / np.linalg.norm(ph) / np.linalg.norm(fg), -1, 1))))
    return out


def head_error(ob, rig, C2A, det):
    fr = HP.fit(det['kp2d'], det['score'])
    if fr is None or fr['conf'] <= 0.3:
        return None
    f = fr['fwd']; f_ch = np.array([f[0], f[2], -f[1]])
    L, Bk, U = rig.char_frame()
    b = rig.real('Head')
    D = np.array(ob.pose.bones[b].matrix)[:3, :3] @ np.linalg.inv(np.asarray(rig.bones[b]['rest'])[:3, :3])
    fig = C2A.T @ (D @ (-Bk))
    return float(np.degrees(np.arccos(np.clip(np.dot(f_ch, fig) / np.linalg.norm(fig), -1, 1))))


def lowest_world_z(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    lo = None
    for o in deform_meshes(ob):
        oe = o.evaluated_get(dg); me = oe.to_mesh()
        try:
            n = len(me.vertices)
            co = np.zeros(n * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
            M = np.array(oe.matrix_world); z = float((co @ M[:3, :3].T + M[:3, 3])[:, 2].min())
            lo = z if lo is None else min(lo, z)
        finally:
            oe.to_mesh_clear()
    return lo


def save():
    with open(os.path.join(OUT, 'fb_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(S, fh, ensure_ascii=False, indent=1, default=str)


def install(zp):
    if hasattr(bpy.ops, 'extensions') and hasattr(bpy.ops.extensions, 'package_install_files'):
        bpy.ops.extensions.package_install_files(filepath=zp, repo='user_default', enable_on_install=True)
    else:
        bpy.ops.preferences.addon_install(filepath=zp, overwrite=True); bpy.ops.preferences.addon_enable(module='photo_pose')
    for n in list(sys.modules):
        if n.endswith('photo_pose') and hasattr(sys.modules[n], 'register'):
            return n
    raise RuntimeError('addon not loaded')


# ---------------------------------------------------------------- 网格（自带一份，不依赖插件版本）
def deform_meshes(obj):
    return [o for o in bpy.data.objects if o.type == 'MESH' and o.vertex_groups and
            any(m.type == 'ARMATURE' and m.object == obj for m in o.modifiers)]


def mesh_parts(obj):
    Ai = np.linalg.inv(np.array(obj.matrix_world))
    groups = {}; vmap = {}
    for o in deform_meshes(obj):
        M = Ai @ np.array(o.matrix_world)
        names = [g.name for g in o.vertex_groups]
        n = len(o.data.vertices)
        co = np.zeros(n * 3); o.data.vertices.foreach_get('co', co); co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        dom = np.full(n, -1, int)
        for v in o.data.vertices:
            best = 0.0
            for g in v.groups:
                if g.weight > best and names[g.group] in obj.data.bones:
                    best = g.weight; dom[v.index] = g.group
        vmap[o.name] = (dom, names)
        for gi in np.unique(dom[dom >= 0]):
            groups.setdefault(names[gi], []).append(co[dom == gi])
    return {b: np.concatenate(v) for b, v in groups.items()}, vmap


def part_map(rig):
    inv = {v: k for k, v in rig.names.items()}
    out = {}
    for b in rig.bones:
        p = b
        while p is not None and p not in inv:
            p = rig.bones[p]['parent'] if p in rig.bones else None
        if p is None:
            continue
        for part, lgs in C.PARTS.items():
            if inv[p] in lgs:
                out[b] = part
    return out


def evaluated_parts(obj, rig, vmap):
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    Ai = np.linalg.inv(np.array(obj.matrix_world))
    pm = part_map(rig)
    verts = {}; tris = {}
    for o in deform_meshes(obj):
        dom, names = vmap[o.name]
        oe = o.evaluated_get(dg); me = oe.to_mesh()
        try:
            M = Ai @ np.array(oe.matrix_world)
            n = len(me.vertices)
            co = np.zeros(n * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            vp = np.array([pm.get(names[g], '') if g >= 0 else '' for g in dom], dtype=object)
            for p in set(vp) - {''}:
                verts.setdefault(p, []).append(co[vp == p])
            me.calc_loop_triangles()
            for t in me.loop_triangles:
                ps = {vp[i] for i in t.vertices}
                if len(ps) == 1 and '' not in ps:
                    tris.setdefault(ps.pop(), []).append([tuple(co[i]) for i in t.vertices])
        finally:
            oe.to_mesh_clear()
    verts = {p: np.concatenate(v) for p, v in verts.items()}
    bvh = {}
    for p, tl in tris.items():
        flat = [v for t in tl for v in t]
        bvh[p] = BVHTree.FromPolygons(flat, [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(tl))])
    return verts, bvh


def trim(V, part, rig, t, obj):
    if t <= 0 or part not in C.PRIMARY or not rig.has(C.PRIMARY[part]):
        return V
    pb = obj.pose.bones[rig.real(C.PRIMARY[part])]
    h, tl = np.array(pb.head), np.array(pb.tail)
    ax = tl - h; L = np.linalg.norm(ax); ax = ax / L
    s = (V - h) @ ax
    return V + np.maximum(0, t * L - s)[:, None] * ax[None]


def overlaps(obj, rig, CT, vmap):
    verts, bvh = evaluated_parts(obj, rig, vmap)
    H = CT.height
    out = dict(n=0, max_depth=0.0, pairs=[], bvh_pairs=[], min_gap=9.0)
    for a_, b_, ta, tb in CT.pairs:
        if a_ not in verts or b_ not in verts:
            continue
        A = trim(verts[a_], a_, rig, ta, obj); B = trim(verts[b_], b_, rig, tb, obj)
        c = A.mean(0) - B.mean(0)
        pa, pb_ = C._pca(A), C._pca(B); cr = C._cross_all(pa, pb_); cr = cr[np.linalg.norm(cr, axis=1) > 1e-6]
        cr = cr / np.linalg.norm(cr, axis=1)[:, None]
        d = C.sat_depth(A, B, [pa, pb_, cr, (c / (np.linalg.norm(c) + 1e-12))[None]])
        # 同时记一份“加上整块（未截）主轴”的深度（v0.4 最终版插件里的算法；旧数字保留以便和 v0.2/v0.3 基线对比）
        pa2, pb2 = C._pca(verts[a_]), C._pca(verts[b_]); cr2 = C._cross_all(pa2, pb2); cr2 = cr2[np.linalg.norm(cr2, axis=1) > 1e-6]
        d2 = min(d, C.sat_depth(A, B, [pa2, pb2, cr2 / np.linalg.norm(cr2, axis=1)[:, None]]))
        if d2 > 0:
            out['n_fixed'] = out.get('n_fixed', 0) + 1; out.setdefault('pairs_fixed', []).append((C.PART_ZH[a_] + '-' + C.PART_ZH[b_], round(d2 / H, 4)))
            out['max_depth_fixed'] = max(out.get('max_depth_fixed', 0.0), d2 / H)
        out['min_gap'] = min(out['min_gap'], -d / H)
        if d > 0:
            out['n'] += 1; out['pairs'].append((C.PART_ZH[a_] + '-' + C.PART_ZH[b_], round(d / H, 4)))
            out['max_depth'] = max(out['max_depth'], d / H)
        if ta == 0 and tb == 0 and a_ in bvh and b_ in bvh and bvh[a_].overlap(bvh[b_]):
            out['bvh_pairs'].append(C.PART_ZH[a_] + '-' + C.PART_ZH[b_])
    return out, verts


def front_back(obj, rig, verts):
    """手/膝在身体前后：d>0 = 前（单位 = 半厚度：躯干 0.112·s、头 0.145·s、骨盆 0.10·s，s = 骨架和红人的比例）。"""
    L, Bk, U = rig.char_frame()
    pose = obj.pose.bones

    def Dof(lg):
        b = rig.real(lg)
        return np.array(pose[b].matrix)[:3, :3] @ np.linalg.inv(np.asarray(rig.bones[b]['rest'])[:3, :3])
    Ds = Dof('Spine'); Dh = Dof('Head'); Dp = Dof('Hips')
    tc = verts['torso'].mean(0); tf = Ds @ (-Bk); tu = Ds @ U
    hc = verts['head'].mean(0); hf = Dh @ (-Bk)
    sh = float(((verts['torso'] - tc) @ tu).max())      # 躯干顶面（脖子根）：手腕高过它才和头比
    out = {}
    for s, zh in (('Left', '左手'), ('Right', '右手')):
        w = np.array(pose[rig.real(s + 'ForeArm')].tail)
        if np.dot(w - tc, tu) > sh:
            out[zh] = float(np.dot(w - hc, hf) / 0.145)
        else:
            out[zh] = float(np.dot(w - tc, tf) / 0.112)
    pc = (np.array(pose[rig.real('LeftUpLeg')].head) + np.array(pose[rig.real('RightUpLeg')].head)) / 2
    pf = Dp @ (-Bk)
    for s, zh in (('Left', '左膝'), ('Right', '右膝')):
        out[zh] = float(np.dot(np.array(pose[rig.real(s + 'UpLeg')].tail) - pc, pf) / 0.10)
    return out


def judge(lbl, d):
    return d > 0 if lbl == 'F' else (d < 0 if lbl == 'B' else d > -0.6)


# ---------------------------------------------------------------- 出图
def setup_render():
    sc = bpy.context.scene
    eng = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items]
    sc.render.engine = 'BLENDER_WORKBENCH' if 'BLENDER_WORKBENCH' in eng else eng[0]
    sc.display.shading.light = 'STUDIO'; sc.display.shading.color_type = 'MATERIAL'
    sc.render.resolution_x = 480; sc.render.resolution_y = 640; sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = 'JPEG'
    cd = bpy.data.cameras.new('pp_cam'); cd.type = 'ORTHO'
    cam = bpy.data.objects.new('pp_cam', cd); sc.collection.objects.link(cam); sc.camera = cam
    return cam


def render_view(ob, rig, cam, view, path):
    bpy.context.view_layer.update()
    Mw = np.array(ob.matrix_world)
    dg = bpy.context.evaluated_depsgraph_get()
    P = []
    for o in [o for o in bpy.context.scene.objects if o.type == 'MESH' and o.parent == ob]:
        oe = o.evaluated_get(dg); me = oe.to_mesh(); M = np.array(oe.matrix_world)
        v = np.array([list(x.co) for x in me.vertices]); P.append(v @ M[:3, :3].T + M[:3, 3]); oe.to_mesh_clear()
    P = np.concatenate(P)
    L, Bk, U = rig.char_frame()
    R3 = Mw[:3, :3]
    left = R3 @ L; up = R3 @ U; back = R3 @ Bk
    left /= np.linalg.norm(left); up /= np.linalg.norm(up); back /= np.linalg.norm(back)
    d = back if view == 'front' else -left
    right_axis = left if view == 'front' else back
    rel = P - P.mean(0); xs = rel @ right_axis; ys = rel @ up
    c = P.mean(0) + right_axis * (xs.max() + xs.min()) / 2 + up * (ys.max() + ys.min()) / 2
    cam.data.ortho_scale = max((xs.max() - xs.min()) * 640 / 480, (ys.max() - ys.min())) * 1.15
    cam.location = Vector(c - d * 10)
    cam.rotation_euler = Matrix((Vector(right_axis), Vector(up), -Vector(d))).transposed().to_euler()
    cam.data.clip_end = 100
    for o in bpy.context.scene.objects:
        if o.type in ('MESH', 'ARMATURE'):
            if o.type == 'MESH' and o.animation_data and o.animation_data.action:
                o.animation_data.action = None
            o.hide_render = not (o.type == 'MESH' and o.parent == ob)
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def main():
    mod = install(ZIP)
    ui = sys.modules[mod + '.ui']; AI = sys.modules[mod + '.setup_ai']
    import importlib
    ev = importlib.import_module(mod + '.evalproj'); rb = importlib.import_module(mod + '.rig_bpy')
    io = importlib.import_module(mod + '.imgio')
    try:
        S['addon_version'] = importlib.import_module(mod).bl_info['version']
    except Exception:
        S['addon_version'] = '?'
    if MODELS != 'download':
        os.environ['PHOTOPOSE_MODELS'] = MODELS
    bpy.ops.photopose.setup()
    while AI.JOB['running']:
        time.sleep(1)
    S['setup_error'] = AI.JOB['error']
    if not ui.ai_ready():
        S['errors'].append('AI not ready: ' + AI.JOB['error']); return
    import cv2
    labels = json.load(open(LABELS, encoding='utf-8'))
    bpy.ops.wm.open_mainfile(filepath=RIGBLEND)
    props = bpy.context.scene.photo_pose
    ob = bpy.data.objects[RED]
    rig, _ = rb.read_rig(ob)
    mesh, vmap = mesh_parts(ob)
    CT = C.Contacts(rig, mesh)
    S['pairs_checked'] = len(CT.pairs); S['rest_overlap_excluded'] = CT.rest_overlap
    cam = setup_render() if RENDER else None
    bpy.context.view_layer.update()
    S['rest_lowest_z'] = Z0 = lowest_world_z(ob)
    S['height'] = CT.height
    photos = []
    for d in PHOTOS.split(','):
        photos += sorted(glob.glob(os.path.join(d, '*.jpg')))
    for path in photos:
        name = os.path.splitext(os.path.basename(path))[0]
        rec = S['photos'][name] = {}
        try:
            r = bpy.ops.photopose.open(filepath=path)
            det = ui.STATE['det'][ui._key(props)]
            for o in bpy.context.selected_objects:
                o.select_set(False)
            bpy.context.view_layer.objects.active = ob; ob.select_set(True)
            props.target = None
            bpy.ops.photopose.reset()
            t = time.time(); r = bpy.ops.photopose.apply(); rec['apply_s'] = round(time.time() - t, 2)
            rec['applied'] = r == {'FINISHED'}
            rec['status'] = props.status; rec['status2'] = getattr(props, 'status2', '')
            bpy.context.view_layer.update()
            res = ui.STATE['last_res']; rg = ui.STATE['last_rig']
            ov, verts = overlaps(ob, rg, CT, vmap)
            rec['overlap'] = ov
            fb = front_back(ob, rg, verts)
            rec['fb'] = {k: round(v, 2) for k, v in fb.items()}
            lab = labels.get(name, {})
            rec['labels'] = {k: v for k, v in lab.items() if k != 'skip'}
            rec['fb_ok'] = {k: bool(judge(v, fb[k])) for k, v in rec['labels'].items()}
            real = rb.posed_points(ob)
            Hb = det['bbox'][3] - det['bbox'][1]
            eb, nb = ev.reproj_error(rg, real, res['C2A'], det['kp2d'], det['score'], ev.BODY_PAIRS, Hb)
            rec['body_err'] = eb
            rec['ang2d'] = {k: round(v, 2) for k, v in limb_angles(rg, real, res['C2A'], det).items()}
            he = head_error(ob, rg, res['C2A'], det)
            rec['head_err'] = None if he is None else round(he, 2)
            zl = lowest_world_z(ob)
            rec['minz'] = round((zl - Z0) / CT.height, 5)
            rec['head_info'] = res.get('head'); rec['ground'] = res.get('ground')
            pl = res.get('plaus') or {}
            rec['auto_flipped'] = pl.get('auto_flipped'); rec['contact'] = {k: v for k, v in (res.get('contact') or {}).items()
                                                                           if k in ('before_n', 'after_n', 'dev_deg', 'evals', 'side_fix', 'after_hard', 'params')}
            if RENDER:
                render_view(ob, rg, cam, 'front', os.path.join(OUT, name + '_front.jpg'))
                render_view(ob, rg, cam, 'side', os.path.join(OUT, name + '_side.jpg'))
                ph = io.draw_skeleton(ui.STATE['img'], det)
                hh = 640
                ph = cv2.resize(ph, (int(ph.shape[1] * hh / ph.shape[0]), hh))
                fr = io.read_image(os.path.join(OUT, name + '_front.jpg')); sd = io.read_image(os.path.join(OUT, name + '_side.jpg'))
                row = np.concatenate([ph, np.full((hh, 8, 3), 255, np.uint8), fr, np.full((hh, 8, 3), 255, np.uint8), sd], 1)
                ver = '.'.join(str(x) for x in S['addon_version'][:2]) if isinstance(S['addon_version'], (list, tuple)) else '?'
                angs = list(rec['ang2d'].values())
                txt = 'v%s %s %s | clip %d (%.1f%%) | ang %.0f/%.0f | head %s | z %+.2f%%' % (
                    ver, sys.platform, bpy.app.version_string[:6], ov['n'], 100 * ov['max_depth'],
                    np.mean(angs) if angs else 0, max(angs) if angs else 0, '-' if rec['head_err'] is None else '%.0f' % rec['head_err'],
                    100 * rec['minz'])
                cv2.putText(row, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(row, txt, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                y = 60
                for k, v in rec['labels'].items():
                    ok_ = rec['fb_ok'][k]
                    s = '%s %s->%s' % ({'左手': 'L hand', '右手': 'R hand', '左膝': 'L knee', '右膝': 'R knee'}[k], v,
                                        'front' if fb[k] > 0 else 'back')
                    cv2.putText(row, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 160, 0) if ok_ else (0, 0, 255), 2, cv2.LINE_AA)
                    y += 26
                cv2.putText(row, 'front (camera)', (ph.shape[1] + 18, 630), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
                cv2.putText(row, 'side (from its left)', (ph.shape[1] + 506, 630), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
                io.write_jpg(os.path.join(OUT, 'cmp_' + name + '.jpg'), row, 88)
                for f in (name + '_front.jpg', name + '_side.jpg'):
                    os.remove(os.path.join(OUT, f))
            print('FB', name, rec['fb'], rec['fb_ok'], 'clip', ov['n'], round(ov['max_depth'], 4), rec['apply_s'],
                  'ang', rec['ang2d'], 'head', rec['head_err'], 'minz', rec['minz'], flush=True)
        except Exception as e:
            S['errors'].append('%s: %s' % (name, traceback.format_exc()))
            print('FB_ERR', name, e, flush=True)
        save()


try:
    main()
except Exception:
    S['errors'].append(traceback.format_exc())
save()
print('FB_DONE', len(S['photos']), 'errors', len(S['errors']), flush=True)
