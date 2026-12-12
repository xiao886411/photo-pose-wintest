# -*- coding: utf-8 -*-
"""照片摆姿 v0.4 后台测试（v0.3 的全部检查 + v0.4：按网格贴地、头朝向、按照片位置摆放、视频做成动画的流畅度）（只用可乐的“红蓝黄绿小人”骨架）。
blender -b --factory-startup --python bl_test4.py -- <插件zip> <输出目录> <模型目录|download> <照片目录> <骨架.blend> [视频:帧|-] [work目录] [走路视频.mp4:起:止:间隔]

骨架用法：
  红人  —— 不改动，用来算准确度和出对比图
  黄人  —— 对象转 90°、挪位置（测对象变换）
  蓝人  —— 整体控制器 CTRL_GLOBAL 转 45°、挪位置（测“整体移动”保留）
  绿人  —— 把所有骨骼改成没意义的名字（测“按位置自动认骨骼”，不靠名字/预设）
  蓝人.001 —— 测出错路径（加一个会挡住手臂的约束；手动取消左小腿）
"""
import bpy, os, sys, json, time, math, glob, traceback, shutil, struct
import numpy as np
from mathutils import Matrix, Vector

a = sys.argv[sys.argv.index('--') + 1:]
ZIP, OUT, MODELS, PHOTOS, RIGBLEND = a[:5]
VIDEO = a[5] if len(a) > 5 and a[5] != '-' else ''
WORK = a[6] if len(a) > 6 else os.path.join(OUT, '工作 目录')
SEQ = a[7] if len(a) > 7 and a[7] != '-' else ''
SEQ_RENDER = SEQ.endswith(':render')     # v0.4：视频测试后把 v0.4 动画逐帧渲染成图片（只渲染小人的网格，给对比视频用）
if SEQ_RENDER:
    SEQ = SEQ[:-len(':render')]
os.makedirs(OUT, exist_ok=True)
S = {'blender': bpy.app.version_string, 'platform': sys.platform, 'ok': True, 'checks': {}, 'errors': [], 'photos': {}}
RED, YEL, BLU, GRN, BLU2 = '红人骨骼控制器', '黄人骨骼控制器', '蓝人骨骼控制器', '绿人骨骼控制器', '蓝人骨骼控制器.001'


def save():
    with open(os.path.join(OUT, 'summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(S, fh, ensure_ascii=False, indent=1, default=str)


def check(name, cond, detail=''):
    S['checks'][name] = [bool(cond), str(detail)[:400]]
    if not cond:
        S['ok'] = False
    print('CHECK', 'PASS' if cond else 'FAIL', name, str(detail)[:200], flush=True)


def install(zp):
    if hasattr(bpy.ops, 'extensions') and hasattr(bpy.ops.extensions, 'package_install_files'):
        bpy.ops.extensions.package_install_files(filepath=zp, repo='user_default', enable_on_install=True)
    else:
        bpy.ops.preferences.addon_install(filepath=zp, overwrite=True); bpy.ops.preferences.addon_enable(module='photo_pose')
    for n in list(sys.modules):
        if n.endswith('photo_pose') and hasattr(sys.modules[n], 'register'):
            return n
    raise RuntimeError('addon not loaded')


def exif_rotated_copy(src, dst, cv2):
    """把照片像素逆时针转 90° 存成 JPEG，并写 EXIF 方向 = 6（手机竖拍常见：看的时候要顺时针转 90°）。"""
    img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
    rot = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    ok, buf = cv2.imencode('.jpg', rot, [cv2.IMWRITE_JPEG_QUALITY, 95])
    data = buf.tobytes()
    tiff = b'MM\x00\x2a' + struct.pack('>I', 8) + struct.pack('>H', 1) + struct.pack('>HHIHH', 0x0112, 3, 1, 6, 0) + struct.pack('>I', 0)
    app1 = b'Exif\x00\x00' + tiff
    seg = b'\xff\xe1' + struct.pack('>H', len(app1) + 2) + app1
    with open(dst, 'wb') as fh:
        fh.write(data[:2] + seg + data[2:])


def make_video(src, dst, cv2, n=8):
    img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    s = 720 / max(h, w)
    img = cv2.resize(img, (int(w * s) // 2 * 2, int(h * s) // 2 * 2))
    tmp = os.path.join(os.path.dirname(OUT), 'tmp_video.mp4')
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), 24, (img.shape[1], img.shape[0]))
    for i in range(n):
        vw.write(img)
    vw.release()
    shutil.copyfile(tmp, dst)
    return img


def keyed_frames(ob):
    ad = ob.animation_data
    act = ad.action if ad else None
    if act is None:
        return []
    fcs = []
    try:
        fcs = list(act.fcurves)
    except Exception:
        fcs = []
    if not fcs and hasattr(act, 'layers'):            # Blender 4.4+/5.x 分层动作
        for ly in act.layers:
            for st in ly.strips:
                for cb in getattr(st, 'channelbags', []):
                    fcs += list(cb.fcurves)
    return sorted({int(round(k.co[0])) for fc in fcs for k in fc.keyframe_points})


def keyed_fcurves(ob):
    ad = ob.animation_data
    act = ad.action if ad else None
    if act is None:
        return []
    fcs = []
    try:
        fcs = list(act.fcurves)
    except Exception:
        fcs = []
    if not fcs and hasattr(act, 'layers'):
        for ly in act.layers:
            for st in ly.strips:
                for cb in getattr(st, 'channelbags', []):
                    fcs += list(cb.fcurves)
    return fcs


def lowest_world_z(ob):
    dg = bpy.context.evaluated_depsgraph_get()
    lo = None
    for o in [o for o in bpy.data.objects if o.type == 'MESH' and any(m.type == 'ARMATURE' and m.object == ob for m in o.modifiers)]:
        oe = o.evaluated_get(dg); me = oe.to_mesh()
        try:
            n = len(me.vertices)
            co = np.zeros(n * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
            M = np.array(oe.matrix_world); z = float((co @ M[:3, :3].T + M[:3, 3])[:, 2].min())
            lo = z if lo is None else min(lo, z)
        finally:
            oe.to_mesh_clear()
    return lo


# ------------------------------------------------------------ 截图（工作台渲染，只显示这个角色的身体网格）
def setup_render():
    sc = bpy.context.scene
    eng = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items]
    sc.render.engine = 'BLENDER_WORKBENCH' if 'BLENDER_WORKBENCH' in eng else eng[0]
    sc.display.shading.light = 'STUDIO'
    sc.display.shading.color_type = 'MATERIAL'
    sc.render.resolution_x = 480; sc.render.resolution_y = 640; sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.render.image_settings.file_format = 'JPEG'
    cam_data = bpy.data.cameras.new('pp_cam'); cam_data.type = 'ORTHO'
    cam = bpy.data.objects.new('pp_cam', cam_data); sc.collection.objects.link(cam); sc.camera = cam
    return cam


def render_view(ob, rig, cam, view, path):
    bpy.context.view_layer.update()
    Mw = np.array(ob.matrix_world)
    mesh = [o for o in bpy.context.scene.objects if o.type == 'MESH' and o.parent == ob]
    P = []
    for o in mesh:
        dg = bpy.context.evaluated_depsgraph_get()
        oe = o.evaluated_get(dg)
        me = oe.to_mesh()
        M = np.array(oe.matrix_world)
        v = np.array([list(x.co) for x in me.vertices])
        P.append(v @ M[:3, :3].T + M[:3, 3])
        oe.to_mesh_clear()
    P = np.concatenate(P) if P else np.array([Mw[:3, 3]])
    L, Bk, U = rig.char_frame()
    R3 = Mw[:3, :3]
    left = R3 @ L; up = R3 @ U; back = R3 @ Bk
    left /= np.linalg.norm(left); up /= np.linalg.norm(up); back /= np.linalg.norm(back)
    d = back if view == 'front' else -left          # 相机朝向
    right_axis = left if view == 'front' else back      # 从角色左侧看：画面右边 = 角色的后面（保证相机矩阵是右手系）
    rel = P - P.mean(0)
    xs = rel @ right_axis; ys = rel @ up
    c = P.mean(0) + right_axis * (xs.max() + xs.min()) / 2 + up * (ys.max() + ys.min()) / 2
    cam.data.ortho_scale = max((xs.max() - xs.min()) * 640 / 480, (ys.max() - ys.min())) * 1.15
    cam.location = Vector(c - d * 10)
    rot = Matrix((Vector(right_axis), Vector(up), -Vector(d))).transposed()
    cam.rotation_euler = rot.to_euler()
    cam.data.clip_end = 100
    for o in bpy.context.scene.objects:
        if o.type in ('MESH', 'ARMATURE'):
            if o.type == 'MESH' and o.animation_data and o.animation_data.action:   # 文件里有“显示/隐藏”的动画，会盖掉 hide_render（只在测试里清掉）
                o.animation_data.action = None
            o.hide_render = not (o.type == 'MESH' and o.parent == ob)
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def render_seq(ob, rig, frames, outdir, z0):
    """固定相机（和照片“正面”同一个方向，所有帧共用一个取景），逐帧渲染这个角色的身体网格 + 一块地面，存 seq_<帧>.jpg。"""
    import bmesh
    sc = bpy.context.scene
    cam = sc.camera if sc.camera is not None and sc.camera.type == 'CAMERA' and sc.camera.data.type == 'ORTHO' else setup_render()
    os.makedirs(outdir, exist_ok=True)
    mesh = [o for o in sc.objects if o.type == 'MESH' and o.parent == ob]
    L, Bk, U = rig.char_frame()
    R3 = np.array(ob.matrix_world)[:3, :3]
    left = R3 @ L; up = R3 @ U; back = R3 @ Bk
    left /= np.linalg.norm(left); up /= np.linalg.norm(up); back /= np.linalg.norm(back)
    d = back; right_axis = left
    P = []
    for fr in frames[::max(1, len(frames) // 40)] + [frames[-1]]:
        sc.frame_set(fr); bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get()
        for o in mesh:
            oe = o.evaluated_get(dg); me = oe.to_mesh(); M = np.array(oe.matrix_world)
            v = np.array([list(x.co) for x in me.vertices]); P.append(v @ M[:3, :3].T + M[:3, 3]); oe.to_mesh_clear()
    P = np.concatenate(P)
    c0 = P.mean(0); rel = P - c0; xs = rel @ right_axis; ys = rel @ up
    W, H = 640, 360
    sc.render.resolution_x = W; sc.render.resolution_y = H
    try:
        sc.display.render_aa = 'FXAA'
    except Exception:
        pass
    cam.data.ortho_scale = max((xs.max() - xs.min()), (ys.max() - ys.min()) * W / H) * 1.25
    c = c0 + right_axis * (xs.max() + xs.min()) / 2 + up * (ys.max() + ys.min()) / 2
    cam.location = Vector(c - d * 10)
    cam.rotation_euler = Matrix((Vector(right_axis), Vector(up), -Vector(d))).transposed().to_euler()
    cam.data.clip_end = 100
    # 地面：一块灰色薄板，放在这个角色原来的地面高度（看得出有没有悬空）
    me = bpy.data.meshes.new('pp_floor'); bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=6.0); bm.to_mesh(me); bm.free()
    fl = bpy.data.objects.new('pp_floor', me); sc.collection.objects.link(fl)
    fl.location = (float(c0[0]), float(c0[1]), float(z0)); fl.rotation_euler = (0, 0, 0)
    mat = bpy.data.materials.new('pp_floor_mat'); mat.diffuse_color = (0.55, 0.55, 0.55, 1.0); me.materials.append(mat)
    for o in sc.objects:
        if o.type in ('MESH', 'ARMATURE'):
            if o.type == 'MESH' and o.animation_data and o.animation_data.action and o is not fl:
                o.animation_data.action = None
            o.hide_render = not ((o.type == 'MESH' and o.parent == ob) or o is fl)
    t0 = time.time(); done = []
    for i, fr in enumerate(frames):
        sc.frame_set(fr); bpy.context.view_layer.update()
        sc.render.filepath = os.path.join(outdir, 'seq_%04d.jpg' % fr)
        bpy.ops.render.render(write_still=True); done.append(fr)
        if time.time() - t0 > 30 * 60:      # 最多 30 分钟，别拖垮整个测试
            break
    bpy.data.objects.remove(fl)
    sc.render.resolution_x = 480; sc.render.resolution_y = 640
    return dict(frames=done, seconds=round(time.time() - t0, 1), W=W, H=H)


def char_points(ob, rig, real):
    """骨架空间点 -> 去掉对象/整体控制器之后的“角色自身”坐标（用来比较不同摆放的小人）。"""
    hips = rig.real('Hips')
    par = rig.bones[hips]['parent']
    G = np.array(ob.pose.bones[par].matrix) @ np.linalg.inv(np.asarray(rig.bones[par]['rest'])) if par else np.eye(4)
    Gi = np.linalg.inv(G)
    return {b: (Gi[:3, :3] @ h + Gi[:3, 3], Gi[:3, :3] @ t + Gi[:3, 3]) for b, (h, t) in real.items()}


def main():
    mod = install(ZIP)
    ui = sys.modules[mod + '.ui']; AI = sys.modules[mod + '.setup_ai']
    import importlib
    ev = importlib.import_module(mod + '.evalproj'); Sv = importlib.import_module(mod + '.solver')
    rb = importlib.import_module(mod + '.rig_bpy'); rm = importlib.import_module(mod + '.rigmap')
    globals()['importlib'] = importlib; globals()['mod'] = mod
    inf = importlib.import_module(mod + '.infer'); io = importlib.import_module(mod + '.imgio')
    S['module'] = mod
    check('registered', hasattr(bpy.types.Scene, 'photo_pose'))
    # ---- 第一次准备 AI（真的 pip 安装 + 真的下载模型，除非给了模型目录）
    if MODELS != 'download':
        os.environ['PHOTOPOSE_MODELS'] = MODELS
    t0 = time.time()
    bpy.ops.photopose.setup()
    while AI.JOB['running']:
        time.sleep(1)
    S['setup_seconds'] = round(time.time() - t0, 1)
    S['setup_error'] = AI.JOB['error']
    S['deps_dir'] = AI.deps_dir(); S['models_dir'] = AI.models_dir()
    check('setup', not AI.JOB['error'] and ui.ai_ready(), AI.JOB['error'][:300])
    save()
    if not ui.ai_ready():
        return
    import onnxruntime as ort, cv2
    S['ort'] = ort.__version__; S['ort_providers'] = ort.get_available_providers(); S['cv2'] = cv2.__version__
    S['device_pref'] = AI.device_name()
    # 模型文件校验
    for k in AI.MODELS:
        check('model_sha_' + k, AI._sha256(AI.model_path(k)) == AI.MODELS[k]['sha256'])

    # ---- 中文 + 空格路径的照片、EXIF 旋转的照片、中文路径的视频
    photos = sorted(glob.glob(os.path.join(PHOTOS, '*.jpg')))
    os.makedirs(WORK, exist_ok=True)
    cn_photo = os.path.join(WORK, '站立 抱臂 照片.jpg')
    shutil.copyfile(photos[0], cn_photo)
    cn_rot = os.path.join(WORK, '手机 竖拍（EXIF 旋转）.jpg')
    exif_rotated_copy(photos[0], cn_rot, cv2)
    cn_video = os.path.join(WORK, '参考 视频.mp4')
    make_video(photos[1], cn_video, cv2)
    check('cv2_imread_cn_path_behaviour', True, 'cv2.imread on CN path -> %s' % (None if cv2.imread(cn_photo) is None else 'ok'))
    a0 = io.read_image(photos[0]); a1 = io.read_image(cn_photo); a2 = io.read_image(cn_rot)
    check('read_cn_path', a1 is not None and a1.shape == a0.shape and np.abs(a1.astype(int) - a0).max() == 0)
    check('exif_rotation_applied', a2.shape == a0.shape and float(np.abs(a2.astype(float) - a0).mean()) < 6.0,
          '%s vs %s, mean diff %.2f' % (a2.shape, a0.shape, float(np.abs(a2.astype(float) - a0).mean()) if a2.shape == a0.shape else -1))

    # ---- 打开可乐的骨架文件
    bpy.ops.wm.open_mainfile(filepath=RIGBLEND)
    sc = bpy.context.scene
    props = sc.photo_pose
    obs = {n: bpy.data.objects[n] for n in (RED, YEL, BLU, GRN, BLU2)}
    # 黄人：对象转 90°、挪位置
    obs[YEL].rotation_euler = (0, 0, math.radians(90)); obs[YEL].location = (4.0, 3.0, 0.5)
    # 蓝人：整体控制器转 45°、挪位置
    g = obs[BLU].pose.bones['CTRL_GLOBAL_整体移动']
    g.rotation_mode = 'XYZ'; g.rotation_euler = (0, 0, math.radians(45)); g.location = (0.3, -0.2, 0)
    # 绿人：骨骼全部改成没意义的名字（左右标记保留成 _L/_R，像大多数骨架那样）
    ren = {}
    for i, b in enumerate(list(obs[GRN].data.bones)):
        old = b.name
        sd = '_L' if (old.endswith('_L') or '左' in old) else ('_R' if (old.endswith('_R') or '右' in old) else '')
        b.name = 'bone%02d%s' % (i, sd)
        ren[old] = b.name
    bpy.context.view_layer.update()
    S['green_renamed'] = ren
    bpy.context.view_layer.update()
    Z0 = {n: lowest_world_z(obs[n]) for n in (RED, YEL, BLU, GRN)}
    S['rest_lowest_z'] = Z0

    # ---- 骨骼对应
    exp = {k: v[0] for k, v in rm._HONGLAN.items()}
    rig_r, prof_r = rb.read_rig(obs[RED])
    check('map_red_preset', prof_r == 'honglan' and rig_r.names == exp, '%s %s' % (prof_r, rig_r.names))
    B = rig_r.bones
    ms, notes = rm.auto_structure(B, rig_r.world_up, {b.name for b in obs[RED].data.bones if b.use_deform},
                                  rm.ik_targets(rig_r.cons), rb.weighted_bones(obs[RED]))
    check('map_red_structure_equals_preset', ms == exp, str(ms))
    rig_g, prof_g = rb.read_rig(obs[GRN])
    check('map_green_renamed_structure', prof_g == 'structure' and rig_g.names == {k: ren[v] for k, v in exp.items()},
          '%s %s' % (prof_g, rig_g.names))
    for n in (RED, YEL, BLU, GRN):
        okr, msg = rb.check_rig(obs[n])
        check('rig_ok_' + n, okr, msg)
        S['rig_msg_' + n] = msg
    via = {b: rb.driver_of(rig_r.cons, b)[0] for b in rig_r.names.values()}
    S['red_writes_via'] = via
    check('red_arms_legs_via_fk_controls', via['XIAOBI_L'] == 'CTRL_FK_XIAOBI_L' and via['DATUI_R'] == 'FK_右大腿', str(via))

    cam = setup_render()
    items = [(p, -1) for p in photos]
    if VIDEO:
        vp, fr = VIDEO.rsplit(':', 1)
        items.append((vp, int(fr)))
    first = True
    rest_r = {b.name: (np.array(b.head_local), np.array(b.tail_local)) for b in obs[RED].data.bones}
    for path, fr in items:
        name = os.path.splitext(os.path.basename(path))[0] + ('' if fr < 0 else '_f%d' % fr)
        rec = S['photos'][name] = {}
        try:
            t = time.time()
            r = bpy.ops.photopose.open(filepath=path, frame=fr)
            rec['open_s'] = round(time.time() - t, 2)
            check('open_' + name, r == {'FINISHED'}, str(r))
            det = ui.STATE['det'][ui._key(props)]
            rec['n_people'] = int(det['n_people']); rec['device'] = ui.STATE['last_device']
            ref_pts = None
            for n in (RED, YEL, BLU, GRN):
                ob = obs[n]
                for o in bpy.context.selected_objects:
                    o.select_set(False)
                bpy.context.view_layer.objects.active = ob; ob.select_set(True)
                props.target = None
                t = time.time()
                r = bpy.ops.photopose.apply()
                dt = time.time() - t
                check('apply_%s_%s' % (name, n), r == {'FINISHED'}, props.status)
                bpy.context.view_layer.update()
                # v0.4：按网格最低点贴地——落在这个角色原来的地面（黄人对象抬高 0.5、蓝人整体控制器挪过）
                zl = lowest_world_z(ob)
                hz = 1.891 * (np.linalg.norm(np.array(ob.matrix_world)[:3, 2]))
                rec.setdefault('minz', {})[n] = round((zl - Z0[n]) / hz, 5)
                check('ground_%s_%s' % (name, n), abs(zl - Z0[n]) / hz <= 0.002, '%.5f' % ((zl - Z0[n]) / hz))
                res = ui.STATE['last_res']; rig = ui.STATE['last_rig']
                info = res.get('apply_info', {})
                real = rb.posed_points(ob)
                body = list(rig.names.values())
                # Blender 实际算出来的身体骨骼（受约束/IK 影响后）vs 算法的正向运动学
                cp = char_points(ob, rig, real)
                mx = max(max(np.linalg.norm(cp[b][0] - res['pos'][b][0]), np.linalg.norm(cp[b][1] - res['pos'][b][1])) for b in body)
                hgt = float(np.ptp(np.array([rest_r[b][k] for b in rest_r for k in (0, 1)]) @ np.array([0, 0, 1.0])))
                check('fk_match_%s_%s' % (name, n), mx / hgt < 2e-3, '%.2e, max angle %.2f deg' % (mx / hgt, info.get('max_err_deg', -1)))
                if n == RED:
                    Hb = det['bbox'][3] - det['bbox'][1]
                    eb, nb = ev.reproj_error(rig, real, res['C2A'], det['kp2d'], det['score'], ev.BODY_PAIRS, Hb)
                    e0, _ = ev.reproj_error(rig, rest_r, res['C2A'], det['kp2d'], det['score'], ev.BODY_PAIRS, Hb)
                    rec['red'] = dict(body_err=eb, n_body=nb, rest_err=e0, apply_s=round(dt, 3), status=props.status,
                                      max_err_deg=info.get('max_err_deg'), written=info.get('written'),
                                      status2=getattr(props, 'status2', ''), real_overlap=res.get('real_overlap'))
                    ro = res.get('real_overlap') or {}
                    rec['red']['head'] = res.get('head'); rec['red']['ground'] = res.get('ground')
                    rec['red']['full_err_deg'] = info.get('full_err_deg'); rec['red']['overlap_first'] = res.get('overlap_first')
                    _c = res.get('contact') or {}
                    rec['red']['contact_pred'] = {k: _c.get(k) for k in ('before_n', 'after_n', 'after_max', 'after_pairs', 'dev_deg', 'fallback') if k in _c}
                    # v0.4：防穿模是“尽量”：允许 ≤1.5% 身高的浅接触（为了保持照片里的角度），记录实际深度
                    check('clip_shallow_%s' % name, 'error' not in ro and ro.get('max_depth', 1) <= 0.015,
                          '%s max %.4f' % (ro.get('pairs'), ro.get('max_depth', -1)))
                    ref_pts = {b: cp[b] for b in body}
                    np.save(os.path.join(OUT, name + '_kp.npy'), np.concatenate([det['kp2d'], det['score'][:, None]], 1))
                    Mw = np.array(ob.matrix_world)
                    pts = {b: (Mw[:3, :3] @ h + Mw[:3, 3], Mw[:3, :3] @ t_ + Mw[:3, 3]) for b, (h, t_) in real.items()}
                    np.save(os.path.join(OUT, name + '_posed.npy'), dict(pts=pts, C2A=res['C2A'], R=Mw[:3, :3], names=rig.names,
                            parents={b.name: (b.parent.name if b.parent else None) for b in ob.data.bones}), allow_pickle=True)
                    render_view(ob, rig, cam, 'front', os.path.join(OUT, name + '_front.jpg'))
                    render_view(ob, rig, cam, 'side', os.path.join(OUT, name + '_side.jpg'))
                    # 照片（带识别骨架）| 正面 | 侧面 —— 在这台机器上拼好
                    try:
                        import cv2
                        ph_ = io.draw_skeleton(ui.STATE['img'], det)
                        hh = 640
                        ph_ = cv2.resize(ph_, (int(ph_.shape[1] * hh / ph_.shape[0]), hh))
                        fr_ = io.read_image(os.path.join(OUT, name + '_front.jpg')); sd_ = io.read_image(os.path.join(OUT, name + '_side.jpg'))
                        row = np.concatenate([ph_, np.full((hh, 8, 3), 255, np.uint8), fr_, np.full((hh, 8, 3), 255, np.uint8), sd_], 1)
                        cv2.putText(row, '%s  err %.1f%%  (%s, %s)' % (name, 100 * (eb or 0), sys.platform, bpy.app.version_string[:6]),
                                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2, cv2.LINE_AA)
                        io.write_jpg(os.path.join(OUT, 'cmp_' + name + '.jpg'), row, 88)
                    except Exception:
                        S['errors'].append('compose ' + traceback.format_exc())
                else:
                    # 同一个结果摆到不同摆放/改名的小人上：角色自身坐标下应该完全一样
                    inv = {v: k for k, v in S['green_renamed'].items()} if n == GRN else {}
                    d = 0.0
                    for b in body:
                        rb_ = inv.get(b, b)
                        if rb_ in ref_pts:
                            d = max(d, np.linalg.norm(cp[b][0] - ref_pts[rb_][0]), np.linalg.norm(cp[b][1] - ref_pts[rb_][1]))
                    check('same_pose_%s_%s' % (name, n), d / hgt < 2e-3, '%.2e' % (d / hgt))
            if first:
                first = False
                ob = obs[RED]
                bpy.context.view_layer.objects.active = ob
                bpy.ops.photopose.apply()
                base = {pb.name: np.array(pb.matrix_basis) for pb in ob.pose.bones}
                props.mirror = True
                bpy.context.view_layer.update()
                Lr = np.array(ob.pose.bones['DABI_L'].matrix)[:3, 1]
                props.mirror = False
                bpy.context.view_layer.update()
                Rr = np.array(ob.pose.bones['DABI_R'].matrix)[:3, 1]
                check('mirror_swaps_arms', np.linalg.norm(Lr - np.array([-Rr[0], Rr[1], Rr[2]])) < 0.35, '%s vs %s' % (Lr, Rr))
                hips = ob.pose.bones['base2']
                q0 = hips.matrix.to_quaternion()
                props.facing = math.radians(90)
                bpy.context.view_layer.update()
                ang = math.degrees(q0.rotation_difference(hips.matrix.to_quaternion()).angle)
                check('facing_90', abs(ang - 90) < 1.0, '%.2f' % ang)
                props.facing = 0
                props.floor = False
                bpy.context.view_layer.update()
                check('floor_off_no_lift', hips.location.length < 1e-6, str(tuple(hips.location)))
                props.floor = True
                for k in ui.TWEAK_KEYS:
                    setattr(props, k, 0.5 if k not in ('arm_spread', 'leg_spread', 'lean') else math.radians(15))
                bpy.context.view_layer.update()
                check('tweaks_live', ui.STATE['applied'] is not None, props.status)
                bpy.ops.photopose.zero_tweaks()
                after = {pb.name: np.array(pb.matrix_basis) for pb in ob.pose.bones}
                d = max(np.abs(after[b] - base[b]).max() for b in base)
                check('tweaks_zero_restores', d < 1e-4, '%.2e' % d)
                # v0.3：前后翻转按钮（左手）——手腕换到身体另一侧；再点一次回到原样
                def wrist_side():
                    bpy.context.view_layer.update()
                    rg = ui.STATE['last_rig']; Lc, Bc, Uc = rg.char_frame()
                    sp = ob.pose.bones[rg.real('Spine')]
                    Dsp = np.array(sp.matrix)[:3, :3] @ np.linalg.inv(np.asarray(rg.bones[rg.real('Spine')]['rest'])[:3, :3])
                    sh = np.array(ob.pose.bones[rg.real('LeftArm')].head)
                    w = np.array(ob.pose.bones[rg.real('LeftForeArm')].tail)
                    return float(np.dot(w - sh, Dsp @ (-Bc)))
                s0 = wrist_side()
                r1 = bpy.ops.photopose.flip(limb='arm_l')
                s1 = wrist_side()
                check('flip_button_arm_l', r1 == {'FINISHED'} and props.flip_arm_l and (s0 * s1 < 0 or abs(s1 - s0) > 0.05),
                      'wrist fwd %.3f -> %.3f; %s' % (s0, s1, props.status2))
                bpy.ops.photopose.flip(limb='arm_l')
                after_f = {pb.name: np.array(pb.matrix_basis) for pb in ob.pose.bones}
                dflip = max(np.abs(after_f[b] - base[b]).max() for b in base)
                check('flip_button_twice_restores', (not props.flip_arm_l) and dflip < 1e-4, '%.2e' % dflip)
                for k in ('arm_r', 'leg_l', 'leg_r'):
                    rr = bpy.ops.photopose.flip(limb=k)
                    check('flip_button_' + k, rr == {'FINISHED'} and getattr(props, 'flip_' + k), props.status2)
                bpy.ops.photopose.flip_reset()
                after_r = {pb.name: np.array(pb.matrix_basis) for pb in ob.pose.bones}
                dfr = max(np.abs(after_r[b] - base[b]).max() for b in base)
                check('flip_reset_restores', dfr < 1e-4 and not any(getattr(props, 'flip_' + k) for k in ('arm_l', 'arm_r', 'leg_l', 'leg_r')), '%.2e' % dfr)
                act = ob.animation_data.action if ob.animation_data else None
                nfc = 0
                if act is not None:
                    try:
                        for l in act.layers:
                            for st in l.strips:
                                for cb in st.channelbags:
                                    nfc += len(cb.fcurves)
                    except Exception:
                        nfc = len(getattr(act, 'fcurves', []))
                check('no_keyframes_inserted', nfc == 0, str(nfc))
                # 旧方法（v0.1：直接把旋转写到变形骨骼上）在这个骨架上会被约束盖掉 —— 复现“完全不像”
                rig0, _ = rb.read_rig(ob)
                res0 = ui.STATE['last_res']
                bpy.ops.photopose.reset()
                for b in rig0.names.values():
                    pb = ob.pose.bones[b]
                    rb._set_rot(pb, res0['basis'][b])
                bpy.context.view_layer.update()
                worst = 0
                for lg, b in rig0.names.items():
                    y_now = np.array(ob.pose.bones[b].matrix)[:3, 1]
                    y_want = (res0['D'][b] @ np.asarray(rig0.bones[b]['rest'])[:3, :3])[:, 1]
                    worst = max(worst, math.degrees(math.acos(max(-1, min(1, float(np.dot(y_now, y_want) / np.linalg.norm(y_now)))))))
                S['old_method_worst_deg'] = worst
                check('old_method_reproduces_bug', worst > 20, '%.1f deg' % worst)
                bpy.ops.photopose.reset()
                mxr = max(max(abs(x) for x in (Vector(pb.rotation_quaternion) - Vector((1, 0, 0, 0)))) for pb in ob.pose.bones)
                drv = {d.data_path.split('"')[1] for d in ob.animation_data.drivers} if ob.animation_data else set()
                check('reset', mxr < 1e-6 and all(pb.location.length < 1e-9 for pb in ob.pose.bones if pb.name not in drv),
                      [pb.name for pb in ob.pose.bones if pb.location.length >= 1e-9])
                ui.STATE['det'].clear()
                t = time.time(); ui.start_detection(props, sync=True); rec['detect_again_s'] = round(time.time() - t, 2)
        except Exception as e:
            S['errors'].append('%s: %s' % (name, traceback.format_exc()))
            check('exc_' + name, False, str(e))
        save()

    # ---- v0.4：按照片位置摆放（相对第一次应用的那一帧）
    try:
        ob = obs[RED]
        for o in bpy.context.selected_objects:
            o.select_set(False)
        bpy.context.view_layer.objects.active = ob; ob.select_set(True); props.target = None
        props.follow_photo = True
        if ui.PLACE_PROP in ob.keys():
            del ob[ui.PLACE_PROP]
        hips = ob.pose.bones['base2']
        bpy.ops.photopose.open(filepath=photos[0]); bpy.ops.photopose.apply(); bpy.context.view_layer.update()
        p0 = np.array(hips.head)
        bpy.ops.photopose.open(filepath=photos[1]); bpy.ops.photopose.apply(); bpy.context.view_layer.update()
        p1 = np.array(hips.head)
        S['follow_photo_move'] = [round(float(x), 3) for x in (p1 - p0)]
        check('follow_photo_moves', np.linalg.norm((p1 - p0)[:2]) > 0.02, str(S['follow_photo_move']))
        check('follow_photo_grounded', abs(lowest_world_z(ob) - Z0[RED]) / 1.891 <= 0.002)
        bpy.ops.photopose.place_ref(); bpy.context.view_layer.update()
        p2 = np.array(hips.head)
        check('follow_photo_ref_reset', np.linalg.norm((p2 - p0)[:2]) < 0.6 and ui.PLACE_PROP in ob.keys(), str(p2 - p0))
        props.follow_photo = False
        bpy.ops.photopose.apply(); bpy.context.view_layer.update()
        p3 = np.array(hips.head)
        check('follow_off_stays', np.linalg.norm(p3[:2]) < 0.05, str(p3))
    except Exception as e:
        S['errors'].append(traceback.format_exc()); check('follow_photo', False, str(e))
        props.follow_photo = False

    # ---- v0.4：视频做成动画（平滑 + 前后/头的连续 + 脚踩地不滑）：一次“不处理”、一次 v0.4 默认，比抖动和滑步
    if SEQ:
        try:
            vp, f0, f1, stp = SEQ.rsplit(':', 3)
            f0, f1, stp = int(f0), int(f1), int(stp)
            ob = obs[RED]
            vmod = importlib.import_module(mod + '.video')
            bpy.ops.photopose.open(filepath=vp, frame=f0)
            check('seq_open', props.source_kind == 'VIDEO', props.status)
            rig_s, _ = rb.read_rig(ob)
            ct_s = rb.contacts_for(ob, rig_s)
            for o in bpy.context.selected_objects:
                o.select_set(False)
            bpy.context.view_layer.objects.active = ob; ob.select_set(True); props.target = ob
            S['seq'] = {}
            n_cons0 = sum(len(pb.constraints) for pb in ob.pose.bones) + len(ob.constraints)
            for tag, sm, fl in (('raw', 0.0, False), ('v04', 0.5, True)):
                if ob.animation_data:
                    ob.animation_data_clear()
                bpy.ops.photopose.reset()
                sc.frame_set(1)
                props.bake_start, props.bake_end, props.bake_step = f0, f1, stp
                props.smooth = sm; props.foot_lock = fl
                props.key_density = 0.5
                t = time.time(); r = bpy.ops.photopose.bake_video(); dt = time.time() - t
                out = ui.STATE.get('bake_out') or []
                rep = dict(ui.STATE.get('bake_report') or {})
                nk = len(out)
                kf = keyed_frames(ob)
                # 关键帧 = 普通关键帧，每个关键帧上“所有”姿态骨骼的 位置/旋转（按旋转模式）/缩放 都有（= 全选骨骼按 I）
                fcs = keyed_fcurves(ob)
                want = {}
                for pb in ob.pose.bones:
                    rdp = ('rotation_quaternion', 4) if pb.rotation_mode == 'QUATERNION' else (('rotation_axis_angle', 4) if pb.rotation_mode == 'AXIS_ANGLE' else ('rotation_euler', 3))
                    for dp, nn in (('location', 3), rdp, ('scale', 3)):
                        for i in range(nn):
                            want[('pose.bones["%s"].%s' % (pb.name, dp), i)] = None
                have = {(fc.data_path, fc.array_index): {int(round(k.co[0])) for k in fc.keyframe_points} for fc in fcs}
                kset = set(kf)
                missing = [k for k in want if have.get(k) != kset]
                ad = ob.animation_data
                n_drv = len(ad.drivers) if ad else 0
                n_nla = len(ad.nla_tracks) if ad else 0
                n_cons = sum(len(pb.constraints) for pb in ob.pose.bones) + len(ob.constraints)
                other_types = sorted({k.interpolation for fc in fcs for k in fc.keyframe_points})
                rep.update(all_bones_each_key=len(missing) == 0, n_missing_channels=len(missing), n_channels=len(want),
                           n_pose_bones=len(ob.pose.bones), drivers=n_drv, nla_tracks=n_nla, constraints_added=n_cons - n_cons0,
                           interpolation=other_types, keyed_frames=len(kf))
                S.setdefault('keys', {})[tag] = rep
                check('keys_all_bones_%s' % tag, len(missing) == 0 and len(kf) > 0, 'missing %d of %d channels; e.g. %s' % (len(missing), len(want), missing[:2]))
                check('keys_plain_%s' % tag, n_drv == 0 and n_nla == 0 and n_cons == n_cons0, 'drivers %d nla %d cons %+d' % (n_drv, n_nla, n_cons - n_cons0))
                check('keys_drift_%s' % tag, rep.get('max_drift_deg', 99) <= 2.0 and rep.get('max_pos_drift_pct', 99) <= 0.3,
                      'keys %s/%s frames, drift max %s mean %s deg, pos %s%%' % (rep.get('keys'), rep.get('frames'), rep.get('max_drift_deg'), rep.get('mean_drift_deg'), rep.get('max_pos_drift_pct')))
                check('keys_not_more_than_frames_%s' % tag, 0 < len(kf) <= rep.get('scene_frames', nk),
                      '%d keys (of which %s ground keys on in-between frames) for %d computed / %s timeline frames' % (len(kf), rep.get('ground_keys'), nk, rep.get('scene_frames')))
                check('keys_motion_kept_%s' % tag, rep.get('motion_ratio') is not None and 0.85 <= rep['motion_ratio'] <= 1.05, str(rep.get('motion_ratio')))
                # 用 Blender 真算出来的骨骼（逐帧 frame_set，时间轴上每一帧，含补间帧）量抖动和滑步、每帧网格最低点
                frames = []; zs = []
                sm_ = sorted(ui.STATE.get('bake_smap') or [])
                allf = list(range(int(min(kf)), int(max(kf)) + 1)) if kf else []
                for fr in allf:
                    sc.frame_set(fr); bpy.context.view_layer.update()
                    frames.append({b.name: (np.array(b.head), np.array(b.tail)) for b in ob.pose.bones})
                    zs.append((lowest_world_z(ob) - Z0[RED]) / 1.891)
                m = vmod.motion_metrics(frames, rig_s, ct_s.height, rig_s.world_up, ct_s.rest_min) if len(frames) >= 3 else {}
                m.update(bake_s=round(dt, 1), frames=nk, keyed_frames=len(kf), per_frame_s=round(dt / max(1, nk), 2),
                         minz_max=round(float(np.max(np.abs(zs))) if zs else -1, 5),
                         fb_switches=sum(1 for (fa, ra), (fb_, rb_) in zip(out, out[1:])
                                         if (ra.get('plaus') or {}).get('choice') != (rb_.get('plaus') or {}).get('choice')))
                S['seq'][tag] = m
                if SEQ_RENDER and tag == 'v04' and allf:
                    try:
                        rr = render_seq(ob, rig_s, allf, os.path.join(OUT, 'seq_v04'), Z0[RED])
                        rr.update(fps=sc.render.fps, fps_base=sc.render.fps_base, 
                                  src=[f0, f1, stp])
                        S['seq_render'] = rr
                        check('seq_render', len(rr['frames']) == len(allf), '%d/%d frames in %.0f s' % (len(rr['frames']), len(allf), rr['seconds']))
                    except Exception as e:
                        S['errors'].append(traceback.format_exc()); check('seq_render', False, str(e))
                check('seq_bake_%s' % tag, r == {'FINISHED'} and nk >= 3 and len(kf) >= 2, '%s frames %d keyed %d' % (r, nk, len(kf)))
                save()
            a_, b_ = S['seq'].get('raw', {}), S['seq'].get('v04', {})
            if a_ and b_:
                check('seq_smoother', b_['jitter_mean'] < a_['jitter_mean'], '%.4f -> %.4f' % (a_['jitter_mean'], b_['jitter_mean']))
                check('seq_less_slide', b_['slide_mean'] <= a_['slide_mean'], '%.4f -> %.4f' % (a_['slide_mean'], b_['slide_mean']))
                check('seq_grounded', b_['minz_max'] <= 0.003, '%.5f' % b_['minz_max'])
            if ob.animation_data:
                ob.animation_data_clear()
            bpy.ops.photopose.reset(); props.target = None
        except Exception as e:
            S['errors'].append(traceback.format_exc()); check('seq', False, str(e))

    # ---- 中文路径 / EXIF / 视频 走完整流程
    try:
        def det_of(p, fr=-1):
            r = bpy.ops.photopose.open(filepath=p, frame=fr)
            return r, ui.STATE['det'][ui._key(props)]
        r0, d0 = det_of(photos[0])
        r1, d1 = det_of(cn_photo)
        check('detect_cn_path_same', r1 == {'FINISHED'} and np.abs(d1['kp2d'] - d0['kp2d']).max() < 0.5)
        r2, d2 = det_of(cn_rot)
        hb = d0['bbox'][3] - d0['bbox'][1]
        dd = float(np.median(np.linalg.norm(d2['kp2d'][:17] - d0['kp2d'][:17], axis=1)) / hb)
        check('detect_exif_rotated_same', r2 == {'FINISHED'} and dd < 0.02, '%.4f' % dd)
        r3, d3 = det_of(cn_video, 3)
        check('video_cn_path', r3 == {'FINISHED'} and props.n_frames >= 8, 'frames %d' % props.n_frames)
        bpy.context.view_layer.objects.active = obs[RED]
        props.target = obs[RED]
        check('apply_video_cn', bpy.ops.photopose.apply() == {'FINISHED'}, props.status)
        props.target = None
    except Exception as e:
        S['errors'].append(traceback.format_exc()); check('cn_paths', False, str(e))

    # ---- 出错路径：骨骼被别的约束挡住 → 撤回、不改姿势、说清楚是哪几根
    try:
        ob = obs[BLU2]
        bpy.ops.photopose.open(filepath=photos[0])
        c = ob.pose.bones['tou'].constraints.new('DAMPED_TRACK')     # 头被一个“阻尼追踪”拉向左小腿
        c.target = ob; c.subtarget = 'XIAOTUI_L'
        bpy.context.view_layer.update()
        before = {pb.name: np.array(pb.matrix) for pb in ob.pose.bones}
        bpy.context.view_layer.objects.active = ob; props.target = ob
        msg = ''
        try:
            r = bpy.ops.photopose.apply()
        except RuntimeError as e:
            r = {'CANCELLED'}; msg = str(e)
        msg = msg or props.status
        bpy.context.view_layer.update()
        after = {pb.name: np.array(pb.matrix) for pb in ob.pose.bones}
        unchanged = max(np.abs(after[b] - before[b]).max() for b in before) < 1e-5
        check('blocked_bone_refused', r == {'CANCELLED'} and '头' in msg and unchanged, msg)
        S['blocked_msg'] = msg
        ob.pose.bones['tou'].constraints.remove(c)
        # 手动取消左小腿 → 骨架不完整，给出清楚的提示
        rb.set_manual(ob, {'LeftLeg': ''})
        okr, msg2 = rb.check_rig(ob)
        check('missing_part_message', (not okr) and '左小腿' in msg2, msg2)
        S['missing_msg'] = msg2
        try:
            r = bpy.ops.photopose.apply()
        except RuntimeError as e:
            r = {'CANCELLED'}
        check('missing_part_refused', r == {'CANCELLED'})
        rb.set_manual(ob, None)
        # 手动对应界面：读出来的行
        bpy.ops.photopose.map_edit()
        check('map_ui_rows', len(props.map_items) == len(rm.SLOTS) and props.map_items[0].bone == 'base2', [it.bone for it in props.map_items][:6])
        props.target = None
    except Exception as e:
        S['errors'].append(traceback.format_exc()); check('error_paths', False, str(e))

    # ---- 显卡（DirectML）和 CPU 结果对比
    try:
        avail = ort.get_available_providers()
        S['dml_available'] = 'DmlExecutionProvider' in avail
        if 'DmlExecutionProvider' in avail:
            inf.clear_sessions()
            eg = inf.Estimator(AI.model_path('det'), AI.model_path('pose3d'), prefer_gpu=True)
            if eg.device == 'CPU':       # 没有显卡：试试让 DirectML 用任意设备（包括软件 WARP）
                try:
                    so = ort.SessionOptions(); so.enable_mem_pattern = False; so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
                    for attr, path in (('det', AI.model_path('det')), ('pose', AI.model_path('pose3d'))):
                        sess = ort.InferenceSession(open(path, 'rb').read(), sess_options=so,
                                                    providers=[('DmlExecutionProvider', {'device_filter': 'any'}), 'CPUExecutionProvider'])
                        setattr(eg, attr, sess)
                    S['dml_any_providers'] = eg.pose.get_providers()
                except Exception as e:
                    S['dml_any_error'] = str(e)[:300]
            ec = inf.Estimator(AI.model_path('det'), AI.model_path('pose3d'), prefer_gpu=False)
            S['dml_session_providers'] = eg.pose.get_providers()
            cmp = {}
            for p in photos:
                img = io.read_image(p)
                t = time.time(); rg = eg(img); tg = time.time() - t
                t = time.time(); rc = ec(img); tc = time.time() - t
                hb = rc['bbox'][3] - rc['bbox'][1]
                vis = rc['score'][:23] > 0.3
                d2 = np.linalg.norm(rg['kp2d'][:23] - rc['kp2d'][:23], axis=1)[vis] / hb
                d3 = np.linalg.norm(rg['kp3d'][:23] - rc['kp3d'][:23], axis=1)[vis]
                cmp[os.path.basename(p)] = dict(dev=eg.device, fallback=eg.fallback_reason, max2d=float(d2.max()), med2d=float(np.median(d2)),
                                                max3d=float(d3.max()), t_gpu=round(tg, 2), t_cpu=round(tc, 2))
            S['dml_vs_cpu'] = cmp
            worst = max(v['max2d'] for v in cmp.values())
            S['dml_testable'] = 'DmlExecutionProvider' in eg.pose.get_providers()
            if S['dml_testable']:
                check('dml_vs_cpu_same', worst < 0.01, 'worst body kp diff %.4f of person height; providers %s' % (worst, eg.pose.get_providers()))
            else:   # 没有可用的 DirectML 设备：确认插件干净地退回 CPU，结果和 CPU 一样，状态栏写 CPU
                check('dml_fallback_clean', worst == 0.0 and eg.device == 'CPU' and ui.STATE['last_device'] == 'CPU',
                      'no DirectML device; providers %s; status device %s' % (eg.pose.get_providers(), ui.STATE['last_device']))
        else:
            check('dml_vs_cpu_same', sys.platform != 'win32', 'DmlExecutionProvider not available on ' + sys.platform)
    except Exception as e:
        S['errors'].append(traceback.format_exc()); check('dml_vs_cpu_same', False, str(e))

    # ---- 没有人的图片
    try:
        nop = os.path.join(WORK, '没有人.png')
        im = bpy.data.images.new('np', 320, 240); px = np.zeros((240, 320, 4), np.float32); px[..., 0] = np.linspace(0, 1, 320)[None]; px[..., 3] = 1
        im.pixels = px.ravel(); im.filepath_raw = nop; im.file_format = 'PNG'; im.save()
        ok_np = False
        try:
            bpy.ops.photopose.open(filepath=nop)
            bpy.context.view_layer.objects.active = obs[RED]
            bpy.ops.photopose.apply()
        except RuntimeError as e:
            ok_np = '没找到人' in str(e); S['no_person_msg'] = str(e)
        check('no_person_message', ok_np)
    except Exception as e:
        check('no_person_message', False, str(e))
    try:
        if S['module'].startswith('bl_ext'):
            bpy.ops.preferences.addon_disable(module=S['module'])
        else:
            bpy.ops.preferences.addon_disable(module=S['module'].split('.')[-1])
        check('unregister', not hasattr(bpy.types.Scene, 'photo_pose'))
    except Exception as e:
        check('unregister', False, str(e))


try:
    main()
except Exception:
    S['ok'] = False; S['errors'].append(traceback.format_exc())
save()
print('PP_RESULT', 'OK' if S['ok'] else 'FAIL', sum(1 for v in S['checks'].values() if v[0]), '/', len(S['checks']), flush=True)
