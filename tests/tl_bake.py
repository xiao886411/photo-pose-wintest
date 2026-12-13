# -*- coding: utf-8 -*-
"""后台：和 bl_test4 视频测试 v04 一样烘焙（110:330:2, smooth .5, foot_lock, density .5, 从时间轴第 1 帧开始），存一个临时 .blend（只留在 runner 上）。
blender -b --factory-startup --python tl_bake.py -- <zip> <骨架.blend> <视频> <out_dir> <baked.blend>"""
import bpy, os, sys, json, time, traceback, importlib
a = sys.argv[sys.argv.index('--') + 1:]
ZIP, RIG, VID, OUT, BAKED = a[:5]
os.makedirs(OUT, exist_ok=True)
S = {'ok': False}
HERE = os.path.dirname(os.path.abspath(sys.argv[sys.argv.index('--python') + 1]))
try:
    PLAN = json.load(open(os.path.join(HERE, 'plan.json'), encoding='utf-8'))
except Exception:
    PLAN = {}
def save():
    json.dump(S, open(os.path.join(OUT, 'bake_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
try:
    if hasattr(bpy.ops, 'extensions') and hasattr(bpy.ops.extensions, 'package_install_files'):
        bpy.ops.extensions.package_install_files(filepath=ZIP, repo='user_default', enable_on_install=True)
    else:
        bpy.ops.preferences.addon_install(filepath=ZIP, overwrite=True); bpy.ops.preferences.addon_enable(module='photo_pose')
    mod = [n for n in sys.modules if n.endswith('photo_pose') and hasattr(sys.modules[n], 'register')][0]
    ui = sys.modules[mod + '.ui']; AI = sys.modules[mod + '.setup_ai']
    bpy.ops.photopose.setup()
    while AI.JOB['running']:
        time.sleep(1)
    S['setup_error'] = AI.JOB['error']
    if not PLAN.get('main', True):
        raise StopIteration
    bpy.ops.wm.open_mainfile(filepath=RIG)
    sc = bpy.context.scene; props = sc.photo_pose
    ob = bpy.data.objects['红人骨骼控制器']
    bpy.ops.photopose.open(filepath=VID, frame=110)
    for o in bpy.context.selected_objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True); props.target = ob
    if ob.animation_data:
        ob.animation_data_clear()
    bpy.ops.photopose.reset()
    sc.frame_set(1)
    props.bake_start, props.bake_end, props.bake_step = 110, 330, 2
    props.smooth = 0.5; props.foot_lock = True; props.key_density = 0.5
    os.environ['PHOTOPOSE_DUMP'] = os.path.join(OUT, 'kr_dump.npz')
    t = time.time(); r = bpy.ops.photopose.bake_video(); S['bake_s'] = round(time.time() - t, 1)
    S['result'] = str(r)
    S['report'] = dict(ui.STATE.get('bake_report') or {})
    S['smap'] = {str(k): v for k, v in sorted((ui.STATE.get('bake_smap') or {}).items())} if isinstance(ui.STATE.get('bake_smap'), dict) else sorted(ui.STATE.get('bake_smap') or [])
    act = ob.animation_data.action
    fcs = []
    try: fcs = list(act.fcurves)
    except Exception: pass
    if not fcs:
        for ly in act.layers:
            for st in ly.strips:
                for cb in st.channelbags:
                    fcs += list(cb.fcurves)
    kf = sorted({int(round(k.co[0])) for fc in fcs for k in fc.keyframe_points})
    from collections import Counter
    S['key_types_fcurve'] = dict(Counter(k.type for fc in fcs for k in fc.keyframe_points))
    S['handle_types'] = dict(Counter(k.handle_left_type for fc in fcs for k in fc.keyframe_points))
    S['keyed_frames'] = kf; S['n_fcurves'] = len(fcs); S['n_bones'] = len(ob.pose.bones)
    S['fps'] = [sc.render.fps, sc.render.fps_base]
    sc.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=BAKED, copy=True)
    S['ok'] = True
    try:      # 和原视频并排对比用：另起一个 Blender 渲染红人每一帧（工作流文件改不了，就在这里调）
        import subprocess
        rs = os.path.join(os.path.dirname(os.path.abspath(sys.argv[sys.argv.index('--python') + 1])), 'tl_render.py')
        t = time.time()
        with open(os.path.join(OUT, 'render_log.txt'), 'w', encoding='utf-8') as lg:
            subprocess.run([bpy.app.binary_path, '-b', BAKED, '--python', rs, '--', OUT, '1', str(max(kf)), 'back'],
                           stdout=lg, stderr=subprocess.STDOUT, timeout=1500)
        S['render_s'] = round(time.time() - t, 1)
    except Exception as e:
        S['render_error'] = repr(e)
except StopIteration:
    S['ok'] = True; S['skipped_main'] = True
except Exception:
    S['error'] = traceback.format_exc()
save()

# ---- 其它测试片段（tests/clips.json）：看不见的腿、坐着的人等。每段单独出 out/<name>/
try:
    import subprocess
    here = os.path.dirname(os.path.abspath(sys.argv[sys.argv.index('--python') + 1]))
    clips = json.load(open(os.path.join(here, 'clips.json'), encoding='utf-8')) if PLAN.get('clips', True) else []
except Exception:
    clips = []
for c in clips:
    C = {'name': c['name'], 'expect': c.get('expect')}
    od = os.path.join(OUT, c['name']); os.makedirs(od, exist_ok=True)
    try:
        vp = os.path.join(os.path.dirname(VID), c['name'] + '.mp4')
        subprocess.run(['curl.exe', '-sL', '-A', 'Mozilla/5.0', '-o', vp, c['url']], timeout=600)
        C['video_bytes'] = os.path.getsize(vp)
        bpy.ops.wm.open_mainfile(filepath=RIG)
        sc = bpy.context.scene; props = sc.photo_pose
        ob = bpy.data.objects['红人骨骼控制器']
        bpy.ops.photopose.open(filepath=vp, frame=c['start'])
        for o in bpy.context.selected_objects:
            o.select_set(False)
        bpy.context.view_layer.objects.active = ob; ob.select_set(True); props.target = ob
        if ob.animation_data:
            ob.animation_data_clear()
        bpy.ops.photopose.reset()
        sc.frame_set(1)
        props.person = c.get('person', 1)
        props.bake_start, props.bake_end, props.bake_step = c['start'], c['end'], c.get('step', 2)
        props.smooth = 0.5; props.foot_lock = True; props.key_density = 0.5
        os.environ['PHOTOPOSE_DUMP'] = os.path.join(od, 'kr_dump.npz')
        t = time.time(); r = bpy.ops.photopose.bake_video(); C['bake_s'] = round(time.time() - t, 1)
        C['result'] = str(r)
        C['report'] = dict(ui.STATE.get('bake_report') or {})
        C['status'] = props.status
        bk = os.path.join(os.path.dirname(BAKED), c['name'] + '.blend')
        bpy.ops.wm.save_as_mainfile(filepath=bk, copy=True)
        last = int(C['report'].get('scene_frames') or 1)
        with open(os.path.join(od, 'render_log.txt'), 'w', encoding='utf-8') as lg:
            subprocess.run([bpy.app.binary_path, '-b', bk, '--python', os.path.join(here, 'tl_render.py'), '--', od, '1',
                            str(last), c.get('view', 'front')], stdout=lg, stderr=subprocess.STDOUT, timeout=1500)
        C['ok'] = True
    except Exception:
        C['error'] = traceback.format_exc()
    json.dump(C, open(os.path.join(od, 'bake_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)


# ---- 多人：先“普查”——每一帧画面里所有人的框和关键点（不摆姿），用来分镜头、跟踪、认人
def _decrypt_asset(name, out_path):
    import hashlib, subprocess
    key = hashlib.sha256(open(RIG, 'rb').read()).hexdigest()
    enc = out_path + '.enc'
    subprocess.run(['curl.exe', '-sL', '-o', enc, 'https://github.com/xiao886411/photo-pose-wintest/releases/download/testdata/' + name], timeout=600)
    r = subprocess.run([r'C:\Program Files\Git\usr\bin\openssl.exe', 'enc', '-d', '-aes-256-cbc', '-pbkdf2', '-iter', '200000',
                        '-in', enc, '-out', out_path, '-pass', 'pass:' + key], capture_output=True)
    os.remove(enc)
    return r.returncode

SV = PLAN.get('survey')
if SV:
    R_ = {'name': SV['name']}
    od = os.path.join(OUT, SV['name']); os.makedirs(od, exist_ok=True)
    try:
        import pickle, numpy as np
        vp = os.path.join(os.path.dirname(VID), SV['name'] + '.mp4')
        R_['decrypt_rc'] = _decrypt_asset(SV['asset'], vp)
        bpy.ops.wm.open_mainfile(filepath=RIG)
        R_['armatures'] = [o.name for o in bpy.data.objects if o.type == 'ARMATURE']
        import importlib
        inf = importlib.import_module(mod + '.infer'); imgio = importlib.import_module(mod + '.imgio'); ui = importlib.import_module(mod + '.ui')
        est = ui.get_estimator()
        n, fps = imgio.video_info(vp)
        R_['n'] = n; R_['fps'] = fps
        frames = {}
        t = time.time()
        for f in range(SV.get('start', 0), min(n, SV.get('end', n)), SV.get('step', 2)):
            img = imgio.read_video_frame(vp, f)
            boxes = inf.detect_people(est.det, img, score_thr=0.3)
            people = []
            for b in boxes[:SV.get('max_people', 5)]:
                if (b[2] - b[0]) * (b[3] - b[1]) < 0.01 * img.shape[0] * img.shape[1]:
                    continue
                r = inf.pose3d(est.pose, img, b)
                people.append(dict(bbox=np.array(b[:5], float), kp2d=r['kp2d'].astype(np.float32), kp3d=r['kp3d'].astype(np.float32),
                                   score=r['score'].astype(np.float32), crop_scale=r['crop_scale'], crop_center=r['crop_center']))
            frames[f] = dict(people=people, img_wh=(img.shape[1], img.shape[0]))
        R_['survey_s'] = round(time.time() - t, 1)
        pickle.dump(frames, open(os.path.join(od, 'survey.pkl'), 'wb'))
        R_['ok'] = True
    except Exception:
        R_['error'] = traceback.format_exc()
    json.dump(R_, open(os.path.join(od, 'survey_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)

# ---- 多人：按认好的人分别烘焙到不同角色上（同一个场景），再按镜头机位渲染对比图
MU = PLAN.get('multi')
if MU:
    R_ = {'name': MU['name'], 'chars': {}}
    od = os.path.join(OUT, MU['name']); os.makedirs(od, exist_ok=True)
    try:
        import pickle, importlib, hashlib, subprocess, numpy as np
        from mathutils import Vector
        ui = importlib.import_module(mod + '.ui')
        vp = os.path.join(os.path.dirname(VID), MU['name'] + '.mp4')
        R_['decrypt_rc'] = _decrypt_asset(MU['asset'], vp)
        key = hashlib.sha256(open(RIG, 'rb').read()).hexdigest()
        tp = os.path.join(os.path.dirname(VID), MU['name'] + '_tracks.pkl')
        subprocess.run([r'C:\Program Files\Git\usr\bin\openssl.exe', 'enc', '-d', '-aes-256-cbc', '-pbkdf2', '-iter', '200000',
                        '-in', os.path.join(HERE, MU['tracks']), '-out', tp, '-pass', 'pass:' + key], check=True)
        T = pickle.load(open(tp, 'rb'))
        for dets in T['chars'].values():
            for p_ in dets.values():
                for k_ in ('kp2d', 'kp3d', 'score', 'bbox', 'crop_center'):
                    p_[k_] = np.asarray(p_[k_], float)
                p_['crop_scale'] = np.asarray(p_['crop_scale'], float) if isinstance(p_['crop_scale'], list) else p_['crop_scale']           # {'shot_of': {f: shot}, 'chars': {arm_name: {f: det}}, 'frames': [...], 'cams': {shot: 'front'|'back'}}
        bpy.ops.wm.open_mainfile(filepath=RIG)
        sc = bpy.context.scene
        sc.render.fps = 30; sc.render.fps_base = 1.0
        sc.frame_start = 1; sc.frame_end = 1 + max(T['frames']) - min(T['frames']) + 5
        props = sc.photo_pose
        bpy.ops.photopose.open(filepath=vp, frame=10)
        props.bake_start, props.bake_end, props.bake_step = min(T['frames']), max(T['frames']), 2
        for k, v in MU.get('props', {}).items():
            setattr(props, k, v)
        for arm, dets in T['chars'].items():
            ob = bpy.data.objects[arm]
            for o in bpy.context.selected_objects:
                o.select_set(False)
            bpy.context.view_layer.objects.active = ob; ob.select_set(True); props.target = ob
            if ob.animation_data:
                ob.animation_data_clear()
            bpy.ops.photopose.reset()
            sc.frame_set(1); sc.frame_current = 1
            t = time.time()
            job = ui.bake_with_track(bpy.context, props, ob, dets, T['shot_of'], T['frames'],
                                     legs_by_shot={int(k): v for k, v in MU.get('legs', {}).get(arm, {}).items()})
            rep = dict(job.get('report') or {})
            rep['secs'] = round(time.time() - t, 1); rep['frames_with_person'] = len(dets)
            R_['chars'][arm] = rep
            json.dump(R_, open(os.path.join(od, 'multi_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
        sfps = 30.0
        smap = {f: 1 + int(round(f - min(T['frames']))) for f in T['frames']}
        R_['smap0'] = smap[min(T['frames'])]
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.path.dirname(BAKED), MU['name'] + '_multi.blend'))
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(od, MU['name'] + '_multi.blend'), copy=True)
        bpy.ops.wm.save_as_mainfile(filepath=BAKED, copy=True)   # 让后面的界面截图步骤有文件可开，不空等
        import math as _m
        R_['fc_nan'] = {a_: sum(1 for fc in bpy.data.objects[a_].animation_data.action.fcurves for k in fc.keyframe_points if not _m.isfinite(k.co[1])) if bpy.data.objects[a_].animation_data and bpy.data.objects[a_].animation_data.action and hasattr(bpy.data.objects[a_].animation_data.action, 'fcurves') else 'n/a' for a_ in T['chars']}
        R_['key_x'] = {a_: sorted({round(k.co[0]) for fc in bpy.data.objects[a_].animation_data.action.fcurves for k in fc.keyframe_points}) if bpy.data.objects[a_].animation_data and bpy.data.objects[a_].animation_data.action and hasattr(bpy.data.objects[a_].animation_data.action, 'fcurves') else 'n/a' for a_ in T['chars']}
        # 渲染：每个角色单独一张（只显示它），相机正对它（电影机位≈角色正前方，因为姿势是相对镜头解的）
        arms = [bpy.data.objects[a] for a in T['chars']]
        def meshes_of(a):
            return [c for c in bpy.data.objects if c.type == 'MESH' and (c.parent == a or any(m.type == 'ARMATURE' and m.object == a for m in c.modifiers))]
        R_['meshes'] = {a.name: [m.name for m in meshes_of(a)] for a in arms}
        # 原文件里身体模块自带的显示/隐藏动画（不是我们插的），只在渲染对比时临时停掉，已保存的 .blend 不改
        R_['mesh_anim'] = {}
        for a in arms:
            for m in meshes_of(a):
                ad = m.animation_data
                if ad:
                    paths = []
                    try:
                        for fc in ad.action.fcurves: paths.append(fc.data_path)
                    except Exception:
                        pass
                    try:
                        for dr in ad.drivers: paths.append('driver:' + dr.data_path)
                    except Exception:
                        pass
                    R_['mesh_anim'][m.name] = paths
                    for dr in list(ad.drivers): dr.mute = True
                    ad.action = None
                m.hide_viewport = False; m.hide_render = False
                try: m.hide_set(False)
                except Exception: pass
        cam_d = bpy.data.cameras.new('cmp'); cam = bpy.data.objects.new('cmp', cam_d); sc.collection.objects.link(cam)
        cam_d.lens = 50; sc.camera = cam
        sc.render.engine = 'BLENDER_WORKBENCH'
        sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 300, 450, 100
        sc.render.image_settings.file_format = 'JPEG'
        rd = os.path.join(od, 'render'); os.makedirs(rd, exist_ok=True)
        R_['root'] = {}
        R_['frame_range'] = [sc.frame_start, sc.frame_end]
        R_['nla'] = {a.name: [t.name for t in a.animation_data.nla_tracks] if a.animation_data else None for a in arms}
        n = 0
        for ci, a in enumerate(arms):
            mine = set(meshes_of(a))
            for o in sc.objects:
                if o.type == 'MESH':
                    o.hide_render = o not in mine
            fwd = (a.matrix_world.to_3x3() @ Vector((0, -1, 0))).normalized()
            for f in T['render_frames'][::2]:
                sc.frame_set(smap[f])
                dg = bpy.context.evaluated_depsgraph_get()
                pts = [m.evaluated_get(dg).matrix_world @ Vector(c) for m in mine for c in m.evaluated_get(dg).bound_box]
                lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
                hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
                ctr = (lo + hi) / 2; h = max(hi.z - lo.z, 0.5)
                R_['root'].setdefault(a.name, {})[f] = [round(v, 3) for v in ctr] + [round(lo.z, 3)]
                if f in T['render_frames'][::40]:
                    import math as _m
                    bad = [pb.name for pb in a.pose.bones if any(not _m.isfinite(x) for r in pb.matrix for x in r)]
                    sc_ = [round(x, 3) for x in a.matrix_world.to_scale()]
                    hid = [m.name for m in mine if m.hide_render or m.hide_get() or not m.visible_get()]
                    nv = sum(len(m.evaluated_get(dg).data.vertices) for m in mine)
                    b2 = a.pose.bones.get('base2')
                    R_.setdefault('diag', {}).setdefault(a.name, {})[f] = dict(sf=sc.frame_current, nan_bones=bad[:6], scale=sc_, hidden=hid, nv=nv,
                        base2=[round(x, 3) for x in b2.location] + [round(x, 3) for x in b2.rotation_quaternion] if b2 else None,
                        lo=[round(x, 3) for x in lo], hi=[round(x, 3) for x in hi])
                d = fwd   # 相机放在角色正前方（之前放到了背后，看起来左右反了）
                cam.location = ctr + d * 2.0 * 1.8 * 2 + Vector((0, 0, 0.3))
                cam.rotation_euler = (ctr - cam.location).normalized().to_track_quat('-Z', 'Y').to_euler()
                sc.render.filepath = os.path.join(rd, 'c%d_%04d.jpg' % (ci, f))
                bpy.ops.render.render(write_still=True); n += 1
        R_['rendered'] = n
        R_['ok'] = True
    except Exception:
        R_['error'] = traceback.format_exc()
    json.dump(R_, open(os.path.join(od, 'multi_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
