# -*- coding: utf-8 -*-
"""后台：和 bl_test4 视频测试 v04 一样烘焙（110:330:2, smooth .5, foot_lock, density .5, 从时间轴第 1 帧开始），存一个临时 .blend（只留在 runner 上）。
blender -b --factory-startup --python tl_bake.py -- <zip> <骨架.blend> <视频> <out_dir> <baked.blend>"""
import bpy, os, sys, json, time, traceback, importlib, math, hashlib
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
        # ---- 小人文件只当“人物库”：只读，记下每个小人带哪些物体，然后新建空文件/新场景，把要用的小人复制进来（小人文件本身不保存、不改）
        rig_sha0 = hashlib.sha256(open(RIG, 'rb').read()).hexdigest()
        LIB = MU.get('lib_order', ['红人骨骼控制器', '蓝人骨骼控制器', '绿人骨骼控制器', '黄人骨骼控制器'])
        bpy.ops.wm.open_mainfile(filepath=RIG)
        def family(a0):
            fam = {a0}; ch = True
            while ch:
                ch = False
                for o in bpy.data.objects:
                    if o in fam:
                        continue
                    if o.parent in fam or any(m.type == 'ARMATURE' and m.object in fam for m in getattr(o, 'modifiers', [])):
                        fam.add(o); ch = True
            return [o.name for o in fam]
        FAM = {n: family(bpy.data.objects[n]) for n in LIB if n in bpy.data.objects}
        R_['library'] = FAM
        # 出场顺序：先出场的先拿红，然后蓝、绿、黄；同一帧一起出场的按画面从左到右
        def first_seen(item):
            f0 = min(item[1]); bb = item[1][f0]['bbox']
            return (f0, float(bb[0] + bb[2]) / 2)
        order = [k for k, _ in sorted(T['chars'].items(), key=first_seen)]
        ASSIGN = {old: LIB[i] for i, old in enumerate(order)}
        R_['assign'] = ASSIGN; R_['appear'] = {old: first_seen((old, T['chars'][old])) for old in order}
        T['chars'] = {ASSIGN[k]: v for k, v in T['chars'].items()}
        LEGS = {ASSIGN[k]: v for k, v in MU.get('legs', {}).items() if k in ASSIGN}
        PL_ = importlib.import_module(mod + '.pipeline')
        R_['cross_filtered'] = {}
        for f_ in T['frames']:
            fr_ = {a_: d_[f_] for a_, d_ in T['chars'].items() if f_ in d_}
            for a_, j_ in PL_.cross_person_filter(fr_).items():
                R_['cross_filtered'][a_] = R_['cross_filtered'].get(a_, 0) + len(j_)
        bpy.ops.wm.read_homefile(use_empty=True)
        if not hasattr(bpy.types.Scene, 'photo_pose'):
            import addon_utils
            addon_utils.enable(mod, default_set=True)
        ui = importlib.import_module(mod + '.ui')
        sc = bpy.context.scene
        sc.name = MU['name'] + ' 镜头'
        need = [n for arm in T['chars'] for n in FAM[arm]]
        with bpy.data.libraries.load(RIG, link=False) as (src, dst):
            dst.objects = [n for n in src.objects if n in need]
        R_['appended'] = {}
        for arm in T['chars']:
            col = bpy.data.collections.new(arm.replace('骨骼控制器', ''))
            sc.collection.children.link(col)
            for n in FAM[arm]:
                o = bpy.data.objects.get(n)
                if o is not None and not o.users_collection:
                    col.objects.link(o)
            R_['appended'][arm] = [o.name for o in col.objects]
        # 每个小人沿 X 排开，不叠在一起（排开的顺序 = 画面里从左到右）
        xs = sorted(T['chars'], key=lambda k: R_['appear'][[o for o, n in ASSIGN.items() if n == k][0]][1])
        for i, arm in enumerate(xs):
            bpy.data.objects[arm].location.x = (i - (len(xs) - 1) / 2) * 1.2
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
                                     legs_by_shot={int(k): v for k, v in LEGS.get(arm, {}).items()})
            rep = dict(job.get('report') or {})
            rep['secs'] = round(time.time() - t, 1); rep['frames_with_person'] = len(dets)
            R_['chars'][arm] = rep
            json.dump(R_, open(os.path.join(od, 'multi_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
        sfps = 30.0
        smap = {f: 1 + int(round(f - min(T['frames']))) for f in T['frames']}
        R_['smap0'] = smap[min(T['frames'])]
        # ---- 对照视频检查：把插好关键帧后的小人关节投回镜头画面，和视频里看得见的关节比（只用看得见的，量的是动作对不对）
        S_ = importlib.import_module(mod + '.solver'); RB = importlib.import_module(mod + '.rig_bpy')
        J = [('LeftArm', 'h', S_.LSH), ('RightArm', 'h', S_.RSH), ('LeftArm', 't', S_.LELB), ('RightArm', 't', S_.RELB),
             ('LeftForeArm', 't', S_.LWRI), ('RightForeArm', 't', S_.RWRI), ('LeftUpLeg', 'h', S_.LHIP), ('RightUpLeg', 'h', S_.RHIP),
             ('LeftUpLeg', 't', S_.LKNE), ('RightUpLeg', 't', S_.RKNE), ('LeftLeg', 't', S_.LANK), ('RightLeg', 't', S_.RANK)]
        CHK = {}
        for arm, dets in T['chars'].items():
            ob = bpy.data.objects[arm]; rig, _p = RB.read_rig(ob)
            jj = [(rig.real(lg), ht, k) for lg, ht, k in J if rig.has(lg)]
            per = {}
            for f in sorted(dets):
                d = dets[f]; sc.frame_set(smap[f])
                fwd = (ob.matrix_world.to_3x3() @ Vector((0, -1, 0))).normalized()
                v = -fwd; v.z = 0; v.normalize(); right = v.cross(Vector((0, 0, 1)))
                A = []; B = []; Ball = []
                for bn, ht, k in jj:
                    pb = ob.pose.bones[bn]
                    p = ob.matrix_world @ (pb.head if ht == 'h' else pb.tail)
                    Ball.append([float(p.dot(right)), float(-p.z), k])
                    if d['score'][k] >= 0.3:
                        A.append(Ball[-1][:2]); B.append(list(map(float, d['kp2d'][k][:2])))
                if len(A) < 3:
                    continue
                A = np.array(A); Bk = np.array(B)
                hgt = float(d['bbox'][3] - d['bbox'][1])
                def fit(A_):
                    ma, mb = A_.mean(0), Bk.mean(0); a_, b_ = A_ - ma, Bk - mb
                    s_ = float(np.sum(a_ * b_) / max(1e-12, np.sum(a_ * a_))); t_ = mb - s_ * ma
                    return s_, t_, np.linalg.norm(s_ * A_ + t_ - Bk, axis=1) / hgt
                s_, t_, e = fit(A)
                Am = A * np.array([-1, 1]); _s2, _t2, em = fit(Am)
                proj = {int(k): [round(float(s_ * x + t_[0]), 1), round(float(s_ * y + t_[1]), 1)] for x, y, k in Ball}
                per[f] = dict(err=round(float(e.mean()), 4), err_max=round(float(e.max()), 4), mirror_err=round(float(em.mean()), 4),
                              n=len(A), shot=T['shot_of'].get(f), proj=proj,
                              head_fwd=([round(x, 3) for x in ((ob.matrix_world.to_3x3() @ ob.pose.bones[rig.real('Head')].matrix.to_3x3() @ ob.data.bones[rig.real('Head')].matrix_local.to_3x3().inverted()) @ Vector((0, -1, 0)))] if rig.has('Head') else None),
                              det={int(k): [round(float(d['kp2d'][k][0]), 1), round(float(d['kp2d'][k][1]), 1), round(float(d['score'][k]), 2)] for _b, _h, k in jj})
            CHK[arm] = per
            es = np.array([p['err'] for p in per.values()]) if per else np.zeros(1)
            R_['chars'][arm]['check'] = dict(mean=round(float(es.mean()), 4), p90=round(float(np.percentile(es, 90)), 4),
                                             worst=sorted(((p['err'], f) for f, p in per.items()), reverse=True)[:8],
                                             mirrored_better=sum(1 for p in per.values() if p['mirror_err'] < p['err'] * 0.7))
        json.dump(CHK, open(os.path.join(od, 'check.json'), 'w', encoding='utf-8'), default=str)
        # ---- 电影机位：相机放在原点朝 +Y（和解姿势时的“镜头”同向），每个小人按演员在画面里的位置和大小摆到对应的深度
        W0, H0 = 1920.0, 1080.0
        cam_d = bpy.data.cameras.new('电影机位'); cam = bpy.data.objects.new('电影机位', cam_d); sc.collection.objects.link(cam)
        cam_d.sensor_fit = 'HORIZONTAL'; cam_d.sensor_width = 36.0; cam_d.lens = 35.0
        cam.location = (0, 0, 0); cam.rotation_euler = (math.radians(90), 0, 0); sc.camera = cam
        FPX = W0 * cam_d.lens / cam_d.sensor_width
        R_['place'] = {}
        for arm, dets in T['chars'].items():
            ob = bpy.data.objects[arm]; rig, _p = RB.read_rig(ob)
            la, ra = ob.pose.bones[rig.real('LeftArm')], ob.pose.bones[rig.real('RightArm')]
            wfig = (ob.matrix_world.to_3x3() @ (ob.data.bones[la.name].head_local - ob.data.bones[ra.name].head_local)).length
            ob.location = (0, 0, 0); ob.rotation_euler = (0, 0, 0)
            raw = {}; ztor = {}
            for f in sorted(dets):
                d = dets[f]; k = np.asarray(d['kp2d'], float); s_ = np.asarray(d['score'], float)
                if min(s_[5], s_[6]) < 0.3:
                    continue
                sc.frame_set(smap[f])
                pl = ob.matrix_world @ la.head; pr_ = ob.matrix_world @ ra.head
                v = pl - pr_; cosx = abs(v.x) / max(1e-6, v.length)
                wpx = float(np.hypot(*(k[5] - k[6]))) / max(0.35, cosx)
                mid = (k[5] + k[6]) / 2
                edge = min(k[5][0], k[6][0]) < 0.03 * W0 or max(k[5][0], k[6][0]) > 0.97 * W0
                zok = (not edge) and cosx > 0.5
                zv = FPX * wfig / max(5.0, wpx) if zok else None
                # 髋看得见（不贴底边）时优先用躯干长度定深度：躯干长短不随转身变，侧身也能用
                if min(s_[11], s_[12]) >= 0.3 and max(k[11][1], k[12][1]) < 0.96 * H0 and rig.has('LeftUpLeg') and rig.has('RightUpLeg'):
                    hl = ob.matrix_world @ ob.pose.bones[rig.real('LeftUpLeg')].head; hr = ob.matrix_world @ ob.pose.bones[rig.real('RightUpLeg')].head
                    t3 = (pl + pr_) / 2 - (hl + hr) / 2
                    tfig = math.hypot(t3.x, t3.z)
                    tpx = float(np.hypot(*(mid - (k[11] + k[12]) / 2)))
                    if tpx > 20 and tfig > 1e-4:
                        ztor[f] = FPX * tfig / tpx
                raw[f] = (float(mid[0]), float(mid[1]), zv, (pl + pr_) / 2)
            fl = sorted(raw)
            keyed = 0
            for i, f in enumerate(fl):
                same = [g for g in fl[max(0, i - 6): i + 7] if T['shot_of'].get(g) == T['shot_of'].get(f)]
                zs = [ztor[g] for g in fl if T['shot_of'].get(g) == T['shot_of'].get(f) and g in ztor]
                if len(zs) < 3:
                    zs = [raw[g][2] for g in fl if T['shot_of'].get(g) == T['shot_of'].get(f) and raw[g][2] is not None]
                if not zs:
                    zs = [raw[g][2] for g in fl if raw[g][2] is not None] or [3.0]
                Z = float(np.median(zs))   # 一个镜头里深度取中位数：肩宽会因转身/出画变，不能逐帧信
                u = float(np.mean([raw[g][0] for g in same[max(0, len(same)//2 - 2): len(same)//2 + 3]]))
                vv = float(np.mean([raw[g][1] for g in same[max(0, len(same)//2 - 2): len(same)//2 + 3]]))
                first_or_last = (i == 0 or i == len(fl) - 1 or T['shot_of'].get(fl[i - 1]) != T['shot_of'].get(f)
                                 or T['shot_of'].get(fl[i + 1]) != T['shot_of'].get(f))
                if not (first_or_last or i % 3 == 0):
                    continue
                tgt = Vector(((u - W0 / 2) / FPX * Z, Z, -(vv - H0 / 2) / FPX * Z))
                ob.location = tgt - raw[f][3]
                ob.keyframe_insert('location', frame=smap[f]); keyed += 1
            for fc in ob.animation_data.action.fcurves if hasattr(ob.animation_data.action, 'fcurves') else []:
                if fc.data_path == 'location':
                    for kp_ in fc.keyframe_points:
                        kp_.interpolation = 'BEZIER'
            R_['place'][arm] = dict(wfig=round(wfig, 3), keys=keyed, Z=[None if raw[f][2] is None else round(raw[f][2], 2) for f in fl[::20]])
        R_['rig_unchanged'] = hashlib.sha256(open(RIG, 'rb').read()).hexdigest() == rig_sha0
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(od, MU['name'] + '_三人关键帧.blend'), copy=True)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(os.path.dirname(BAKED), MU['name'] + '_multi.blend'))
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
        sc.render.engine = 'BLENDER_WORKBENCH'
        sc.display.shading.light = 'STUDIO'; sc.display.shading.color_type = 'MATERIAL'
        sc.render.film_transparent = True
        sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 960, 540, 100
        sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'
        cam_d.clip_end = 1000.0
        for o in sc.objects:
            if o.type == 'MESH':
                o.hide_render = False
        rd = os.path.join(od, 'render'); os.makedirs(rd, exist_ok=True)
        R_['frame_range'] = [sc.frame_start, sc.frame_end]
        R_['nla'] = {a.name: [t.name for t in a.animation_data.nla_tracks] if a.animation_data else None for a in arms}
        n = 0
        for f in T['render_frames'][::2]:
            sc.frame_set(smap[f])
            sc.render.filepath = os.path.join(rd, 'v_%04d.png' % f)
            bpy.ops.render.render(write_still=True); n += 1
        R_['rendered'] = n
        R_['ok'] = True
    except Exception:
        R_['error'] = traceback.format_exc()
    json.dump(R_, open(os.path.join(od, 'multi_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
