# -*- coding: utf-8 -*-
"""后台：和 bl_test4 视频测试 v04 一样烘焙（110:330:2, smooth .5, foot_lock, density .5, 从时间轴第 1 帧开始），存一个临时 .blend（只留在 runner 上）。
blender -b --factory-startup --python tl_bake.py -- <zip> <骨架.blend> <视频> <out_dir> <baked.blend>"""
import bpy, os, sys, json, time, traceback, importlib
a = sys.argv[sys.argv.index('--') + 1:]
ZIP, RIG, VID, OUT, BAKED = a[:5]
os.makedirs(OUT, exist_ok=True)
S = {'ok': False}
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
except Exception:
    S['error'] = traceback.format_exc()
save()

# ---- 其它测试片段（tests/clips.json）：看不见的腿、坐着的人等。每段单独出 out/<name>/
try:
    import subprocess
    here = os.path.dirname(os.path.abspath(sys.argv[sys.argv.index('--python') + 1]))
    clips = json.load(open(os.path.join(here, 'clips.json'), encoding='utf-8'))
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
