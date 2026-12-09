# -*- coding: utf-8 -*-
"""模拟“v0.1 装过、AI 组件是加载不了的 onnxruntime 1.24.4”的用户升级到 v0.2：
第一次运行：装插件 → 先放进 1.24.4（v0.1 会装的版本）→ 面板检查失败 → 点“准备 AI” → 期待自动换版本；
              如果这次 Blender 里已经加载过旧版，期待提示“重启 Blender”。
第二次运行（参数 second）：只检查 AI 组件能用、能识别一张照片。
blender -b --factory-startup --python upgrade_test.py -- <插件zip> <输出目录> <照片> [second]"""
import bpy, os, sys, json, time, traceback, subprocess

a = sys.argv[sys.argv.index('--') + 1:]
ZIP, OUT, PHOTO = a[:3]
SECOND = len(a) > 3 and a[3] == 'second'
os.makedirs(OUT, exist_ok=True)
S = {'blender': bpy.app.version_string, 'second': SECOND}
fn = os.path.join(OUT, 'upgrade_%s.json' % ('2' if SECOND else '1'))
try:
    if not SECOND:
        bpy.ops.extensions.package_install_files(filepath=ZIP, repo='user_default', enable_on_install=True)
    m = [n for n in sys.modules if n.endswith('photo_pose.setup_ai')]
    if not m:
        bpy.ops.preferences.addon_enable(module='bl_ext.user_default.photo_pose')
        m = [n for n in sys.modules if n.endswith('photo_pose.setup_ai')]
    AI = sys.modules[m[0]]
    ui = sys.modules[m[0].replace('setup_ai', 'ui')]
    if not SECOND:
        py = AI._python_exe(); tgt = AI.deps_dir()
        r = subprocess.run([py, '-m', 'pip', 'install', '--no-deps', '--target', tgt, 'onnxruntime-directml==1.24.4' if sys.platform == 'win32' else 'onnxruntime==1.24.4', AI._cv_package(), '-q'],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        S['preinstall_rc'] = r.returncode
        S['first_check'] = AI.deps_ok()            # 面板第一次画的时候会做的检查
        bpy.ops.photopose.setup()
        while AI.JOB['running']:
            time.sleep(1)
        S['setup_error'] = AI.JOB['error']; S['probe'] = AI.JOB.get('probe'); S['ort_pkg'] = AI.JOB.get('ort_pkg')
        S['deps_ok_after'] = AI.deps_ok()
    else:
        S['deps_ok'] = AI.deps_ok()
        import onnxruntime
        S['ort'] = onnxruntime.__version__
        bpy.ops.photopose.setup()
        while AI.JOB['running']:
            time.sleep(1)
        S['setup_error'] = AI.JOB['error']
        r = bpy.ops.photopose.open(filepath=PHOTO)
        det = ui.STATE['det'][ui._key(bpy.context.scene.photo_pose)]
        S['detect'] = dict(r=list(r), n_people=int(det['n_people']), device=ui.STATE['last_device'])
except Exception:
    S['error'] = traceback.format_exc()
with open(fn, 'w', encoding='utf-8') as fh:
    json.dump(S, fh, ensure_ascii=False, indent=1, default=str)
print('UPGRADE_DONE', flush=True)
