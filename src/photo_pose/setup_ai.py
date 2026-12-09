# -*- coding: utf-8 -*-
"""首次使用：安装 AI 组件（onnxruntime + opencv，装到用户目录，不动 Blender 自带的 Python）
和下载模型（约 390 MB，断点续传，校验 sha256）。全部在后台线程里跑，进度写进 JOB。"""
import os
import sys
import hashlib
import subprocess
import threading
import time
import zipfile

JOB = dict(running=False, stage='', progress=0.0, msg='', error='', done=False)

PIP_INDEX = {
    'CN': ['https://pypi.tuna.tsinghua.edu.cn/simple', 'https://mirrors.aliyun.com/pypi/simple', 'https://pypi.org/simple'],
    'OFFICIAL': ['https://pypi.org/simple', 'https://pypi.tuna.tsinghua.edu.cn/simple'],
}

MODELS = {
    'det': dict(file='yolox_tiny_humanart.onnx', size=20283006,
                sha256='ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250',
                zip_member='end2end.onnx', zip_size=18887737,
                urls=['https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip']),
    'pose3d': dict(file='rtmw3d-x_cocktail14_384x288.onnx', size=369330857,
                   sha256='4a289c0e99d47eb595e99679d9d4a2d1def1b4241f9adcbafba44b9ff585ebcd',
                   urls_cn=['https://hf-mirror.com/Soykaf/RTMW3D-x/resolve/main/onnx/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx'],
                   urls=['https://huggingface.co/Soykaf/RTMW3D-x/resolve/main/onnx/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx']),
}


# ---------------------------------------------------------------- 目录
def data_dir():
    d = None
    try:
        import bpy
        try:
            d = bpy.utils.extension_path_user(__package__, path='', create=True)
        except Exception:
            d = bpy.utils.user_resource('DATAFILES', path='photo_pose', create=True)
    except Exception:
        pass
    if not d:
        d = os.path.join(os.path.expanduser('~'), '.photo_pose')
    os.makedirs(d, exist_ok=True)
    return d


def deps_dir():
    d = os.path.join(data_dir(), 'py%d%d' % sys.version_info[:2])
    os.makedirs(d, exist_ok=True)
    return d


def models_dir():
    d = os.environ.get('PHOTOPOSE_MODELS') or os.path.join(data_dir(), 'models')
    os.makedirs(d, exist_ok=True)
    return d


def cache_dir():
    d = os.path.join(data_dir(), 'cache')
    os.makedirs(d, exist_ok=True)
    return d


def add_deps_to_path():
    d = deps_dir()
    if d not in sys.path:
        sys.path.insert(0, d)
    if os.name == 'nt':
        for sub in ('onnxruntime/capi', 'cv2'):
            p = os.path.join(d, sub)
            if os.path.isdir(p):
                try:
                    os.add_dll_directory(p)
                except Exception:
                    pass


# ---------------------------------------------------------------- 检查
_DEPS = {'ok': None, 'err': '', 'failed_once': False}


def deps_ok(force=False):
    """AI 组件能不能用。结果会记住（面板每次重画都会问，不能每次都去加载 DLL）。"""
    if _DEPS['ok'] and not force:
        return True, ''
    if _DEPS['ok'] is False and not force:
        return False, _DEPS['err']
    add_deps_to_path()
    try:
        import onnxruntime  # noqa
        import cv2  # noqa
        _DEPS.update(ok=True, err='')
        return True, ''
    except Exception as e:
        for n in [n for n in sys.modules if n.split('.')[0] in ('onnxruntime', 'cv2')]:
            sys.modules.pop(n, None)
        _DEPS.update(ok=False, err=str(e), failed_once=_DEPS['failed_once'] or os.path.isdir(os.path.join(deps_dir(), 'onnxruntime')))
        return False, str(e)


def model_path(key):
    return os.path.join(models_dir(), MODELS[key]['file'])


def models_ok():
    return all(os.path.isfile(model_path(k)) and os.path.getsize(model_path(k)) == MODELS[k]['size'] for k in MODELS)


def device_name():
    try:
        import onnxruntime as ort
        return 'DirectML' if 'DmlExecutionProvider' in ort.get_available_providers() else 'CPU'
    except Exception:
        return '?'


# ---------------------------------------------------------------- 安装 AI 组件
def _ort_candidates():
    """按顺序试的 onnxruntime 版本。
    Windows 上 Blender 4.x 自带的 VC++ 运行库比较旧，onnxruntime 1.21 及以上在里面加载会报
    “DLL load failed ... A dynamic link library (DLL) initialization routine failed”（在 Windows 上实测：
    Blender 4.5.17 只有 1.20.1 / 1.19.2 能加载，5.2.5 都能）。所以先装新的，装完在 Blender 里真的 import 一次，
    不行就自动换 1.20.1。"""
    if sys.platform == 'win32':
        return ['onnxruntime-directml==1.24.4', 'onnxruntime-directml==1.20.1', 'onnxruntime==1.20.1']
    return ['onnxruntime==1.24.4', 'onnxruntime==1.20.1']


def _cv_package():
    import numpy
    np2 = int(numpy.__version__.split('.')[0]) >= 2
    return 'opencv-python-headless==4.12.0.88' if np2 else 'opencv-python-headless==4.10.0.84'


def _packages():
    return [_ort_candidates()[0], _cv_package()]


def _python_exe():
    exe = sys.executable
    # Blender 里 sys.executable 就是自带的 python；老版本可能指向 blender 本身
    if os.path.basename(exe).lower().startswith('blender'):
        import glob
        cands = glob.glob(os.path.join(sys.prefix, 'bin', 'python*'))
        if cands:
            exe = sorted(cands)[0]
    return exe


def _run(cmd, log):
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    env['PIP_DISABLE_PIP_VERSION_CHECK'] = '1'
    kw = {}
    if os.name == 'nt':
        kw['creationflags'] = 0x08000000   # 不弹黑窗口
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, **kw)
    lines = []
    for raw in iter(p.stdout.readline, b''):
        s = raw.decode('utf-8', 'replace').rstrip()
        lines.append(s)
        log(s)
    p.wait()
    return p.returncode, '\n'.join(lines[-15:])


def _pip_install(py, target, pkgs, source, log):
    last = ''
    for idx in PIP_INDEX.get(source, PIP_INDEX['CN']):
        host = idx.split('/')[2]
        log('从 %s 下载 %s …' % (host, ' '.join(p.split('==')[0] for p in pkgs)))
        cmd = [py, '-m', 'pip', 'install', '--no-deps', '--upgrade', '--target', target, '-i', idx,
               '--trusted-host', host, '--timeout', '60'] + pkgs
        rc, out = _run(cmd, log)
        if rc == 0:
            return
        last = out
    raise RuntimeError('AI 组件下载失败（网络不通或被拦截）。最后的错误：\n' + last)


def _remove_ort(target):
    import shutil
    for n in os.listdir(target):
        if n.lower().startswith('onnxruntime'):
            shutil.rmtree(os.path.join(target, n), ignore_errors=True)


def _probe_import(target, log):
    """用 Blender 自己（同一个程序、同一套自带的 DLL）在后台 import 一次，确认真的能加载。
    返回 (成功?, 说明)。拿不到 Blender 程序时返回 (None, '')。"""
    exe = ''
    try:
        import bpy
        exe = bpy.app.binary_path
    except Exception:
        pass
    if not exe or not os.path.isfile(exe):
        return None, ''
    code = ('import sys, os\nsys.path.insert(0, %r)\n' % target +
            ('os.add_dll_directory(%r)\n' % os.path.join(target, 'onnxruntime', 'capi') if os.name == 'nt' else '') +
            'try:\n import onnxruntime, cv2\n print("PP_IMPORT_OK", onnxruntime.__version__)\n'
            'except Exception as e:\n print("PP_IMPORT_FAIL", repr(e)[:300])\n')
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    kw = {'creationflags': 0x08000000} if os.name == 'nt' else {}
    try:
        r = subprocess.run([exe, '-b', '--factory-startup', '--python-expr', code], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, timeout=180, **kw)
        out = r.stdout.decode('utf-8', 'replace')
    except Exception as e:
        return None, str(e)
    if 'PP_IMPORT_OK' in out:
        return True, out[out.index('PP_IMPORT_OK'):].splitlines()[0]
    if 'PP_IMPORT_FAIL' in out:
        return False, out[out.index('PP_IMPORT_FAIL'):].splitlines()[0]
    return None, out[-300:]


def install_deps(source='CN', log=print):
    py = _python_exe()
    rc, out = _run([py, '-m', 'pip', '--version'], log)
    if rc != 0:
        log('安装 pip …')
        rc, out = _run([py, '-m', 'ensurepip', '--user'], log)
        if rc != 0:
            raise RuntimeError('Blender 自带的 Python 缺少 pip，自动补装也失败了。\n' + out)
    target = deps_dir()
    _pip_install(py, target, [_cv_package()], source, log)
    errs = []
    for pkg in _ort_candidates():
        _remove_ort(target)
        _pip_install(py, target, [pkg], source, log)
        log('检查 %s 能不能在这个 Blender 里加载 …' % pkg)
        ok, msg = _probe_import(target, log)
        JOB.setdefault('probe', []).append((pkg, ok, msg))
        if ok is not False:
            JOB['ort_pkg'] = pkg
            break
        errs.append('%s：%s' % (pkg, msg))
        log('%s 在这个 Blender 里加载不了，换一个版本' % pkg)
    else:
        raise RuntimeError('AI 组件装好了但在这个 Blender 里加载不了：\n' + '\n'.join(errs))
    ok, err = deps_ok(force=True)
    if not ok:
        if _DEPS['failed_once']:
            raise RuntimeError('AI 组件已经换成能用的版本，但这次打开的 Blender 里还留着旧版本。\n请关掉 Blender 重新打开一次，就可以用了（不用重新下载）。')
        raise RuntimeError('AI 组件装好了但加载失败，请重启 Blender 再试。\n' + err)


# ---------------------------------------------------------------- 下载模型
def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def _download(url, dst, expect_size, prog, cancel):
    import urllib.request
    part = dst + '.part'
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if have > expect_size:
        os.remove(part); have = 0
    req = urllib.request.Request(url, headers={'User-Agent': 'photo-pose-blender/0.2'})
    if have:
        req.add_header('Range', 'bytes=%d-' % have)
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:
            have = 0
        mode = 'ab' if have else 'wb'
        got = have
        t0 = time.time(); last = 0
        with open(part, mode) as f:
            while True:
                if cancel():
                    raise RuntimeError('已取消')
                b = r.read(1 << 18)
                if not b:
                    break
                f.write(b); got += len(b)
                if time.time() - last > 0.3:
                    last = time.time()
                    spd = (got - have) / max(0.1, time.time() - t0) / 1e6
                    prog(got / expect_size, '%.0f / %.0f MB  (%.1f MB/s)' % (got / 1e6, expect_size / 1e6, spd))
    if os.path.getsize(part) != expect_size:
        raise RuntimeError('下载不完整（%d / %d 字节），再点一次会接着下载' % (os.path.getsize(part), expect_size))
    os.replace(part, dst)


def download_model(key, source='CN', log=print, prog=lambda p, s: None, cancel=lambda: False):
    m = MODELS[key]
    dst = model_path(key)
    if os.path.isfile(dst) and os.path.getsize(dst) == m['size']:
        return
    urls = (m.get('urls_cn', []) + m['urls']) if source == 'CN' else (m['urls'] + m.get('urls_cn', []))
    errs = []
    for url in urls:
        try:
            log('下载 %s（%s）' % (m['file'], url.split('/')[2]))
            if m.get('zip_member'):
                zdst = dst + '.zip'
                _download(url, zdst, m['zip_size'], prog, cancel)
                with zipfile.ZipFile(zdst) as z:
                    name = [n for n in z.namelist() if n.endswith('/' + m['zip_member']) or n == m['zip_member']][0]
                    with z.open(name) as src, open(dst + '.tmp', 'wb') as out:
                        out.write(src.read())
                os.remove(zdst)
                os.replace(dst + '.tmp', dst)
            else:
                _download(url, dst, m['size'], prog, cancel)
            log('校验文件 …')
            if _sha256(dst) != m['sha256']:
                os.remove(dst)
                raise RuntimeError('文件校验不对（下载出错），已删除')
            return
        except Exception as e:
            if 'cancel' in str(e) or '已取消' in str(e):
                raise
            errs.append('%s：%s' % (url.split('/')[2], e))
            log('这个地址失败，换下一个：%s' % e)
    raise RuntimeError('模型下载失败。可以手动下载后放进模型文件夹（见使用说明）。\n' + '\n'.join(errs))


# ---------------------------------------------------------------- 后台任务
def start_setup(source='CN'):
    if JOB['running']:
        return
    JOB.update(running=True, stage='准备', progress=0.0, msg='', error='', done=False, cancel=False)

    def log(s):
        if s.strip():
            JOB['msg'] = s.strip()[:120]

    def work():
        try:
            if not deps_ok(force=True)[0]:
                JOB['stage'] = '安装 AI 组件（约 60 MB）'
                install_deps(source, log)
            for key, label in (('det', '下载人体检测模型（20 MB）'), ('pose3d', '下载 3D 姿势模型（370 MB）')):
                JOB['stage'] = label; JOB['progress'] = 0.0

                def prog(p, s):
                    JOB['progress'] = p; JOB['msg'] = s
                download_model(key, source, log, prog, lambda: JOB.get('cancel'))
            JOB['stage'] = '完成'; JOB['msg'] = 'AI 已就绪'; JOB['progress'] = 1.0
        except Exception as e:
            JOB['error'] = str(e)
        finally:
            JOB['running'] = False; JOB['done'] = True
    threading.Thread(target=work, daemon=True).start()
