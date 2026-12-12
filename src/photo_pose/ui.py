# -*- coding: utf-8 -*-
"""界面和操作（Blender 部分）。"""
import os
import threading
import math
import numpy as np

import bpy
import bpy.utils.previews
from bpy.props import (StringProperty, EnumProperty, IntProperty, FloatProperty, BoolProperty, PointerProperty)

from . import setup_ai as AI
from . import solver as S

PCOLL = None
STATE = dict(img=None, key=None, det={}, job=None, n_people=0, pending_apply=False, applied=None, est=None,
             det_error='', last_device='')
TWEAK_KEYS = list(S.DEFAULT_TWEAKS.keys())
FLIP_KEYS = ['arm_l', 'arm_r', 'leg_l', 'leg_r']
FLIP_ZH = {'arm_l': '左手', 'arm_r': '右手', 'leg_l': '左腿', 'leg_r': '右腿'}


# ---------------------------------------------------------------- 工具
def _props(context=None):
    return (context or bpy.context).scene.photo_pose


def _redraw():
    wm = bpy.context.window_manager
    if not wm:
        return
    for w in wm.windows:
        for a in w.screen.areas:
            if a.type == 'VIEW_3D':
                a.tag_redraw()


def ai_ready():
    return AI.deps_ok()[0] and AI.models_ok()


def resolve_target(context, props=None):
    props = props or _props(context)
    if props.target and props.target.type == 'ARMATURE' and props.target.name in context.scene.objects:
        return props.target, False
    ob = context.active_object
    if ob and ob.type == 'ARMATURE':
        return ob, True
    if ob and ob.parent and ob.parent.type == 'ARMATURE':   # 选中的是角色网格
        return ob.parent, True
    if ob:
        for m in ob.modifiers:
            if m.type == 'ARMATURE' and m.object:
                return m.object, True
    arms = [o for o in context.scene.objects if o.type == 'ARMATURE']
    if len(arms) == 1:
        return arms[0], True
    return None, True


def _key(props):
    return (props.source_path, props.frame if props.source_kind == 'VIDEO' else 0, props.person)


def _prefer_gpu():
    p = _prefs(bpy.context)
    if os.environ.get('PHOTOPOSE_DEVICE', '').upper() == 'CPU':
        return False
    return True if p is None else (p.device == 'AUTO')


def get_estimator():
    if STATE['est'] is None:
        from .infer import Estimator
        STATE['est'] = Estimator(AI.model_path('det'), AI.model_path('pose3d'), prefer_gpu=_prefer_gpu())
    return STATE['est']


def run_detection(img, person):
    est = get_estimator()
    det = est(img, person=person - 1)
    STATE['last_device'] = est.device
    return det


# ---------------------------------------------------------------- 预览图
def _cache(name):
    return os.path.join(AI.cache_dir(), name)


def update_previews(props):
    global PCOLL
    from . import imgio
    img = STATE['img']
    if img is None or PCOLL is None:
        return
    small = imgio.fit(img, 640)
    imgio.write_jpg(_cache('src_preview.jpg'), small)
    det = STATE['det'].get(STATE['key'])
    if det is not None:
        sk = imgio.draw_skeleton(img, det)
        imgio.write_jpg(_cache('skel_preview.jpg'), imgio.fit(sk, 640))
        imgio.write_jpg(_cache('skel_full.jpg'), imgio.fit(sk, 2400))
    imgio.write_jpg(_cache('src_full.jpg'), imgio.fit(img, 2400))
    PCOLL.clear()
    PCOLL.load('src', _cache('src_preview.jpg'), 'IMAGE')
    if det is not None:
        PCOLL.load('skel', _cache('skel_preview.jpg'), 'IMAGE')
    _redraw()


def load_current_frame(props):
    from . import imgio
    STATE['det_error'] = ''
    if props.source_kind == 'VIDEO':
        img = imgio.read_video_frame(props.source_path, props.frame)
    else:
        img = imgio.read_image(props.source_path)
    STATE['img'] = img
    STATE['key'] = _key(props)
    update_previews(props)
    start_detection(props)


def start_detection(props, sync=None):
    """识别当前照片里的人。后台线程跑，界面不卡；脚本/后台模式下直接同步跑。"""
    if STATE['img'] is None or not ai_ready():
        return
    key = _key(props)
    if key in STATE['det']:
        update_previews(props)
        return
    if sync is None:
        sync = bpy.app.background
    img = STATE['img']; person = props.person
    if sync:
        STATE['det'][key] = run_detection(img, person)
        STATE['n_people'] = STATE['det'][key]['n_people']
        update_previews(props)
        return
    if STATE['job'] and STATE['job']['thread'].is_alive():
        STATE['job']['want'] = key      # 正在跑的那次结束后再跑新的
        return
    job = dict(key=key, result=None, error='', want=None)

    def work():
        try:
            job['result'] = run_detection(img, person)
        except Exception as e:  # noqa
            job['error'] = str(e)
    job['thread'] = threading.Thread(target=work, daemon=True)
    STATE['job'] = job
    props.status = '识别中…（第一次要加载模型，稍等几秒）'
    job['thread'].start()
    bpy.app.timers.register(_poll_detection, first_interval=0.3)


def _poll_detection():
    job = STATE['job']
    if job is None:
        return None
    if job['thread'].is_alive():
        _redraw()
        return 0.3
    try:
        props = _props()
    except Exception:
        return None
    STATE['job'] = None
    if job['error']:
        STATE['det_error'] = job['error']
        props.status = '识别失败：' + job['error'][:80]
        _redraw()
        return None
    STATE['det'][job['key']] = job['result']
    STATE['n_people'] = job['result']['n_people']
    if job['key'] != _key(props):         # 用户已经换了帧/照片
        start_detection(props)
        return None
    update_previews(props)
    n = STATE['n_people']
    props.status = '识别完成%s · %s' % (('（画面里有 %d 个人，可在“人物”里切换）' % n) if n > 1 else '', STATE['last_device'])
    if STATE['pending_apply']:
        STATE['pending_apply'] = False
        ob, _ = resolve_target(bpy.context, props)
        if ob is not None:
            try:
                apply_async(bpy.context, props, ob)
            except Exception as e:  # noqa
                props.status = '应用失败：' + str(e)[:80]
    _redraw()
    return None


# ---------------------------------------------------------------- 应用
PLACE_PROP = 'photo_pose_place_ref'     # 按照片位置摆放：第一次应用时的参考（骨架对象的自定义属性，JSON）


from .pipeline import photo_root, compute_pose  # noqa: E402  (v0.4：纯计算部分放在 pipeline.py，不依赖 bpy)


def _place_root(props, ob, det, fig_h):
    """按照片位置摆放：参考帧存在骨架对象上；第一次（或点了“以这一帧为基准”）记下来。"""
    import json
    if not props.follow_photo:
        return None
    img = STATE.get('img')
    hw = det.get('img_hw') or ((det['img_wh'][1], det['img_wh'][0]) if det.get('img_wh') is not None else (img.shape[:2] if img is not None else None))
    if hw is None:
        return None
    ref = None
    if PLACE_PROP in ob.keys():
        try:
            ref = json.loads(ob[PLACE_PROP])
        except Exception:  # noqa
            ref = None
    root, cur = photo_root(det, ref, fig_h, hw, mirror=props.mirror, facing_deg=math.degrees(props.facing))
    if cur is not None and ref is None:
        ob[PLACE_PROP] = json.dumps(cur)
    return root


def props_snapshot(props):
    """把摆姿要用的选项拷成普通 dict（后台线程里不能碰 Blender 的属性）。"""
    d = {k: getattr(props, k) for k in ('mirror', 'facing', 'plausible', 'use_hands', 'floor', 'clip_cap') + tuple(TWEAK_KEYS)}
    d['flips'] = {k: bool(getattr(props, 'flip_' + k)) for k in FLIP_KEYS}
    return d


def prepare_apply(context, props, ob, det=None):
    """主线程：读骨架、网格（有缓存）、按照片位置的参考。返回给 compute_pose 用的一包东西。"""
    from . import rig_bpy
    if det is None:
        det = STATE['det'].get(_key(props))
    if det is None:
        raise RuntimeError('还没有识别结果')
    ok_rig, msg = rig_bpy.check_rig(ob)
    if not ok_rig:
        raise RuntimeError(msg)
    rig, prof = rig_bpy.read_rig(ob)
    STATE['last_rig'] = rig
    mesh = None
    try:
        mesh = rig_bpy.contacts_for(ob, rig) if (props.no_clip or props.floor or props.follow_photo) else None
    except Exception as e:  # noqa
        mesh = None; STATE['contact_error'] = str(e)
    contacts = mesh if props.no_clip else None
    fig_h = mesh.height if mesh is not None else float(np.ptp(np.array([rig.bones[b]['head'] for b in rig.bones]) @ rig.world_up))
    root = _place_root(props, ob, det, fig_h)
    return dict(rig=rig, det=det, contacts=contacts, mesh=mesh, root=root, fig_h=fig_h, snap=props_snapshot(props),
                ob=ob.name, key=_key(props))


def finish_apply(props, ob, pk, res, t0=None):
    """主线程：把算好的姿势写到骨架上；真网格再查一次穿模；按真网格最低点贴地；写状态栏。"""
    from . import rig_bpy
    import time as _t
    rig, contacts = pk['rig'], pk['contacts']
    P, ok, kw = res.pop('_kw')
    STATE['applied'] = None
    res['apply_info'] = rig_bpy.apply(ob, rig, res)   # 没摆成功会撤回并抛出 PoseNotApplied（说明是哪几根骨骼）
    if contacts is not None:
        try:
            res['real_overlap'] = rig_bpy.real_overlap(ob, rig, contacts)
        except Exception as e:  # noqa
            res['real_overlap'] = dict(error=str(e))
        ro = res['real_overlap']
        pred = float((res.get('contact') or {}).get('after_max') or 0.0)
        # v0.4.1：只有真网格比插件自己的估算明显穿得多（顶点受几根骨骼混合影响）才再摆一次；
        # 估算里就已经知道的浅接触（角度上限内让不开）不再重算，免得白白多等
        if 'error' not in ro and ro.get('max_depth', 0) > max(contacts_tol(), pred) + 0.004:
            # Blender 真算出来的网格（顶点受几根骨骼混合影响）比插件内部的估算多穿了：把“至少隔开”加上多穿的深度再摆一次，
            # 更好就用（只试一次；角度上限不变，所以不会为了不穿把胳膊明显挪开）
            g0 = contacts.gap
            try:
                contacts.gap = g0 + (ro['max_depth'] - contacts_tol()) * contacts.height
                res2 = S.solve(rig, P, ok, **kw)
            finally:
                contacts.gap = g0
            res2['plaus'] = res['plaus']; res2['head'] = res.get('head')
            try:
                res2['apply_info'] = rig_bpy.apply(ob, rig, res2)
                ro2 = rig_bpy.real_overlap(ob, rig, contacts)
            except Exception as e:  # noqa
                ro2 = dict(error=str(e))
            res2['real_overlap'] = ro2
            if 'error' not in ro2 and ro2.get('max_depth', 0) < ro['max_depth'] - 1e-4:
                res = res2
            else:
                rig_bpy.apply(ob, rig, res)
    if pk['snap']['floor']:
        try:
            res['ground'] = rig_bpy.ground_exact(ob, rig, res)
        except Exception as e:  # noqa
            res['ground'] = dict(error=str(e))
    if t0 is not None:
        res['apply_s'] = round(_t.time() - t0, 3)
    STATE['applied'] = (ob.name, pk['key'])
    STATE['last_res'] = res
    used = set(res['used'])
    miss = [t for t, need in (('左臂', 'LeftForeArm'), ('右臂', 'RightForeArm'), ('左腿', 'LeftLeg'), ('右腿', 'RightLeg'),
                              ('头', 'Head')) if need not in used and rig.has(need)]
    if pk['snap']['use_hands']:
        miss += [t for t, need in (('左手', 'LeftHand'), ('右手', 'RightHand')) if need not in used and rig.has(need)]
    props.status = '已应用到 %s · %s' % (ob.name, STATE['last_device'] or AI.device_name())
    if miss:
        props.status += '（%s看不清，保持原样）' % '、'.join(miss)
    props.status2 = status_detail(res)
    return res


def do_apply(context, props, ob, det=None, prev=None):
    """识别结果 -> 摆到骨架上（同步：脚本、后台模式、测试用）。v0.4：
    · 头的朝向按脸部 2D 点；四肢角度优先，防穿模只做小改动（每节肢体在照片里的方向最多改 12°），剩下的浅接触如实报告；
    · 最低点贴地按 Blender 真算出来的网格（不是骨骼点），落在“原来的地面”（整体控制器挪过也跟着）；
    · 按照片位置摆放（可选）：相对第一次应用的那一帧，在场景里前后左右挪。"""
    import time as _t
    t0 = _t.time()
    pk = prepare_apply(context, props, ob, det)
    res = compute_pose(pk['rig'], pk['det'], pk['snap'], pk['contacts'], pk['mesh'], root=pk['root'], prev=prev)
    return finish_apply(props, ob, pk, res, t0)


# ---------------------------------------------------------------- v0.4：界面不卡（后台线程算，主线程写）
def apply_async(context, props, ob):
    """界面里点“应用”或拖滑块：在后台线程里算姿势，算好了再写到骨架上。拖动中又改了就只算最新的那一次。"""
    import time as _t
    job = STATE.get('ajob')
    if job and job['thread'].is_alive():
        job['again'] = True               # 正在算：算完这次再按最新的选项算一次
        return
    pk = prepare_apply(context, props, ob)
    job = dict(pk=pk, res=None, error='', again=False, t0=_t.time())

    def work():
        try:
            job['res'] = compute_pose(pk['rig'], pk['det'], pk['snap'], pk['contacts'], pk['mesh'], root=pk['root'])
        except Exception as e:  # noqa
            import traceback
            job['error'] = str(e) or traceback.format_exc()[-200:]
    job['thread'] = threading.Thread(target=work, daemon=True)
    STATE['ajob'] = job
    props.status = '正在计算姿势…（界面可以继续操作）'
    job['thread'].start()
    if not bpy.app.timers.is_registered(_poll_apply):
        bpy.app.timers.register(_poll_apply, first_interval=0.05)


def _poll_apply():
    job = STATE.get('ajob')
    if job is None:
        return None
    if job['thread'].is_alive():
        _redraw()
        return 0.05
    STATE['ajob'] = None
    try:
        props = _props()
        ob = bpy.context.scene.objects.get(job['pk']['ob'])
    except Exception:  # noqa
        return None
    if job['again'] and ob is not None:
        try:
            apply_async(bpy.context, props, ob)       # 选项又改过：直接按最新的再算（这次的结果不写，省时间）
        except Exception as e:  # noqa
            props.status = '更新失败：' + str(e)[:80]
        _redraw()
        return None
    if job['error'] or ob is None:
        props.status = '没有应用：' + (job['error'] or '目标骨架不见了')[:90]
        _redraw()
        return None
    try:
        finish_apply(props, ob, job['pk'], job['res'], job['t0'])
        try:
            bpy.ops.ed.undo_push(message='照片摆姿')
        except Exception:  # noqa
            pass
    except Exception as e:  # noqa
        props.status = '没有应用：' + str(e)[:90]
    _redraw()
    return None


def _debounced_reapply():
    d = STATE.get('reapply_due')
    if d is None:
        return None
    import time as _t
    if _t.time() < d:
        return 0.05
    STATE['reapply_due'] = None
    try:
        props = _props()
        if STATE['applied'] is None:
            return None
        name, key = STATE['applied']
        ob = bpy.context.scene.objects.get(name)
        if ob is not None and key == _key(props):
            apply_async(bpy.context, props, ob)
    except Exception as e:  # noqa
        try:
            _props().status = '更新失败：' + str(e)[:80]
        except Exception:  # noqa
            pass
    return None


def contacts_tol():
    from . import contact
    return contact.PEN_TOL


def status_detail(res):
    """第二行状态：按常理改了哪只手/脚的前后、防穿模做了什么、还有没有穿模、头、贴地。"""
    out = []
    pl = res.get('plaus') or {}
    if pl.get('auto_flipped'):
        out.append('按常理调了前后：' + '、'.join(pl['auto_flipped']))
    if pl.get('undone'):
        out.append('%s按常理翻转后会穿模，已按 AI 原来的前后' % '、'.join(pl['undone']))
    if pl.get('user_flipped'):
        out.append('手动翻转：' + '、'.join(pl['user_flipped']))
    hd = res.get('head') or {}
    if hd.get('clamped'):
        out.append('头转得超过人体极限，已限制在范围内')
    cr = res.get('contact')
    ro = res.get('real_overlap') or {}
    if cr is not None:
        dd = cr.get('dev_deg') or {}
        moved = [k for k, v in dd.items() if v['photo'] > 2 or v['tilt'] > 4]
        if cr.get('before_n') or cr.get('side_fix'):
            out.append('已尽量避免穿模' + ('（%s往镜头前后让了一点，照片里的角度基本不变）' % '、'.join(moved) if moved else ''))
        if 'error' not in ro and 'n' in ro:
            n_left, depth = ro.get('n', 0), ro.get('max_depth', 0.0)
        else:
            n_left, depth = cr.get('after_n', 0), cr.get('after_max', 0.0)
        if n_left:
            if depth <= contacts_tol() + 0.004:
                out.append('有 %d 处轻微接触（最深约身高的 %.1f%%，为了保持照片里的角度没有再挪开）' % (n_left, depth * 100))
            else:
                out.append('还有 %d 处穿模（最深约身高的 %.1f%%）：这个动作按照片的角度摆，角色的方块身体放不下；'
                           '可以用“手臂张开”或“前后翻转”微调' % (n_left, depth * 100))
    g = res.get('ground') or {}
    if g.get('error'):
        out.append('贴地失败：' + g['error'][:40])
    return '；'.join(out)


def _reapply(self, context):
    """改了选项/微调：如果已经应用过，就用同一个识别结果马上重新摆（很快，不再跑 AI）。"""
    if not self.live_update or STATE['applied'] is None:
        return
    name, key = STATE['applied']
    if key != _key(self):
        return
    ob = context.scene.objects.get(name)
    if ob is None:
        return
    if not bpy.app.background:
        # 界面里拖滑块：停手 0.15 秒后再算，而且在后台线程里算（Blender 不卡）
        import time as _t
        STATE['reapply_due'] = _t.time() + 0.15
        if not bpy.app.timers.is_registered(_debounced_reapply):
            bpy.app.timers.register(_debounced_reapply, first_interval=0.05)
        return
    try:
        do_apply(context, self, ob)
    except Exception as e:  # noqa
        self.status = '更新失败：' + str(e)[:80]


def _on_frame(self, context):
    if self.source_kind != 'VIDEO':
        return
    try:
        load_current_frame(self)
    except Exception as e:  # noqa
        self.status = str(e)[:100]


def _on_person(self, context):
    if STATE['img'] is None:
        return
    STATE['key'] = _key(self)
    start_detection(self)


def _on_view(self, context):
    _redraw()


def _poll_arm(self, ob):
    return ob.type == 'ARMATURE'


def _on_map_edit(self, context):
    props = _props(context)
    ob = context.scene.objects.get(props.map_owner)
    if ob is None or ob.type != 'ARMATURE' or props.get('_map_loading'):
        return
    from . import rig_bpy
    rig_bpy.set_manual(ob, {it.slot: it.bone for it in props.map_items})
    _reapply(props, context)


class PhotoPoseMapItem(bpy.types.PropertyGroup):
    slot: StringProperty()
    label: StringProperty()
    bone: StringProperty(name='骨骼', update=_on_map_edit, description='这个身体部位对应骨架里的哪根骨骼（留空 = 这个部位不摆）')


class PhotoPoseProps(bpy.types.PropertyGroup):
    source_path: StringProperty(name='照片', subtype='FILE_PATH')
    source_kind: EnumProperty(items=[('NONE', '无', ''), ('IMAGE', '照片', ''), ('VIDEO', '视频', '')], default='NONE')
    frame: IntProperty(name='视频帧', min=0, default=0, update=_on_frame, description='从视频里挑一帧当参考照片（0 = 第一帧）')
    n_frames: IntProperty(default=1)
    fps: FloatProperty(default=0)
    view_mode: EnumProperty(name='显示', items=[('PHOTO', '原图', '只显示照片'), ('SKEL', '骨架', '照片 + 识别出的骨架（红 = 人物自己的左边，蓝 = 右边）')],
                            default='PHOTO', update=_on_view)
    person: IntProperty(name='人物', min=1, default=1, update=_on_person, description='画面里有好几个人时选第几个（按人在画面里的大小排序，1 = 最大的）')
    target: PointerProperty(name='目标角色', type=bpy.types.Object, poll=_poll_arm,
                            description='要摆姿势的骨架。留空 = 自动用当前选中的骨架（或选中网格的骨架）')
    mirror: BoolProperty(name='左右镜像', default=False, update=_reapply, description='把照片里的动作左右翻过来再摆')
    floor: BoolProperty(name='最低点贴地', default=True, update=_reapply,
                        description='摆好后上下移动整个角色，让网格（身体方块）的最低点正好落在原来的地面高度：站着=脚底着地，坐在地上=屁股/脚着地，不会悬空也不会陷进地里（跳跃的照片想留在空中就关掉）')
    clip_cap: FloatProperty(name='防穿模最多改角度', default=12.0, min=0.0, max=45.0, precision=0, update=_reapply,
                            description='防穿模时，每节胳膊/腿在照片里的方向最多改多少度（v0.4 默认 12°：先保证和照片像，'
                                        '剩下一点点接触不再硬推开）。想完全不穿就调大（会和照片差得多一些）')
    follow_photo: BoolProperty(name='按照片位置摆放', default=False, update=_reapply,
                               description='视频/连续几张照片用：按照片里人在画面中的位置和远近，把角色前后左右挪动（相对第一次应用的那一帧）。'
                                           '关掉 = 角色留在它自己原来的位置，只摆姿势')
    bake_start: IntProperty(name='起始帧', min=0, default=0, description='视频从第几帧开始做成动画')
    bake_end: IntProperty(name='结束帧', min=0, default=60, description='做到视频第几帧（含）')
    bake_step: IntProperty(name='间隔', min=1, max=30, default=1, description='每隔几帧取一帧（1 = 每帧都做；2 = 隔一帧，快一倍）')
    smooth: FloatProperty(name='平滑', subtype='FACTOR', default=0.5, min=0, max=1,
                          description='视频动作的平滑程度：0 = 不平滑（会抖），0.5 = 推荐，1 = 很平滑（快动作会有点“拖”）')
    foot_lock: BoolProperty(name='脚踩地不滑', default=True,
                            description='视频里一只脚踩在地上不动时，让角色的这只脚也钉在地上（整个人跟着走），不会“滑步”')
    facing: FloatProperty(name='整体转向', subtype='ANGLE', default=0.0, min=-math.pi, max=math.pi, update=_reapply,
                          description='整个人绕竖直方向转多少度。0 = 照片里正对镜头的人，摆出来就面向角色自己原本的正前方')
    use_hands: BoolProperty(name='摆手指', default=True, update=_reapply, description='手腕和手指也按照片摆（手看不清时会自动保持原样）')
    live_update: BoolProperty(name='改选项时自动更新', default=True, description='应用之后，再改上面的选项或微调滑块，姿势马上跟着变')
    arm_bend_l: FloatProperty(name='左臂弯曲', subtype='FACTOR', default=0, min=-1, max=1, update=_reapply,
                              description='在识别结果上加减左肘弯曲：-1 = 伸直，0 = 照原样，+1 = 弯曲加倍')
    arm_bend_r: FloatProperty(name='右臂弯曲', subtype='FACTOR', default=0, min=-1, max=1, update=_reapply, description='同上，右肘')
    leg_bend_l: FloatProperty(name='左腿弯曲', subtype='FACTOR', default=0, min=-1, max=1, update=_reapply, description='同上，左膝')
    leg_bend_r: FloatProperty(name='右腿弯曲', subtype='FACTOR', default=0, min=-1, max=1, update=_reapply, description='同上，右膝')
    arm_spread: FloatProperty(name='手臂张开', subtype='ANGLE', default=0, min=-math.radians(60), max=math.radians(60), update=_reapply,
                              description='两条胳膊一起往外抬（正）或往里收（负）')
    leg_spread: FloatProperty(name='双腿张开', subtype='ANGLE', default=0, min=-math.radians(30), max=math.radians(30), update=_reapply,
                              description='两条腿一起往外分（正）或往里并（负）')
    finger_curl: FloatProperty(name='手指弯曲', subtype='FACTOR', default=0, min=-1, max=1, update=_reapply,
                               description='-1 = 手指伸直，0 = 照原样，+1 = 弯曲加倍（有上限，不会折断）')
    lean: FloatProperty(name='身体前倾', subtype='ANGLE', default=0, min=-math.radians(45), max=math.radians(45), update=_reapply,
                        description='上身整体往前（正）或往后（负）倒')
    plausible: BoolProperty(name='按常理判断前后', default=True, update=_reapply,
                            description='手/腿在身体前面还是后面，按关节范围、遮挡和常见姿势判断，不只看 AI 猜的深度')
    no_clip: BoolProperty(name='防穿模', default=True, update=_reapply,
                          description='摆好后检查角色自己的网格，手脚不穿进身体/头/另一只手；穿了就在关节范围内微调，尽量少改')
    flip_arm_l: BoolProperty(name='左手前后翻转', default=False, update=_reapply, description='左胳膊以肩为轴整条前后翻过来（手在身前↔身后）')
    flip_arm_r: BoolProperty(name='右手前后翻转', default=False, update=_reapply, description='右胳膊以肩为轴整条前后翻过来')
    flip_leg_l: BoolProperty(name='左腿前后翻转', default=False, update=_reapply, description='左腿以髋为轴整条前后翻过来')
    flip_leg_r: BoolProperty(name='右腿前后翻转', default=False, update=_reapply, description='右腿以髋为轴整条前后翻过来')
    status: StringProperty(default='')
    status2: StringProperty(default='')
    map_items: bpy.props.CollectionProperty(type=PhotoPoseMapItem)
    map_owner: StringProperty(default='')


class PhotoPosePrefs(bpy.types.AddonPreferences):
    bl_idname = __package__
    source: EnumProperty(name='下载源', items=[('CN', '国内镜像（推荐）', '清华/阿里 pip 镜像 + hf-mirror.com'), ('OFFICIAL', '官方', 'pypi.org + huggingface.co')],
                         default='CN')

    device: EnumProperty(name='计算设备', items=[('AUTO', '自动（有显卡用 DirectML）', 'Windows 上优先用显卡（DirectML），不行自动换 CPU'),
                                                ('CPU', '只用 CPU', '更稳；结果和显卡一样，只是慢一点')],
                         default='AUTO', update=lambda self, ctx: STATE.update(est=None, det={}))

    def draw(self, context):
        self.layout.prop(self, 'source')
        self.layout.prop(self, 'device')
        self.layout.label(text='AI 组件和模型存放在：' + AI.data_dir())


def _prefs(context):
    try:
        return context.preferences.addons[__package__].preferences
    except Exception:
        return None


# ---------------------------------------------------------------- 操作
class PHOTOPOSE_OT_setup(bpy.types.Operator):
    bl_idname = 'photopose.setup'
    bl_label = '准备 AI（只需一次）'
    bl_description = '安装 AI 组件（约 60 MB）并下载模型（约 390 MB）。装在你的用户目录里，不改 Blender 本身'

    def execute(self, context):
        p = _prefs(context)
        AI.start_setup(p.source if p else 'CN')
        if not bpy.app.background:
            bpy.app.timers.register(_poll_setup, first_interval=0.5)
        return {'FINISHED'}


def _poll_setup():
    _redraw()
    if AI.JOB['running']:
        return 0.5
    if not AI.JOB['error']:
        try:
            props = _props()
            if STATE['img'] is not None:
                start_detection(props)
        except Exception:
            pass
    return None


class PHOTOPOSE_OT_cancel_setup(bpy.types.Operator):
    bl_idname = 'photopose.cancel_setup'
    bl_label = '取消'

    def execute(self, context):
        AI.JOB['cancel'] = True
        return {'FINISHED'}


class PHOTOPOSE_OT_open(bpy.types.Operator):
    bl_idname = 'photopose.open'
    bl_label = '更换照片'
    bl_description = '选一张照片（jpg/png 等）或一个视频（mp4/mov 等，选好后可以挑帧）'
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default='*.jpg;*.jpeg;*.png;*.bmp;*.webp;*.tif;*.tiff;*.mp4;*.mov;*.avi;*.mkv;*.m4v;*.webm;*.wmv',
                                options={'HIDDEN'})
    frame: IntProperty(default=-1, options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        from . import imgio
        props = _props(context)
        path = bpy.path.abspath(self.filepath)
        if not os.path.isfile(path):
            self.report({'ERROR'}, '找不到文件：' + path); return {'CANCELLED'}
        kind = imgio.kind_of(path)
        if kind is None:
            self.report({'ERROR'}, '不支持这种文件，请选照片或视频'); return {'CANCELLED'}
        if not AI.deps_ok()[0]:
            self.report({'ERROR'}, '请先点“准备 AI”（第一次使用需要安装 AI 组件）'); return {'CANCELLED'}
        STATE['applied'] = None
        props.source_path = path
        props.source_kind = kind
        props['person'] = 1
        try:
            if kind == 'VIDEO':
                n, fps = imgio.video_info(path)
                props.n_frames = n; props.fps = fps
                props['frame'] = max(0, min(self.frame, n - 1)) if self.frame >= 0 else 0
            props.status = ''
            load_current_frame(props)
        except Exception as e:
            props.source_kind = 'NONE'
            self.report({'ERROR'}, str(e)); return {'CANCELLED'}
        if not AI.models_ok():
            props.status = '照片已载入。还需要下载模型才能识别（点上面的“准备 AI”）'
        return {'FINISHED'}


class PHOTOPOSE_OT_zoom(bpy.types.Operator):
    bl_idname = 'photopose.zoom'
    bl_label = '放大'
    bl_description = '在新窗口里看大图（滚轮缩放，按住中键拖动）'

    def execute(self, context):
        props = _props(context)
        path = _cache('skel_full.jpg' if (props.view_mode == 'SKEL' and STATE['det'].get(STATE['key'])) else 'src_full.jpg')
        if STATE['img'] is None or not os.path.isfile(path):
            self.report({'WARNING'}, '还没有照片'); return {'CANCELLED'}
        name = '照片摆姿_放大'
        img = bpy.data.images.get(name)
        if img is None:
            img = bpy.data.images.load(path, check_existing=False); img.name = name
        else:
            img.filepath = path; img.reload()
        bpy.ops.wm.window_new()
        win = context.window_manager.windows[-1]
        area = max(win.screen.areas, key=lambda a: a.width * a.height)
        area.type = 'IMAGE_EDITOR'
        area.spaces.active.image = img
        return {'FINISHED'}


class PHOTOPOSE_OT_apply(bpy.types.Operator):
    bl_idname = 'photopose.apply'
    bl_label = '应用到当前角色'
    bl_description = '把识别出的姿势摆到目标骨架的当前帧上（不会自动 K 帧，满意后自己按 I 插关键帧）'
    bl_options = {'REGISTER', 'UNDO'}
    sync: BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        props = _props(context)
        if not ai_ready():
            self.report({'ERROR'}, '请先点“准备 AI”'); return {'CANCELLED'}
        if STATE['img'] is None:
            self.report({'ERROR'}, '请先点“更换照片”选一张照片'); return {'CANCELLED'}
        ob, _ = resolve_target(context, props)
        if ob is None:
            self.report({'ERROR'}, '找不到目标骨架：请先在场景里选中角色的骨架'); return {'CANCELLED'}
        from . import rig_bpy
        ok_rig, msg = rig_bpy.check_rig(ob)
        if not ok_rig:
            self.report({'ERROR'}, msg); return {'CANCELLED'}
        key = _key(props)
        if key not in STATE['det']:
            job = STATE['job']
            if job and job['thread'].is_alive():
                STATE['pending_apply'] = True
                props.status = '还在识别，完成后会自动应用…'
                return {'FINISHED'}
            try:
                context.window.cursor_set('WAIT') if context.window else None
                start_detection(props, sync=True)
            except Exception as e:
                self.report({'ERROR'}, '识别失败：' + str(e)); return {'CANCELLED'}
            finally:
                if context.window:
                    context.window.cursor_set('DEFAULT')
        try:
            if bpy.app.background or self.sync:
                do_apply(context, props, ob)
            else:
                apply_async(context, props, ob)
        except Exception as e:
            props.status = '没有应用：' + str(e)[:90]
            self.report({'ERROR'}, str(e)); return {'CANCELLED'}
        return {'FINISHED'}


class PHOTOPOSE_OT_reset(bpy.types.Operator):
    bl_idname = 'photopose.reset'
    bl_label = '重置姿势'
    bl_description = '把目标骨架所有骨骼的旋转/位移/缩放清零（回到静止姿势，只改当前帧，可以 Ctrl+Z 撤销）'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        from . import rig_bpy
        props = _props(context)
        ob, _ = resolve_target(context, props)
        if ob is None:
            self.report({'ERROR'}, '找不到目标骨架'); return {'CANCELLED'}
        rig_bpy.reset(ob)
        STATE['applied'] = None
        props.status = '已重置 %s' % ob.name
        return {'FINISHED'}


class PHOTOPOSE_OT_zero_tweaks(bpy.types.Operator):
    bl_idname = 'photopose.zero_tweaks'
    bl_label = '微调全部归零'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = _props(context)
        live = props.live_update
        props.live_update = False
        for k in TWEAK_KEYS:
            setattr(props, k, 0.0)
        props.live_update = live
        _reapply(props, context)
        return {'FINISHED'}


class PHOTOPOSE_OT_flip(bpy.types.Operator):
    bl_idname = 'photopose.flip'
    bl_label = '前后翻转'
    bl_description = '这条胳膊/腿前后放反了？点一下整条翻过来（再点一下翻回去）'
    bl_options = {'REGISTER', 'UNDO'}
    limb: EnumProperty(items=[(k, FLIP_ZH[k], '') for k in FLIP_KEYS])

    def execute(self, context):
        props = _props(context)
        key = 'flip_' + self.limb
        live = props.live_update
        props.live_update = False
        setattr(props, key, not getattr(props, key))
        props.live_update = live
        if STATE['applied'] is not None:
            name, k = STATE['applied']
            ob = context.scene.objects.get(name)
            if ob is not None and k == _key(props):
                try:
                    do_apply(context, props, ob)
                except Exception as e:  # noqa
                    props.status = '更新失败：' + str(e)[:80]
                    return {'CANCELLED'}
        else:
            props.status = '已记下：%s前后翻转%s（点“应用到当前角色”生效）' % (FLIP_ZH[self.limb], '开' if getattr(props, key) else '关')
        return {'FINISHED'}


class PHOTOPOSE_OT_flip_reset(bpy.types.Operator):
    bl_idname = 'photopose.flip_reset'
    bl_label = '全部恢复自动'
    bl_description = '取消所有手动前后翻转'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        props = _props(context)
        live = props.live_update
        props.live_update = False
        for k in FLIP_KEYS:
            setattr(props, 'flip_' + k, False)
        props.live_update = live
        _reapply(props, context)
        return {'FINISHED'}


class PHOTOPOSE_OT_map_edit(bpy.types.Operator):
    bl_idname = 'photopose.map_edit'
    bl_label = '查看/修改骨骼对应'
    bl_description = '列出每个身体部位对应的骨骼，可以手动改（存在这个骨架里，随文件保存）'

    def execute(self, context):
        from . import rig_bpy
        props = _props(context)
        ob, _ = resolve_target(context, props)
        if ob is None or ob.type != 'ARMATURE':
            self.report({'ERROR'}, '请先选中骨架'); return {'CANCELLED'}
        rows, prof = rig_bpy.mapping_rows(ob)
        props['_map_loading'] = True
        props.map_items.clear()
        for lg, zh, b in rows:
            it = props.map_items.add(); it.slot = lg; it.label = zh; it.bone = b
        props['_map_loading'] = False
        props.map_owner = ob.name
        return {'FINISHED'}


class PHOTOPOSE_OT_map_auto(bpy.types.Operator):
    bl_idname = 'photopose.map_auto'
    bl_label = '恢复自动识别'
    bl_description = '删掉手动指定的骨骼对应，重新按名字/骨骼位置自动识别'

    def execute(self, context):
        from . import rig_bpy
        props = _props(context)
        ob, _ = resolve_target(context, props)
        if ob is None or ob.type != 'ARMATURE':
            return {'CANCELLED'}
        rig_bpy.set_manual(ob, None)
        props.map_owner = ''
        bpy.ops.photopose.map_edit()
        return {'FINISHED'}


class PHOTOPOSE_OT_open_models(bpy.types.Operator):
    bl_idname = 'photopose.open_models'
    bl_label = '打开模型文件夹'
    bl_description = '自动下载不了时，可以把手动下载的模型文件放进这个文件夹（文件名见使用说明）'

    def execute(self, context):
        bpy.ops.wm.path_open(filepath=AI.models_dir())
        return {'FINISHED'}


# ---------------------------------------------------------------- 面板
# ---------------------------------------------------------------- v0.4：视频做成动画（流畅、界面不卡）
BAKE = dict(job=None)


def _bake_prepare(context, props, ob):
    from . import rig_bpy, imgio
    ok_rig, msg = rig_bpy.check_rig(ob)
    if not ok_rig:
        raise RuntimeError(msg)
    rig, prof = rig_bpy.read_rig(ob)
    mesh = rig_bpy.contacts_for(ob, rig)
    contacts = mesh if props.no_clip else None
    n, fps = imgio.video_info(props.source_path)
    a = max(0, min(props.bake_start, n - 1)); b = max(a, min(props.bake_end, n - 1))
    frames = list(range(a, b + 1, max(1, props.bake_step)))
    sc = context.scene
    sfps = sc.render.fps / max(1e-6, sc.render.fps_base)
    s0 = sc.frame_current
    smap = {f: s0 + int(round((f - a) * sfps / (fps or sfps))) for f in frames}
    G0 = rig_bpy.rest_ground(ob, rig)
    return dict(rig=rig, mesh=mesh, contacts=contacts, frames=frames, fps=fps or sfps, smap=smap, ob=ob.name,
                snap=props_snapshot(props), path=props.source_path, person=props.person, smooth=props.smooth,
                follow=props.follow_photo, foot_lock=props.foot_lock, ground=G0)


def _bake_worker(job):
    """后台线程：逐帧读视频、识别、平滑、摆姿（纯计算），结果放进队列；主线程只负责写骨架、插关键帧。"""
    from . import imgio
    from .pipeline import Sequence
    try:
        seq = None
        for i, f in enumerate(job['frames']):
            if job['cancel']:
                break
            img = imgio.read_video_frame(job['path'], f)
            det = run_detection(img, job['person'])
            if seq is None:
                seq = Sequence(job['rig'], job['contacts'], job['mesh'], job['snap'], img.shape[:2], job['fps'],
                               smooth=job['smooth'], follow=job['follow'], foot_lock=job['foot_lock'], ground=job['ground'])
            res = seq.step(det, f)
            res.pop('_kw', None)
            job['queue'].append((f, res))
            job['done_calc'] = i + 1
    except Exception as e:  # noqa
        import traceback
        job['error'] = str(e) or traceback.format_exc()[-300:]
    job['calc_finished'] = True


def _bake_write(job, f, res):
    from . import rig_bpy
    sc = bpy.context.scene
    ob = sc.objects.get(job['ob'])
    if ob is None:
        raise RuntimeError('目标骨架不见了')
    sf = job['smap'][f]
    sc.frame_set(sf)
    info = rig_bpy.apply(ob, job['rig'], res, verify=False)
    for bn in info['written']:
        pb = ob.pose.bones[bn]
        mode = pb.rotation_mode
        dp = 'rotation_quaternion' if mode == 'QUATERNION' else ('rotation_axis_angle' if mode == 'AXIS_ANGLE' else 'rotation_euler')
        try:
            pb.keyframe_insert(dp, frame=sf, group=bn)
            pb.keyframe_insert('location', frame=sf, group=bn)
        except Exception:  # noqa  被驱动/锁住的属性插不了帧，跳过
            pass
    job['written'] += 1
    job['last_res'] = res


def bake_run_sync(context, props, ob):
    """脚本/后台模式：同步做完（测试用）。返回每帧的结果列表。"""
    job = _bake_prepare(context, props, ob)
    job.update(queue=[], cancel=False, error='', done_calc=0, calc_finished=False, written=0)
    _bake_worker(job)
    out = []
    for f, res in job['queue']:
        _bake_write(job, f, res)
        out.append((f, res))
    if job['error']:
        raise RuntimeError(job['error'])
    return out, job


def _bake_tick():
    job = BAKE['job']
    if job is None:
        return None
    try:
        props = _props()
    except Exception:  # noqa
        return None
    t_end = __import__('time').time() + 0.03       # 每次最多占 30 毫秒写关键帧，其余时间留给界面
    try:
        while job['queue'] and __import__('time').time() < t_end:
            f, res = job['queue'].pop(0)
            _bake_write(job, f, res)
    except Exception as e:  # noqa
        job['error'] = str(e)
        job['cancel'] = True
    n = len(job['frames'])
    props.status = '视频做成动画：识别+摆姿 %d/%d，已写入 %d 帧（按“停止”可以中断）' % (job['done_calc'], n, job['written'])
    _redraw()
    if job['calc_finished'] and not job['queue']:
        BAKE['job'] = None
        if job['error']:
            props.status = '视频动画中断：' + job['error'][:80]
        else:
            props.status = '视频动画完成：%d 帧已插关键帧（时间轴第 %d–%d 帧）' % (
                job['written'], min(job['smap'].values()), max(job['smap'].values()))
        props.status2 = ''
        try:
            bpy.ops.ed.undo_push(message='照片摆姿：视频动画')
        except Exception:  # noqa
            pass
        _redraw()
        return None
    return 0.05


class PHOTOPOSE_OT_bake_video(bpy.types.Operator):
    bl_idname = 'photopose.bake_video'
    bl_label = '视频做成动画'
    bl_description = ('把视频里一段帧逐帧摆到角色上并插关键帧（从时间轴当前帧开始）。'
                      '会平滑去抖、前后判断不来回跳、脚踩地不滑；在后台算，界面不卡，可以随时停止')

    def execute(self, context):
        props = _props(context)
        if props.source_kind != 'VIDEO':
            self.report({'ERROR'}, '请先用“更换照片”选一个视频'); return {'CANCELLED'}
        if not ai_ready():
            self.report({'ERROR'}, '请先点“准备 AI”'); return {'CANCELLED'}
        ob, _ = resolve_target(context, props)
        if ob is None:
            self.report({'ERROR'}, '找不到目标骨架'); return {'CANCELLED'}
        if BAKE['job'] is not None:
            self.report({'WARNING'}, '已经在做了'); return {'CANCELLED'}
        try:
            if bpy.app.background:
                out, job = bake_run_sync(context, props, ob)
                STATE['bake_out'] = out
                props.status = '视频动画完成：%d 帧' % len(out)
                return {'FINISHED'}
            job = _bake_prepare(context, props, ob)
        except Exception as e:
            self.report({'ERROR'}, str(e)); return {'CANCELLED'}
        job.update(queue=[], cancel=False, error='', done_calc=0, calc_finished=False, written=0)
        job['thread'] = threading.Thread(target=_bake_worker, args=(job,), daemon=True)
        BAKE['job'] = job
        job['thread'].start()
        bpy.app.timers.register(_bake_tick, first_interval=0.1)
        return {'FINISHED'}


class PHOTOPOSE_OT_bake_stop(bpy.types.Operator):
    bl_idname = 'photopose.bake_stop'
    bl_label = '停止'
    bl_description = '停止视频做成动画（已经写好的关键帧保留）'

    def execute(self, context):
        if BAKE['job'] is not None:
            BAKE['job']['cancel'] = True
        return {'FINISHED'}


class PHOTOPOSE_OT_place_ref(bpy.types.Operator):
    bl_idname = 'photopose.place_ref'
    bl_label = '以这一帧为位置基准'
    bl_description = '“按照片位置摆放”时：把当前这张照片/这一帧当作角色现在所在的位置（之后的帧按相对它的移动来挪）'

    def execute(self, context):
        props = _props(context)
        ob, _ = resolve_target(context, props)
        if ob is None:
            self.report({'ERROR'}, '找不到目标骨架'); return {'CANCELLED'}
        if PLACE_PROP in ob.keys():
            del ob[PLACE_PROP]
        props.status = '位置基准已清空：下次应用的这一帧就是基准'
        _reapply(props, context)
        return {'FINISHED'}


class PHOTOPOSE_PT_main(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = '照片摆姿'
    bl_label = '照片摆姿'

    def draw(self, context):
        L = self.layout
        props = _props(context)
        # ---- 首次准备
        if AI.JOB['running'] or not ai_ready():
            box = L.box()
            if AI.JOB['running']:
                box.label(text=AI.JOB['stage'], icon='IMPORT')
                if hasattr(box, 'progress'):
                    box.progress(factor=AI.JOB['progress'], text=AI.JOB['msg'][:60] or '…')
                else:
                    box.label(text='%d%%  %s' % (AI.JOB['progress'] * 100, AI.JOB['msg'][:60]))
                box.operator('photopose.cancel_setup', icon='CANCEL')
            else:
                box.label(text='第一次使用：需要准备 AI（只需一次）', icon='INFO')
                box.operator('photopose.setup', icon='IMPORT', text='准备 AI（下载约 450 MB）')
                if AI.JOB['error']:
                    col = box.column(align=True); col.alert = True
                    for line in AI.JOB['error'].splitlines()[:6]:
                        col.label(text=line[:70])
                box.operator('photopose.open_models', icon='FILE_FOLDER')
        # ---- 参考照片
        box = L.box()
        row = box.row(); row.label(text='参考照片', icon='IMAGE_DATA')
        row = box.row(align=True); row.prop(props, 'view_mode', expand=True)
        has = STATE['img'] is not None and PCOLL is not None
        key = 'skel' if (props.view_mode == 'SKEL' and 'skel' in PCOLL) else 'src'
        if has and key in PCOLL:
            box.template_icon(icon_value=PCOLL[key].icon_id, scale=11)
            if props.view_mode == 'SKEL' and 'skel' not in PCOLL:
                box.label(text='骨架还没识别出来…', icon='TIME')
        else:
            box.label(text='还没有照片', icon='QUESTION')
        row = box.row(align=True)
        row.operator('photopose.open', icon='FILEBROWSER')
        row.operator('photopose.zoom', icon='ZOOM_IN')
        if props.source_path:
            box.label(text=os.path.basename(props.source_path))
        if props.source_kind == 'VIDEO':
            box.prop(props, 'frame', slider=True)
            if props.frame >= props.n_frames:
                box.label(text='超过视频长度（共 %d 帧）' % props.n_frames, icon='ERROR')
            else:
                box.label(text='共 %d 帧%s' % (props.n_frames, ('，%.2f 秒处' % (props.frame / props.fps)) if props.fps else ''))
        if STATE['n_people'] > 1 or props.person > 1:
            box.prop(props, 'person', text='人物（画面里 %d 人）' % max(STATE['n_people'], props.person))
        # ---- 目标角色
        box = L.box()
        box.label(text='目标角色', icon='ARMATURE_DATA')
        box.prop(props, 'target', text='')
        ob, auto = resolve_target(context, props)
        if ob is None:
            box.label(text='请选中角色的骨架', icon='ERROR')
        else:
            from . import rig_bpy
            ok_rig, msg = rig_bpy.check_rig(ob)
            if auto:
                box.label(text='自动：' + ob.name, icon='CHECKMARK' if ok_rig else 'ERROR')
            r = box.row(); r.alert = not ok_rig; r.label(text=msg)
        # ---- 选项
        box = L.box()
        box.label(text='摆姿选项', icon='OPTIONS')
        col = box.column(align=True)
        col.prop(props, 'mirror'); col.prop(props, 'floor'); col.prop(props, 'use_hands')
        col.prop(props, 'plausible'); col.prop(props, 'no_clip')
        if props.no_clip:
            box.prop(props, 'clip_cap', slider=True)
        row = box.row(align=True)
        row.prop(props, 'follow_photo')
        if props.follow_photo:
            row.operator('photopose.place_ref', text='', icon='PIVOT_CURSOR')
        box.prop(props, 'facing', slider=True)
        # ---- 应用
        col = L.column()
        col.scale_y = 1.8
        col.operator('photopose.apply', icon='POSE_HLT')
        row = L.row(align=True)
        row.operator('photopose.reset', icon='LOOP_BACK')
        row.prop(props, 'live_update', text='自动更新', toggle=True)
        # ---- 视频做成动画
        if props.source_kind == 'VIDEO':
            box = L.box()
            box.label(text='视频做成动画', icon='RENDER_ANIMATION')
            row = box.row(align=True)
            row.prop(props, 'bake_start'); row.prop(props, 'bake_end')
            row = box.row(align=True)
            row.prop(props, 'bake_step'); row.prop(props, 'smooth', slider=True)
            box.prop(props, 'foot_lock')
            if BAKE['job'] is not None:
                j = BAKE['job']
                if hasattr(box, 'progress'):
                    box.progress(factor=j['written'] / max(1, len(j['frames'])), text='%d / %d 帧' % (j['written'], len(j['frames'])))
                box.operator('photopose.bake_stop', icon='CANCEL')
            else:
                box.operator('photopose.bake_video', icon='REC')
                box.label(text='从时间轴当前帧开始插关键帧', icon='INFO')
        # ---- 前后翻转（一键修正）
        box = L.box()
        box.label(text='前后放反了？点一下翻过来', icon='ARROW_LEFTRIGHT')
        row = box.row(align=True)
        for k in FLIP_KEYS:
            op = row.operator('photopose.flip', text=FLIP_ZH[k], depress=bool(getattr(props, 'flip_' + k)))
            op.limb = k
        if any(getattr(props, 'flip_' + k) for k in FLIP_KEYS):
            box.operator('photopose.flip_reset', icon='LOOP_BACK')
        # 状态文字按侧边栏实际宽度折行（中文一个字约 13 像素），不让 Blender 用“…”截掉中间
        try:
            sc = getattr(context.preferences.system, 'ui_scale', 0) or context.preferences.view.ui_scale
            nch = max(8, int((context.region.width - 60 * sc) / (13.0 * sc)))
        except Exception:  # noqa
            nch = 16
        if props.status:
            for i in range(0, len(props.status), nch):
                L.label(text=props.status[i:i + nch], icon='INFO' if i == 0 else 'BLANK1')
        if props.status2:
            for i in range(0, len(props.status2), nch):
                L.label(text=props.status2[i:i + nch], icon='BLANK1')
        if STATE['det_error']:
            r = L.row(); r.alert = True; r.label(text=STATE['det_error'][:80])


class PHOTOPOSE_PT_tweak(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = '照片摆姿'
    bl_label = '手脚微调'
    bl_parent_id = 'PHOTOPOSE_PT_main'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        props = _props(context)
        L = self.layout
        L.label(text='在识别结果上加减，0 = 照原样')
        col = L.column(align=True)
        for k in ('arm_bend_l', 'arm_bend_r', 'leg_bend_l', 'leg_bend_r'):
            col.prop(props, k, slider=True)
        col = L.column(align=True)
        for k in ('arm_spread', 'leg_spread', 'lean', 'finger_curl'):
            col.prop(props, k, slider=True)
        L.operator('photopose.zero_tweaks', icon='X')


class PHOTOPOSE_PT_bonemap(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = '照片摆姿'
    bl_label = '骨骼对应'
    bl_parent_id = 'PHOTOPOSE_PT_main'
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        props = _props(context)
        L = self.layout
        ob, _ = resolve_target(context, props)
        if ob is None:
            L.label(text='先选中角色的骨架'); return
        from . import rig_bpy
        if props.map_owner != ob.name:
            L.label(text='不是 Mixamo 骨架也行：插件按骨骼位置自动认')
            L.operator('photopose.map_edit', icon='BONE_DATA')
            return
        L.label(text='留空 = 这个部位不摆', icon='INFO')
        col = L.column(align=True)
        for it in props.map_items:
            r = col.row(align=True)
            r.label(text=it.label)
            r.prop_search(it, 'bone', ob.data, 'bones', text='')
        row = L.row(align=True)
        row.operator('photopose.map_edit', text='刷新', icon='FILE_REFRESH')
        row.operator('photopose.map_auto', icon='LOOP_BACK')


CLASSES = (PhotoPoseMapItem, PhotoPoseProps, PhotoPosePrefs, PHOTOPOSE_OT_setup, PHOTOPOSE_OT_cancel_setup, PHOTOPOSE_OT_open, PHOTOPOSE_OT_zoom,
           PHOTOPOSE_OT_apply, PHOTOPOSE_OT_reset, PHOTOPOSE_OT_zero_tweaks, PHOTOPOSE_OT_open_models,
           PHOTOPOSE_OT_flip, PHOTOPOSE_OT_flip_reset,
           PHOTOPOSE_OT_map_edit, PHOTOPOSE_OT_map_auto, PHOTOPOSE_OT_bake_video, PHOTOPOSE_OT_bake_stop,
           PHOTOPOSE_OT_place_ref, PHOTOPOSE_PT_main, PHOTOPOSE_PT_bonemap, PHOTOPOSE_PT_tweak)


def register():
    global PCOLL
    AI.add_deps_to_path()
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.photo_pose = PointerProperty(type=PhotoPoseProps)
    PCOLL = bpy.utils.previews.new()


def unregister():
    global PCOLL
    if PCOLL is not None:
        bpy.utils.previews.remove(PCOLL); PCOLL = None
    del bpy.types.Scene.photo_pose
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
    STATE.update(img=None, det={}, est=None)
    try:
        from . import infer
        infer.clear_sessions()
    except Exception:
        pass
