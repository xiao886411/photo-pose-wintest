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


def run_detection(img, person, prev_box=None):
    est = get_estimator()
    det = est(img, person=person - 1, prev_box=prev_box)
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
    d = {k: getattr(props, k) for k in ('mirror', 'facing', 'plausible', 'use_hands', 'floor', 'clip_cap', 'unseen_legs') + tuple(TWEAK_KEYS)}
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
            res2['overlap_first'] = dict(ro, pred=pred, second=ro2.get('max_depth'))
            if 'error' not in ro2 and ro2.get('max_depth', 0) < ro['max_depth'] - 1e-4:
                res = res2
            else:
                res['overlap_first'] = dict(ro, pred=pred, second=ro2.get('max_depth'))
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
    inf = res.get('inferred') or {}
    zh = {'LeftLeg': '左腿', 'RightLeg': '右腿'}
    pz = {'SIT': '坐姿', 'STAND': '站姿', 'KNEEL': '跪姿'}
    miss = [t for t in miss if t not in [zh[k] for k in inf]]
    props.status = '已应用到 %s · %s' % (ob.name, STATE['last_device'] or AI.device_name())
    if inf:
        props.status += '（%s看不见，按%s推断）' % ('、'.join(zh[k] for k in inf), pz.get(list(inf.values())[0], '站姿'))
    if miss:
        props.status += '（%s看不清，跟随上一级骨骼）' % '、'.join(miss)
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
    unseen_legs: EnumProperty(name='看不见的腿', default='AUTO', update=_reapply,
                              description='腿被画面裁掉或挡住时怎么摆（v0.6）。自动：另一条腿看得见就照它，都看不见时上身后靠算坐、否则算站',
                              items=[('AUTO', '自动', '按另一条腿 / 上身判断站还是坐'), ('STAND', '站', '腿自然垂直'),
                                     ('SIT', '坐', '大腿朝前放平，小腿垂直'), ('KNEEL', '跪', '大腿垂直，小腿朝后'),
                                     ('KEEP', '跟随骨盆（旧）', 'v0.5 以前的做法：腿跟着骨盆转')])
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
    key_density: FloatProperty(name='关键帧疏密', subtype='FACTOR', default=0.5, min=0, max=1,
                               description='视频做成动画时关键帧留多少：先去抖，再在“补间和平滑后的姿势几乎一样”的前提下少插帧。'
                                           '0 = 稀（每节肢体最多差 2°），0.5 = 推荐（最多差 1°），1 = 密（最多差 0.5°）。'
                                           '真实的小动作（轻微晃动、手和头的小动作）都会保留')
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
                follow=props.follow_photo, foot_lock=props.foot_lock, ground=G0, density=props.key_density,
                height=(mesh.height if mesh is not None else 1.0), s0=s0, samples={}, planted={}, ref={}, prev_rot={},
                finalize=None, report=None)


def _bake_worker(job):
    """后台线程：逐帧读视频、识别、平滑、摆姿（纯计算），结果放进队列；主线程只负责写骨架、插关键帧。"""
    from . import imgio
    from .pipeline import Sequence
    try:
        seq = None
        pre = job.get('pre_dets')            # v0.6 多人：事先分好镜头、认好人的“这个角色每帧是画面里哪个人”
        shot_of = job.get('shot_of') or {}
        cur_shot = None
        img = None
        for i, f in enumerate(job['frames']):
            if job['cancel']:
                break
            if pre is not None:
                det = pre.get(f)
                if det is None:                  # 这一帧这个人不在画面里：不算、不插帧
                    job['done_calc'] = i + 1
                    continue
                if shot_of.get(f) != cur_shot:   # 换镜头：平滑、脚锁、前后判断都从头来，不和上一个镜头连着
                    seq = None; cur_shot = shot_of.get(f)
                if seq is None:
                    hw = (det['img_wh'][1], det['img_wh'][0])
                    seq = Sequence(job['rig'], job['contacts'], job['mesh'], job['snap'], hw, job['fps'],
                                   smooth=job['smooth'], follow=job['follow'], foot_lock=job['foot_lock'], ground=job['ground'])
                    lm = (job.get('legs_by_shot') or {}).get(cur_shot)    # 这个人这个镜头的腿（用户在人物列表里指定的坐/站）
                    if lm:
                        seq.opts = dict(seq.opts, unseen_legs=lm)
                res = seq.step(det, f)
                res.pop('_kw', None)
                job['queue'].append((f, res))
                job['done_calc'] = i + 1
                continue
            img = imgio.read_video_frame(job['path'], f)
            det = run_detection(img, job['person'], prev_box=job.get('track_box'))
            job['track_box'] = det.get('bbox')
            if os.environ.get('PHOTOPOSE_DUMP'):
                job.setdefault('dets', {})[f] = det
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


def _rot_dp(pb):
    m = pb.rotation_mode
    return 'rotation_quaternion' if m == 'QUATERNION' else ('rotation_axis_angle' if m == 'AXIS_ANGLE' else 'rotation_euler')


def _read_channels(ob, prev_rot):
    """读这个骨架“所有”姿态骨骼的 位置/旋转（按它自己的旋转模式）/缩放。四元数保持同一半球、欧拉角保持连续，
    免得两帧之间补间时绕远路转一圈。"""
    from mathutils import Euler
    out = {}
    for pb in ob.pose.bones:
        m = pb.rotation_mode
        if m == 'QUATERNION':
            r = list(pb.rotation_quaternion)
            p = prev_rot.get(pb.name)
            if p is not None and sum(x * y for x, y in zip(r, p)) < 0:
                r = [-x for x in r]
        elif m == 'AXIS_ANGLE':
            r = list(pb.rotation_axis_angle)
        else:
            e = pb.rotation_euler.copy()
            p = prev_rot.get(pb.name)
            if p is not None:
                e.make_compatible(Euler(p, m))
            r = list(e)
        prev_rot[pb.name] = r
        out[pb.name] = (list(pb.location), r, list(pb.scale))
    return out


def _ref_pose(ob, rig):
    """检查用：身体骨骼（照片对应的那些）在骨架空间里的朝向和位置。"""
    out = {}
    for b in rig.names.values():
        pb = ob.pose.bones.get(b)
        if pb is not None:
            M = pb.matrix
            out[b] = (M.to_3x3().copy(), M.translation.copy())
    return out


def _bake_write(job, f, res):
    """主线程：这一帧摆好（不插关键帧），记下全身所有骨骼的值；关键帧在全部算完后一次插（_bake_finalize）。"""
    from . import rig_bpy
    sc = bpy.context.scene
    ob = sc.objects.get(job['ob'])
    if ob is None:
        raise RuntimeError('目标骨架不见了')
    sf = job['smap'][f]
    rig_bpy.apply(ob, job['rig'], res, verify=False)
    bpy.context.view_layer.update()
    job['samples'][sf] = _read_channels(ob, job['prev_rot'])
    job['ref'][sf] = _ref_pose(ob, job['rig'])
    job['planted'][sf] = tuple(sorted(((res.get('foot_lock') or {}).get('planted') or {}).items()))
    job.setdefault('inferred', {})[sf] = dict(res.get('inferred') or {})
    job.setdefault('pinned', {})[sf] = (res.get('foot_lock') or {}).get('pinned')
    job.setdefault('shot_sf', {})[sf] = (job.get('shot_of') or {}).get(f, 0)
    job.setdefault('flips', {})[sf] = list(res.get('depth_flips') or [])
    job['written'] += 1
    job['last_res'] = res


def _anim_fcurves(ob):
    """这个对象的动作里的 F 曲线（Blender 4.2 旧动作 / 4.4+ 分层动作都行）。"""
    ad = ob.animation_data
    act = ad.action if ad else None
    if act is None:
        return []
    fcs = []
    try:
        fcs = list(act.fcurves)
    except Exception:  # noqa
        fcs = []
    if not fcs and hasattr(act, 'layers'):
        slot = getattr(ad, 'action_slot', None)
        for ly in act.layers:
            for st in ly.strips:
                for cb in getattr(st, 'channelbags', []):
                    if slot is None or getattr(cb, 'slot', None) is None or cb.slot == slot:
                        fcs += list(cb.fcurves)
    return fcs


def _user_selectable(ob, pb):
    """这根骨在姿态模式里“全选”能不能选到：所在骨骼集合可见（含上级集合）、骨骼没隐藏、没锁选择。
    和用户在 Pose Mode 按 A 全选再按 I 的范围一致（v0.5）。"""
    b = pb.bone
    if getattr(b, 'hide', False) or getattr(b, 'hide_select', False) or getattr(pb, 'hide', False):
        return False
    cols = list(getattr(b, 'collections', []) or [])
    if not cols:                       # 不在任何集合里的骨骼总是显示
        return True
    for c in cols:
        v = getattr(c, 'is_visible_effectively', None)
        if v is None:
            v = getattr(c, 'is_visible', True) and getattr(c, 'is_visible_ancestors', True)
        if v:
            return True
    return False


def _key_plan(ob, S, xs, names, eps=1e-6):
    """v0.5：决定给哪些骨的哪些通道插帧。
    · 只给“全选能选到”的骨插（被约束带着走的隐藏变形骨不插）；
    · 只插这段里真的会变的通道（位置 / 旋转 / 缩放 三组，组内有一个分量变就整组插，四元数 4 个一起插）；
    · 已经有 F 曲线的通道照样插，免得这段前后接不上；
    · 保险：如果某根隐藏骨的值真的在变（这个骨架不该发生），照样插并记下来，宁可多插也不能让姿势走样。
    返回 (plan: {骨: [0/1/2 组号]}, hidden_moving: [骨])"""
    have = set()
    for fc in _anim_fcurves(ob):
        have.add(fc.data_path)
    plan = {}; hidden_moving = []
    for n in names:
        pb = ob.pose.bones[n]
        sel = _user_selectable(ob, pb)
        dps = ('location', _rot_dp(pb), 'scale')
        parts = []
        for k in range(3):
            v0 = S[xs[0]][n][k]
            span = max(max(abs(S[x][n][k][i] - v0[i]) for i in range(len(v0))) for x in xs)
            if span > eps or (sel and ('pose.bones["%s"].%s' % (n, dps[k])) in have):
                parts.append(k)
        if not parts:
            continue
        plan[n] = parts
        if not sel:
            hidden_moving.append(n)
    return plan, hidden_moving


def _drop_empty_fcurves(ob):
    """删掉这个骨架动作里已经没有关键帧的姿态骨骼 F 曲线（旧动作 / 分层动作都行）。"""
    ad = ob.animation_data
    act = ad.action if ad else None
    if act is None:
        return
    owners = []
    try:
        owners.append(act.fcurves)
    except Exception:  # noqa
        pass
    if hasattr(act, 'layers'):
        for ly in act.layers:
            for st in ly.strips:
                for cb in getattr(st, 'channelbags', []):
                    owners.append(cb.fcurves)
    for coll in owners:
        try:
            for fc in [f for f in coll if f.data_path.startswith('pose.bones[') and len(f.keyframe_points) == 0]:
                coll.remove(fc)
        except Exception:  # noqa
            pass


def _bake_finalize(job):
    """生成器（主线程分小段跑，界面不卡）：
    1. 按很紧的容差挑关键帧（keyreduce：补间和平滑后的姿势差 ≤ 容差，默认 1°）；
    2. 删掉这段时间里这个骨架原来的关键帧，在挑出的每一帧给“全选能选到的骨”里真的在动的通道插关键帧
       （v0.5：被约束带着走的隐藏变形骨不插；普通关键帧，不加驱动器、约束、NLA）；
    3. 用 Blender 自己的曲线逐帧复查：肢体朝向/位置和平滑后的姿势差多少，超差的帧补关键帧，最多复查 6 遍。"""
    import numpy as np
    import time as _t
    from . import keyreduce as KR
    sc = bpy.context.scene
    ob = sc.objects.get(job['ob'])
    S = job['samples']
    xs = sorted(S)
    if not xs:
        job['report'] = dict(frames=0, keys=0)
        return
    all_names = [pb.name for pb in ob.pose.bones]
    plan, hidden_moving = _key_plan(ob, S, xs, all_names)
    names = [n for n in all_names if n in plan]
    if not names:
        job['report'] = dict(frames=len(xs), keys=0, bones_keyed=0, channels_keyed=0)
        return
    deg, lt = KR.tolerances(job['density'])
    H = job['height'] or 1.0
    loc_tol = lt * H
    # 每帧一行：所有在动骨骼的所有通道；cols 记下 (data_path, 分量) -> 列号，写曲线时用
    Y = []; groups = []; cols = {}
    c = 0
    first = S[xs[0]]
    dps = {n: _rot_dp(ob.pose.bones[n]) for n in names}
    for n in names:
        l, r, sc_ = first[n]
        pb = ob.pose.bones[n]
        kind = 'quat' if pb.rotation_mode == 'QUATERNION' else 'euler'
        for k in plan[n]:
            dp = 'pose.bones["%s"].%s' % (n, ('location', dps[n], 'scale')[k])
            m = 3 if k != 1 else len(r)
            for i in range(m):
                cols[(dp, i)] = c + i
            if k == 0:
                groups.append((c, c + 3, 'vec', loc_tol))
            elif k == 1:
                groups.append((c, c + m, kind, deg * 0.7))      # 局部旋转：平均误差按 0.7°算，几节骨头叠起来也在 1° 左右
            else:
                groups.append((c, c + 3, 'vec', 0.005))
            c += m
    for x in xs:
        row = []
        for n in names:
            for k in plan[n]:
                row += list(S[x][n][k])
        Y.append(row)
    Y = np.asarray(Y, float)
    events = [x for i, x in enumerate(xs) if i and job['planted'].get(x) != job['planted'].get(xs[i - 1])]
    _dump = os.environ.get('PHOTOPOSE_DUMP')
    if _dump:     # 测试用：把减帧前的数据存下来，离线调参
        try:
            np.savez(_dump, xs=np.asarray(xs, float), Y=Y, events=np.asarray(events, float),
                     groups=np.asarray([(a_, b_, {'vec': 0, 'euler': 1, 'quat': 2}[k_], t_) for a_, b_, k_, t_ in groups], float))
        except Exception:  # noqa
            pass
        try:
            import pickle
            with open(_dump[:-4] + '_replay.pkl', 'wb') as fh:
                dd = {}
                for k in ('rig', 'mesh', 'contacts', 'snap', 'dets', 'frames', 'fps', 'ground', 'smooth', 'follow', 'foot_lock',
                          'height', 'smap'):
                    try:
                        pickle.dumps(job.get(k)); dd[k] = job.get(k)
                    except Exception:  # noqa
                        dd[k] = None
                pickle.dump(dd, fh)
        except Exception as e:  # noqa
            open(_dump[:-4] + '_replay_err.txt', 'w').write(repr(e))
    max_ratio = 2.0          # 单帧上限 = 2 × 平均容差（1° -> 2°）
    # v0.6 多人/多镜头：按镜头（以及人离开画面的空档）分段，每段单独选帧、单独拟合；段和段之间是“切”，不补间
    shot_sf = job.get('shot_sf') or {}
    segs = []
    for i, x in enumerate(xs):
        if i == 0 or shot_sf.get(x, 0) != shot_sf.get(xs[i - 1], 0) or x - xs[i - 1] > 8:
            segs.append([x, x])
        else:
            segs[-1][1] = x
    ktypes = {}
    for a_, b_ in segs:
        ii = [i for i, x in enumerate(xs) if a_ <= x <= b_]
        if len(ii) < 3:
            for i in ii:
                ktypes[xs[i]] = KR.KT_KEY
            continue
        xs_s = [xs[i] for i in ii]; Y_s = Y[ii]
        sel = KR.select_keys_human(xs_s, Y_s, groups, events=[e for e in events if a_ <= e <= b_], mean_limit=1.0,
                                   max_limit=max_ratio)
        for i, t in zip(sel['kidx'], KR.relabel(xs_s, Y_s, groups, sel['kidx'], sel['types'])):
            ktypes[xs_s[i]] = t
    first_pass = len(ktypes)
    xs0 = list(xs)                       # 真正算过姿势的帧（复查用）
    FX = list(xs); FY = [row for row in Y]; FW = [1.0] * len(xs)     # 拟合用的数据（贴地会往里加“贴地约束”行）
    yield
    # 删掉这段里原来的关键帧（只删这个骨架的姿态骨骼）
    lo, hi = min(xs) - 0.5, max(xs) + 0.5

    def clear_range():
        for fc in _anim_fcurves(ob):
            if not fc.data_path.startswith('pose.bones['):
                continue
            kps = fc.keyframe_points
            for i in range(len(kps) - 1, -1, -1):
                if lo <= kps[i].co[0] <= hi:
                    kps.remove(kps[i])
            fc.update()
    clear_range()
    _drop_empty_fcurves(ob)       # v0.5：以前（v0.4）给隐藏变形骨插的帧删光后，空曲线也一起去掉
    yield

    def put(x):
        for n in names:
            pb = ob.pose.bones[n]
            l, r, sc_ = S[x][n]
            pb.location = l
            setattr(pb, dps[n], r)
            pb.scale = sc_
            for k in plan[n]:
                dp = ('location', dps[n], 'scale')[k]
                try:
                    pb.keyframe_insert(dp, frame=x, group=n)
                except Exception:  # noqa  完全锁死的属性插不了，跳过
                    pass
    # 先在第一帧正常插一次，让 Blender 把曲线建好（分层动作、分组都按它自己的规矩来）
    put(xs[0])

    def write_keys():
        """拟合后整列写入：同一帧所有在动的控制器都有关键帧；值和手柄按拟合结果，手柄“对齐”型；标上帧类型。
        分段（镜头）各自拟合；一段的最后一帧插值设成“常量”，下一段第一帧直接切过去（剪辑点不补间）。"""
        allx = np.asarray(FX, float); ally = np.asarray(FY, float); allw = np.asarray(FW, float)
        pieces = []
        for si, (a_, b_) in enumerate(segs):
            m_ = (allx >= a_ - 0.5) & (allx <= b_ + 0.5)
            order = np.argsort(allx[m_], kind='stable')
            fx = allx[m_][order]; fy = ally[m_][order]; fw = allw[m_][order]
            pos_ = {float(x): i for i, x in enumerate(fx)}
            kidx_ = sorted(pos_[float(x)] for x in ktypes if a_ - 0.5 <= x <= b_ + 0.5 and float(x) in pos_)
            if not kidx_:
                continue
            xk, V, M, _Z = KR.fit_keys(fx, fy, kidx_, w=fw)
            pieces.append((xk, V, M, si < len(segs) - 1))
        clear_range()
        fmap = {}
        for fc in _anim_fcurves(ob):
            key = (fc.data_path, fc.array_index)
            if key in cols:
                fmap[key] = fc
        info = {}
        for xk, V, M, cut_after in pieces:
            K = len(xk)
            for j in range(K):
                hl = (xk[j] - xk[j - 1]) if j > 0 else ((xk[1] - xk[0]) if K > 1 else 1.0)
                hr = (xk[j + 1] - xk[j]) if j < K - 1 else hl
                info[round(float(xk[j]), 3)] = (V[j], M[j], hl, hr, cut_after and j == K - 1)
        xs_all = sorted(info)
        for key, fc in fmap.items():
            ci = cols[key]
            kps = fc.keyframe_points
            for x in xs_all:
                kps.insert(float(x), float(info[x][0][ci]), options={'FAST'})
            fc.update()
            for kp in kps:
                x = round(float(kp.co[0]), 3)
                if not (lo <= x <= hi) or x not in info:
                    continue
                Vj, Mj, hl, hr, cut = info[x]
                v = float(Vj[ci]); m = float(Mj[ci])
                kp.co[1] = v
                kp.interpolation = 'CONSTANT' if cut else 'BEZIER'
                kp.handle_left_type = 'ALIGNED'; kp.handle_right_type = 'ALIGNED'
                kp.handle_left = (x - hl / 3.0, v - m * hl / 3.0)
                kp.handle_right = (x + hr / 3.0, v + m * hr / 3.0)
                try:
                    kp.type = ktypes.get(x, ktypes.get(int(round(x)), 'KEYFRAME'))
                except Exception:  # noqa
                    pass
        return len(fmap)
    write_keys()
    yield
    # 用 Blender 真实曲线复查（世界空间肢体朝向）：每根骨每帧 ≤ 2°，整段平均 ≤ 1°；身体根部位置 ≤ 2 × 0.15% 身高；
    # 不够就在超差处补一个中间姿势、整段重新拟合（不是只在那一帧硬插）
    rig = job['rig']
    root_b = rig.real('Hips') if rig.has('Hips') else None
    xi = {x: i for i, x in enumerate(xs0)}

    def check():
        drift = {}; per_bone = {}
        for x in xs0:
            sc.frame_set(x)
            cur = _ref_pose(ob, rig)
            ref = job['ref'][x]
            da = 0.0; dp_ = 0.0
            for b_, (R0, p0) in ref.items():
                if b_ not in cur:
                    continue
                R1, p1 = cur[b_]
                Rd = R0.transposed() @ R1
                tr = max(-1.0, min(1.0, (Rd[0][0] + Rd[1][1] + Rd[2][2] - 1) / 2))
                a_ = math.degrees(math.acos(tr))
                per_bone.setdefault(b_, []).append(a_)
                da = max(da, a_)
                if b_ == root_b:
                    dp_ = (p1 - p0).length
            drift[x] = (da, dp_)
        return drift, per_bone
    st = {'passes': 0, 'drift': {}, 'per_bone': {}}

    def fix_drift(max_passes):
        for _p in range(max_passes):
            st['passes'] += 1
            drift, per_bone = check()
            st['drift'], st['per_bone'] = drift, per_bone
            yield
            bad = [x for x in xs0 if drift[x][0] > max_ratio * deg * 1.0001 or drift[x][1] > max_ratio * loc_tol * 1.0001]
            for b_, v in per_bone.items():
                if sum(v) / len(v) > deg * 1.0001:          # 平均超了的骨：它误差最大的几帧也算超差
                    bad += [xs0[i] for i in sorted(range(len(xs0)), key=lambda i: -v[i])[:3]]
            add = sorted(set(x for x in bad if x not in ktypes))
            if not add:
                return
            runs = []; cur_run = []
            for x in add:
                if cur_run and xi[x] != xi[cur_run[-1]] + 1:
                    runs.append(cur_run); cur_run = []
                cur_run.append(x)
            if cur_run:
                runs.append(cur_run)
            added = 0
            for rn in runs:
                cand = sorted(rn, key=lambda q: -(drift[q][0] / deg + drift[q][1] / loc_tol))
                pick = next((q for q in cand if all(abs(q - k) >= 2 for k in ktypes)), None)
                if pick is None:
                    pick = cand[0]          # 都挨着已有关键帧：误差优先，照样补
                ktypes[pick] = KR.KT_BREAKDOWN; added += 1
            if not added:
                return
            write_keys()
            yield
    yield from fix_drift(6)
    # 补间帧也要贴地：每一帧（含两次计算之间的帧）看网格最低点，悬空/陷地超过 0.15% 身高的帧，
    # 把“这一帧整个人上下挪到地面”当成约束加进拟合，整段曲线一起弯过去（动画师调的是曲线，不是每帧硬插一个帧）；
    # 曲线怎么弯都不够的地方，才在最差的那一帧补一个接触帧。
    ground_keys = 0; ground_rows = 0; ground_left = 0
    if job['snap'].get('floor', True) and job.get('ground') is not None:
        from . import rig_bpy
        moving = [n for n in names if max(abs(S[x][n][0][i] - S[xs[0]][n][0][i]) for x in xs for i in range(3)) > 1e-7]
        mset = set(moving)

        def has_anc(n):
            b_ = ob.pose.bones[n].parent
            while b_ is not None:
                if b_.name in mset:
                    return True
                b_ = b_.parent
            return False
        roots = [n for n in moving if not has_anc(n)]
        up = np.asarray(rig.world_up, float)
        gtol = 0.0015 * H
        quat_cols = [(a_, b_) for a_, b_, k_, t_ in groups if k_ == 'quat']
        for _pass in range(4):
            bad = []
            t0 = _t.time()
            for f in [f_ for a_, b_ in segs for f_ in range(int(a_), int(b_) + 1)]:
                sc.frame_set(f)
                lo_ = rig_bpy.mesh_lowest(ob, rig)
                if lo_ is None:
                    break
                d = job['ground'] - lo_
                if abs(d) > gtol:
                    vals = _read_channels(ob, {})
                    row = []
                    for n in names:
                        pb = ob.pose.bones[n]
                        l, r, sc_ = vals[n]
                        if n in roots:
                            M0 = np.array(pb.matrix) @ np.linalg.inv(np.array(pb.matrix_basis))
                            dl = np.linalg.solve(M0[:3, :3], up * d)
                            l = [l[i] + float(dl[i]) for i in range(3)]
                        S.setdefault(f, {})[n] = (l, r, sc_)
                        for k in plan[n]:
                            row += list((l, r, sc_)[k])
                    row = np.asarray(row, float)
                    near = int(np.argmin(np.abs(np.asarray(xs0, float) - f)))
                    for a_, b_ in quat_cols:            # 四元数和数据保持同一半球
                        if np.dot(row[a_:b_], Y[near, a_:b_]) < 0:
                            row[a_:b_] *= -1
                    bad.append((f, abs(d), row))
                if _t.time() - t0 > 0.025:
                    yield; t0 = _t.time()
            ground_left = len(bad)
            if not bad:
                break
            if _pass < 3:
                for f, _d, row in bad:
                    if f in FX:                         # 已经有数据的帧：换成贴地后的值、加大权重
                        i = FX.index(f); FY[i] = row; FW[i] = max(FW[i], 3.0)
                    else:
                        FX.append(float(f)); FY.append(row); FW.append(3.0); ground_rows += 1
            else:                                       # 曲线弯不过去：每段连续超差里最差的一帧补接触帧
                runs = []; cur_run = []
                for it in bad:
                    if cur_run and it[0] != cur_run[-1][0] + 1:
                        runs.append(cur_run); cur_run = []
                    cur_run.append(it)
                if cur_run:
                    runs.append(cur_run)
                for rn in runs:
                    f, _d, row = max(rn, key=lambda q: q[1])
                    if all(abs(f - k) >= 2 for k in ktypes):
                        if f not in FX:
                            FX.append(float(f)); FY.append(row); FW.append(3.0)
                        ktypes[float(f)] = KR.KT_KEY; ground_keys += 1
            write_keys()
            yield
        yield from fix_drift(3)             # 贴地改了曲线：再复查一遍角度
    else:
        pass
    drift, per_bone = check()
    passes = st['passes']
    keyset = set(ktypes)
    # 滑步：踩地的脚（相邻两次计算都判为踩地）在这几帧之间每帧水平挪了多少（占身高 %）。和逐帧算出的姿势（ref）比，
    # 看减帧/拟合有没有额外带来滑步
    slide = {}
    try:
        up_ = np.asarray(rig.world_up, float)
        kv = []; rv = []
        for side in ('Left', 'Right'):
            fb = rig.real(side + 'Leg') if rig.has(side + 'Leg') else None      # 小腿末端 = 脚踝
            if fb is None or fb not in ob.pose.bones:
                continue
            blen = ob.pose.bones[fb].length
            for x0, x1 in zip(xs0[:-1], xs0[1:]):
                pn = job.get('pinned') or {}
                if not (pn.get(x0) == side and pn.get(x1) == side):      # 两次计算都是这只脚钉在地上
                    continue
                prev = None
                for f in range(int(x0), int(x1) + 1):
                    sc.frame_set(f)
                    q = np.asarray(ob.pose.bones[fb].tail, float); q = q - up_ * float(q @ up_)
                    if prev is not None:
                        kv.append(float(np.linalg.norm(q - prev)))
                    prev = q
                r0 = np.asarray(job['ref'][x0][fb][1], float) + np.asarray(job['ref'][x0][fb][0], float)[:, 1] * blen
                r1 = np.asarray(job['ref'][x1][fb][1], float) + np.asarray(job['ref'][x1][fb][0], float)[:, 1] * blen
                dd = r1 - r0; dd = dd - up_ * float(dd @ up_)
                rv.append(float(np.linalg.norm(dd)) / max(1, x1 - x0))
        for nm, v in (('keyed', kv), ('ref', rv)):
            if v:
                slide[nm + '_p95'] = round(100 * float(np.percentile(v, 95)) / H, 3)
                slide[nm + '_max'] = round(100 * float(max(v)) / H, 3)
        slide['n'] = len(kv)
    except Exception as e:  # noqa
        slide['error'] = str(e)
    sc.frame_set(job['s0'])
    # 小动作有没有被抹掉：逐帧动作量（肢体每帧转多少度）在减帧前后的比值
    def energy(get):
        tot = 0.0; cnt = 0
        prev = None
        for x in xs:
            cur = get(x)
            if prev is not None:
                for b, (R0, _p) in prev.items():
                    if b in cur:
                        Rd = R0.transposed() @ cur[b][0]
                        tr = max(-1.0, min(1.0, (Rd[0][0] + Rd[1][1] + Rd[2][2] - 1) / 2))
                        tot += math.degrees(math.acos(tr)); cnt += 1
            prev = cur
        return tot / max(1, cnt)
    e_ref = energy(lambda x: job['ref'][x])
    ev_cache = {}
    for x in xs:
        sc.frame_set(x); ev_cache[x] = _ref_pose(ob, rig)
    sc.frame_set(job['s0'])
    e_key = energy(lambda x: ev_cache[x])
    da = [v[0] for v in drift.values()]; dp = [v[1] for v in drift.values()]
    job['report'] = dict(frames=len(xs), keys=len(keyset), scene_frames=int(max(xs) - min(xs) + 1), tol_deg=round(deg, 3),
                         tol_pos_pct=round(100 * lt, 3), first_pass_keys=first_pass, passes=passes,
                         key_types={t: sum(1 for v in ktypes.values() if v == t) for t in set(ktypes.values())}, ground_rows=ground_rows, ground_left=ground_left,
                         keys_per_sec=round(len(keyset) / max(1e-6, (max(xs) - min(xs) + 1) / max(1e-6, sc.render.fps / sc.render.fps_base)), 2),
                         max_drift_deg=round(max(da), 3), mean_drift_deg=round(sum(da) / len(da), 4),
                         max_pos_drift_pct=round(100 * max(dp) / H, 4), motion_deg_per_frame_smoothed=round(e_ref, 4),
                         motion_deg_per_frame_keyed=round(e_key, 4), motion_ratio=round(e_key / e_ref, 4) if e_ref > 0 else None,
                         bones_keyed=len(names), channels_keyed=sum(3 if k != 1 else len(S[xs[0]][n][1]) for n in names for k in plan[n]),
                         keyed_bones=names, hidden_moving=hidden_moving, foot_events=len(events), ground_keys=ground_keys, segments=[list(map(int, sg)) for sg in segs],
                         foot_slide_pct_per_frame=slide,
                         legs_inferred={k: sum(1 for v in (job.get('inferred') or {}).values() for p_ in v.values() if p_ == k)
                                        for k in ('STAND', 'SIT', 'KNEEL')},
                         depth_flip_frames=sum(1 for v in (job.get('flips') or {}).values() if v),
                         bone_mean_drift_max=round(max(sum(v) / len(v) for v in per_bone.values()), 3) if per_bone else None)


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
    for _ in _bake_finalize(job):
        pass
    STATE['bake_report'] = job['report']
    return out, job


def bake_with_track(context, props, ob, pre_dets, shot_of, frames, legs_by_shot=None):
    """v0.6 多人（脚本用）：给定“这个角色每帧对应画面里哪个人”的识别结果（pre_dets：视频帧 -> det）和每帧属于哪个镜头，
    只算这个人在画面里的帧；换镜头从头平滑，镜头之间是切。"""
    job = _bake_prepare(context, props, ob)
    a = min(frames)
    sc = context.scene
    sfps = sc.render.fps / max(1e-6, sc.render.fps_base)
    job['frames'] = list(frames)
    job['smap'] = {f: job['s0'] + int(round((f - a) * sfps / (job['fps'] or sfps))) for f in frames}
    job.update(pre_dets=pre_dets, shot_of=shot_of, legs_by_shot=legs_by_shot or {}, queue=[], cancel=False, error='', done_calc=0, calc_finished=False, written=0)
    _bake_worker(job)
    for f, res in job['queue']:
        _bake_write(job, f, res)
    if job['error']:
        raise RuntimeError(job['error'])
    for _ in _bake_finalize(job):
        pass
    STATE['bake_report'] = job['report']
    return job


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
    props.status = '视频做成动画：识别+摆姿 %d/%d，已摆好 %d 帧（按“停止”可以中断）' % (job['done_calc'], n, job['written'])
    if job['calc_finished'] and not job['queue'] and job['samples'] and not job['error']:
        # 全部算完：挑关键帧、给全身骨骼插帧、复查（分小段做，界面不卡）
        if job['finalize'] is None:
            job['finalize'] = _bake_finalize(job)
        props.status = '视频做成动画：正在插关键帧并逐帧复查…'
        try:
            t_end2 = __import__('time').time() + 0.03
            while __import__('time').time() < t_end2:
                next(job['finalize'])
            _redraw()
            return 0.02
        except StopIteration:
            pass
        except Exception as e:  # noqa
            job['error'] = '插关键帧出错：' + str(e)
    _redraw()
    if job['calc_finished'] and not job['queue']:
        BAKE['job'] = None
        rp = job.get('report') or {}
        STATE['bake_report'] = rp
        if job['error'] and not rp:
            props.status = '视频动画中断：' + job['error'][:80]
        else:
            props.status = '视频动画完成：%d 帧，插了 %d 个关键帧（全身骨骼，时间轴第 %d–%d 帧）' % (
                rp.get('frames', 0), rp.get('keys', 0), min(job['smap'].values()), max(job['smap'].values()))
        props.status2 = ('补间和平滑后的姿势最多差 %.1f°、平均 %.2f°' % (rp['max_drift_deg'], rp['mean_drift_deg'])) if rp.get('frames') else ''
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
            box.prop(props, 'unseen_legs')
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
            row = box.row(align=True)
            row.prop(props, 'foot_lock'); row.prop(props, 'key_density', slider=True)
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
