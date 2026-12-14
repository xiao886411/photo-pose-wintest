# -*- coding: utf-8 -*-
"""v0.4：照片/视频帧 -> 姿势结果的纯计算部分（只用 numpy，不依赖 bpy，可以在后台线程里跑，也能单独测试）。"""
import math
import numpy as np

from . import solver as S

TWEAK_KEYS = list(S.DEFAULT_TWEAKS.keys())
FLIP_KEYS = ['arm_l', 'arm_r', 'leg_l', 'leg_r']


def photo_root(det, ref, fig_h, img_hw, mirror=False, facing_deg=0.0, fov_deg=45.0):
    """按照片位置摆放：这一帧相对“参考帧”角色该挪多少（角色空间：左, 后, 上；单位 = 骨架单位）。
    针孔相机近似（竖直视场 fov_deg）：人离镜头的距离 ∝ 1/照片里躯干的长度；左右/上下按骨盆在画面里的位置。
    返回 (root (3,), cur) —— cur 是这一帧的测量（给参考用）。"""
    k = np.asarray(det['kp2d'], float); sc = np.asarray(det['score'], float)
    if min(sc[i] for i in (5, 6, 11, 12)) < 0.3:
        return None, None
    pel = (k[11] + k[12]) / 2; nek = (k[5] + k[6]) / 2
    tor = float(np.linalg.norm(nek - pel))
    if tor < 1e-6:
        return None, None
    H, W = img_hw
    cur = dict(px=float(pel[0]), py=float(pel[1]), tor=tor, W=float(W), H=float(H))
    if ref is None:
        return np.zeros(3), cur
    f = H / (2 * math.tan(math.radians(fov_deg) / 2))       # 焦距（像素）
    tor_m = 0.30 * fig_h                                     # 躯干（肩中点到骨盆中点）≈ 身高的 0.30
    def place(m):
        Z = f * tor_m / m['tor']                               # 离镜头的距离
        return np.array([(m['px'] - m['W'] / 2) * Z / f, Z, -(m['py'] - m['H'] / 2) * Z / f])
    d = place(cur) - place(ref)                                # 相机空间：右、远、上
    if mirror:
        d[0] = -d[0]
    root = np.array([d[0], d[1], d[2]])                       # 照片右 = 角色左（正对镜头时）；远 = 后；上 = 上
    if facing_deg:
        root = S.axis_angle([0, 0, 1], math.radians(facing_deg)) @ root
    return root, cur


def opts_get(props, k, default):
    if isinstance(props, dict):
        return props.get(k, default)
    return getattr(props, k, default)


def edge_scores(det, margin=0.04):
    """v0.6：贴着画面边缘（或在画面外）的四肢关节点不可信——模型是“猜”出来的（实测：膝盖贴着画面底边时，
    脚踝被猜到了膝盖上面）。把这些点当成看不见；某一节的上一个关节看不见，下一个也当看不见。"""
    sc = np.array(det['score'], float).copy()
    wh = det.get('img_wh')
    k2 = det.get('kp2d_raw', det.get('kp2d'))          # 视频：用平滑前的位置判断（平滑会把贴边的点往里拉）
    if wh is None or k2 is None:
        return sc
    W, H = float(wh[0]), float(wh[1])
    k2 = np.asarray(k2, float)
    mx, my = margin * W, margin * H
    chains = [(S.LSH, S.LELB, S.LWRI), (S.RSH, S.RELB, S.RWRI), (S.LHIP, S.LKNE, S.LANK), (S.RHIP, S.RKNE, S.RANK)]
    for j in (S.LHIP, S.RHIP):          # v0.6：半身镜头里髋贴着画面底边 = 模型猜的（实测膝盖被猜到了髋上面），当看不见
        x, y = k2[j]
        if y > H - my or x < mx or x > W - mx:
            sc[j] = 0.0
    for ch in chains:
        if ch[0] in (S.LHIP, S.RHIP) and sc[ch[0]] < 0.3:
            sc[ch[1]] = 0.0
        for j in ch[1:]:
            x, y = k2[j]
            if x < mx or x > W - mx or y < my or y > H - my:
                sc[j] = 0.0
        for a, b in zip(ch[1:], ch[2:]):
            if sc[a] < 0.3:
                sc[b] = 0.0
    for an, ft in ((S.LANK, (S.LBTOE, S.LSTOE, S.LHEEL)), (S.RANK, (S.RBTOE, S.RSTOE, S.RHEEL))):
        if sc[an] < 0.3:
            for j in ft:
                sc[j] = 0.0
    return sc


def compute_pose(rig, det, props, contacts, mesh, root=None, prev=None):
    """纯计算（不碰 Blender 数据，可以放在后台线程里跑）：照片 -> 姿势结果。prev = 上一帧（视频连续）。"""
    flips = {k: bool(getattr(props, 'flip_' + k)) for k in FLIP_KEYS} if not isinstance(props, dict) else props.get('flips', {})
    g = (lambda k: props[k]) if isinstance(props, dict) else (lambda k: getattr(props, k))
    kp3d = det['kp3d']; score = edge_scores(det)
    pv = prev or {}
    P, ok, info = S.prepare_points(kp3d, score, mirror=g('mirror'), facing_deg=math.degrees(g('facing')),
                                   plaus=g('plausible'), user_flip=flips, prev_plaus=pv.get('choice'), prev_face=pv.get('face_R'))
    tw = {k: g(k) for k in TWEAK_KEYS}
    tw['arm_spread'] = math.degrees(g('arm_spread')); tw['leg_spread'] = math.degrees(g('leg_spread'))
    tw['lean'] = math.degrees(g('lean'))
    tw['unseen_legs'] = opts_get(props, 'unseen_legs', 'AUTO')
    pinfo = info.get('plaus') or {}
    sides = {k: v for k, v in (pinfo.get('sides') or {}).items() if not flips.get(k)}
    kw = dict(tweaks=tw, hands=g('use_hands'), floor=g('floor'), contacts=contacts, cam=info.get('cam'), sides=sides,
              face=info.get('face'), mesh=mesh, root=root, init=pv.get('params'),
              limb_prev=pv.get('limb_flips'))
    if contacts is not None:
        contacts.ang_cap = float(opts_get(props, 'clip_cap', 12.0))
    res = S.solve(rig, P, ok, **kw)
    cr = res.get('contact') or {}
    if contacts is not None and pinfo.get('auto_flipped') and cr.get('after_hard'):
        # 按常理翻过的手/脚怎么让都还明显穿模：多半是这次“按常理”翻错了，按 AI 原来的前后再摆一次，更好就用它
        P2, ok2, info2 = S.prepare_points(kp3d, score, mirror=g('mirror'), facing_deg=math.degrees(g('facing')),
                                          plaus=False, user_flip=flips)
        kw2 = dict(kw, cam=info2.get('cam'), sides=None)
        res2 = S.solve(rig, P2, ok2, **kw2)
        c2 = res2.get('contact') or {}
        # v0.4：只有“按常理翻转”造成了明显穿模（>2.5% 身高）而 AI 原来的前后基本不穿时才换回（v0.4 允许浅接触，不能一碰就换）
        if cr.get('after_max', 0) > 0.025 and not c2.get('after_hard') and c2.get('after_max', 0) < 0.5 * cr.get('after_max', 0):
            res = res2
            P, ok, info, sides = P2, ok2, info2, None
            pinfo = dict(pinfo, auto_flipped=[], undone=list(pinfo.get('auto_flipped') or []))
    res['plaus'] = pinfo
    res['_kw'] = (P, ok, kw)
    fc = info.get('face')
    res['face_R'] = fc.get('R') if fc else None
    res['face'] = {k: round(float(v), 1) for k, v in (fc or {}).items() if k in ('yaw', 'pitch', 'roll', 'conf')}
    return res


def next_prev(res, prev_legs=None):
    """视频：这一帧留给下一帧的“连续性”信息（前后选择、脸的朝向、防穿模的解）。"""
    return dict(choice=(res.get('plaus') or {}).get('choice'), face_R=res.get('face_R'),
                params=(res.get('contact') or {}).get('params'), limb_flips=dict({k: True for k in (res.get('depth_flips') or [])}, _legs=res.get('legs_posture') or (prev_legs or 'STAND')))


DEFAULT_OPTS = dict(mirror=False, facing=0.0, plausible=True, use_hands=True, floor=True, flips={}, clip_cap=12.0,
                    **{k: 0.0 for k in TWEAK_KEYS})


class Sequence:
    """视频逐帧：平滑关键点 -> （按照片位置）根平移 -> 摆姿（用上一帧做起点/滞后）-> 脚踩地不滑。
    opts：ui.props_snapshot 那样的 dict；follow：按照片位置摆放；ground：地面高度（骨架空间，沿“上”方向）。"""

    def __init__(self, rig, contacts, mesh, opts, img_hw, fps, smooth=0.5, follow=False, foot_lock=True, ground=None,
                 continuity=True):
        from . import video as V
        self.rig, self.contacts, self.mesh = rig, contacts, mesh
        self.opts = dict(DEFAULT_OPTS); self.opts.update(opts or {})
        self.img_hw = img_hw; self.fps = fps or 30.0
        self.sm = V.KeypointSmoother(smooth)
        self.follow = follow; self.ref = None; self.prev = None; self.continuity = continuity
        H = mesh.height if mesh is not None else 1.0
        g = ground if ground is not None else (mesh.rest_min if mesh is not None else 0.0)
        self.fl = V.FootLock(rig, H, rig.world_up, g, follow=follow) if foot_lock else None
        self.fig_h = H

    def step(self, det, frame_idx):
        t = frame_idx / self.fps
        d = self.sm(det, t)
        d['kp2d_raw'] = det['kp2d']
        d['img_hw'] = self.img_hw
        root = None
        if self.follow:
            root, cur = photo_root(d, self.ref, self.fig_h, self.img_hw, mirror=self.opts['mirror'],
                                   facing_deg=math.degrees(self.opts['facing']))
            if self.ref is None and cur is not None:
                self.ref = cur
        res = compute_pose(self.rig, d, self.opts, self.contacts, self.mesh, root=root,
                           prev=self.prev if self.continuity else None)
        self.prev = next_prev(res, ((self.prev or {}).get('limb_flips') or {}).get('_legs'))
        if self.fl is not None:
            res = self.fl(res, t)
        return res


def cross_person_filter(dets_by_person, thr=0.3):
    """v0.6 多人：一个人的手肘/手腕/膝/脚踝落在另一个人的躯干里、而他自己的肩不在那里——多半是模型把别人的身体当成了他的，
    当看不见（之后按“看不见的胳膊/腿”处理）。dets_by_person: {名字: det}（同一帧），就地改 score，返回被改掉的 {名字: [关节]}。"""
    def torso_poly(d):
        k = np.asarray(d['kp2d'], float); s = np.asarray(d['score'], float)
        if min(s[5], s[6]) < thr:
            return None
        H = float((d.get('img_wh') or (0, 1e9))[1])
        lh = k[11] if s[11] >= thr else np.array([k[5][0], H])
        rh = k[12] if s[12] >= thr else np.array([k[6][0], H])
        return np.array([k[5], k[6], rh, lh])

    def inside(p, poly):
        n = len(poly); c = False
        for i in range(n):
            a, b = poly[i], poly[(i + 1) % n]
            if (a[1] > p[1]) != (b[1] > p[1]):
                x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                if p[0] < x:
                    c = not c
        return c
    polys = {n: torso_poly(d) for n, d in dets_by_person.items()}
    out = {}
    chains = ((S.LSH, S.LELB, S.LWRI), (S.RSH, S.RELB, S.RWRI), (S.LHIP, S.LKNE, S.LANK), (S.RHIP, S.RKNE, S.RANK))
    for n, d in dets_by_person.items():
        k = np.asarray(d['kp2d'], float); s = np.array(d['score'], float)
        for m, poly in polys.items():
            if m == n or poly is None:
                continue
            for ch in chains:
                if inside(k[ch[0]], poly):
                    continue
                for i, j in enumerate(ch[1:]):
                    if s[j] >= thr and inside(k[j], poly):
                        for jj in ch[1 + i:]:
                            if s[jj] >= thr:
                                out.setdefault(n, []).append(int(jj))
                            s[jj] = 0.0
                        break
        d['score'] = s
    return out
