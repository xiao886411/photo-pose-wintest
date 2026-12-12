# -*- coding: utf-8 -*-
"""v0.3：不穿模（只用 numpy，不依赖 bpy）。

用的是角色自己的网格：每个顶点跟着权重最大的那根骨骼走，按身体部位分组
（躯干、骨盆、头、左/右上臂、左/右前臂+手、左/右大腿、左/右小腿+脚）。
两个部位是否穿插用“分离轴”检查（凸包投影到一组方向上看有没有重叠），
对盒子/球这种简单形状是精确的；重叠量 = 穿进去的深度，分开时 = 至少隔开的距离。

摆好姿势后：
  1. 列出所有穿插（或间隙小于 gap）的部位对；相邻部位（肩、髋关节处本来就连着的）不算，
     静止姿势里就已经重叠的部位对也不算。
  2. 只动“该让开”的那条胳膊/腿：肩/肘（髋/膝）各两个小角度——
     先“朝镜头/背镜头倾斜”（照片里看位置几乎不变），不够再“在照片平面里转”。
     代价 = 照片里关节位置的变化（主）+ 3D 变化（次）+ 关节范围；穿模是硬约束。
  3. 解不开时（要改很多才不穿）保留最接近照片、且不穿模的那个，并在状态栏说明。
"""
import numpy as np

PARTS = {   # 部位 -> 逻辑骨骼（顶点所在骨骼往上找到的第一个逻辑骨骼）
    'torso': ['Spine', 'Spine1', 'Spine2', 'LeftShoulder', 'RightShoulder'],
    'pelvis': ['Hips'],
    'head': ['Neck', 'Head'],
    'ua_l': ['LeftArm'], 'fa_l': ['LeftForeArm', 'LeftHand'],
    'ua_r': ['RightArm'], 'fa_r': ['RightForeArm', 'RightHand'],
    'th_l': ['LeftUpLeg'], 'sh_l': ['LeftLeg', 'LeftFoot', 'LeftToeBase'],
    'th_r': ['RightUpLeg'], 'sh_r': ['RightLeg', 'RightFoot', 'RightToeBase'],
}
PART_ZH = {'torso': '身体', 'pelvis': '骨盆', 'head': '头', 'ua_l': '左上臂', 'fa_l': '左前臂/左手', 'ua_r': '右上臂',
           'fa_r': '右前臂/右手', 'th_l': '左大腿', 'sh_l': '左小腿', 'th_r': '右大腿', 'sh_r': '右小腿'}
PRIMARY = {'ua_l': 'LeftArm', 'fa_l': 'LeftForeArm', 'ua_r': 'RightArm', 'fa_r': 'RightForeArm',
           'th_l': 'LeftUpLeg', 'sh_l': 'LeftLeg', 'th_r': 'RightUpLeg', 'sh_r': 'RightLeg'}
# (部位A, 部位B, A 从骨头根部算起修掉多少, B 修掉多少)。修掉 = 关节附近本来就连着的那一截不检查
_PAIRS = []
for s, o in (('l', 'r'), ('r', 'l')):
    _PAIRS += [('fa_' + s, 'torso', 0, 0), ('fa_' + s, 'pelvis', 0, 0), ('fa_' + s, 'head', 0, 0),
               ('fa_' + s, 'ua_' + o, 0, 0), ('fa_' + s, 'th_l', 0, 0), ('fa_' + s, 'th_r', 0, 0),
               ('fa_' + s, 'sh_l', 0, 0), ('fa_' + s, 'sh_r', 0, 0),
               ('ua_' + s, 'head', 0, 0), ('ua_' + s, 'torso', 0.5, 0), ('ua_' + s, 'th_' + s, 0, 0),
               ('sh_' + s, 'th_' + o, 0, 0), ('sh_' + s, 'torso', 0, 0), ('sh_' + s, 'pelvis', 0, 0), ('sh_' + s, 'head', 0, 0),
               ('th_' + s, 'torso', 0.45, 0)]
_PAIRS += [('fa_l', 'fa_r', 0, 0), ('ua_l', 'ua_r', 0, 0), ('sh_l', 'sh_r', 0, 0), ('th_l', 'th_r', 0.3, 0.3)]
_seen = set(); PAIRS = []
for p in _PAIRS:
    k = tuple(sorted((p[0], p[1])))
    if k not in _seen:
        _seen.add(k); PAIRS.append(p)

R3_MULT = 1.5     # 还没解开时再找一次的预算（倍数）
# v0.4：角度第一。照片里每一节肢体的方向最多改 ANG_CAP 度；穿进去不超过 PEN_TOL（相对身高）就算可以接受，
# 宁可留一点点接触，也不把胳膊明显挪开
ANG_CAP = 12.0
ANG_SCALE = 8.0    # 方向偏离的代价 = (度数 / ANG_SCALE)^2
DV_SCALE = 2 * np.sin(np.radians(ANG_SCALE) / 2)    # 同样的代价换成“照片里投影的差”
DV_CAP = 2 * np.sin(np.radians(ANG_CAP) / 2)
CAP_W = 600.0      # 超过角度上限的代价（每超 1° ≈ 50，比穿进 3% 身高还贵：角度优先）
LEN_W = 1.2        # 照片里长度（朝镜头倾斜造成的缩短）变化的代价
PEN_TOL = 0.008    # 超过这个深度才是硬约束
MU_SOFT = 12.0     # 0~PEN_TOL 之间的浅接触：每 1% 身高的代价 ≈ 方向改 3°
DEV_POS = 0.09     # >0：按照片里关节（肘/腕、膝/踝）位置的移动算偏离（单位 = 身高 × 这个数）
DEV_2D = 1.9      # 照片里长度变化的权重（0 = 旧算法，只看方向）
DECOUPLE = True    # v0.4.1：转上臂/大腿时下一节方向不变（搜索时各节互不牵连，12° 上限能真正用满）
DV_MULT = float(__import__('os').environ.get('PP_DVMULT', 1.6))   # 照片里投影差的上限 = 方向上限 × 这个数（只有长度变时才会超过方向上限）
GRID = True        # v0.4.1：先粗网格（倾斜 × 平面内 × 含肩 × 拧），再细搜

LIMB_OF = {'ua_l': 'arm_l', 'fa_l': 'arm_l', 'ua_r': 'arm_r', 'fa_r': 'arm_r',
           'th_l': 'leg_l', 'sh_l': 'leg_l', 'th_r': 'leg_r', 'sh_r': 'leg_r'}
LIMB_BONES = {'arm_l': ('LeftArm', 'LeftForeArm'), 'arm_r': ('RightArm', 'RightForeArm'),
              'leg_l': ('LeftUpLeg', 'LeftLeg'), 'leg_r': ('RightUpLeg', 'RightLeg')}
LIMB_ZH = {'arm_l': '左手', 'arm_r': '右手', 'leg_l': '左腿', 'leg_r': '右腿', 'neck': '头'}


def _n(v):
    v = np.asarray(v, float); l = float(np.sqrt(v @ v))
    return v / l if l > 1e-12 else v * 0


def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def _cross_all(A, B):
    """A (m,3) 每一行 × B (n,3) 每一行 -> (m*n, 3)。"""
    a = A[:, None, :]; b = B[None, :, :]
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1).reshape(-1, 3)


def _fib(n=42):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


FIB = _fib(42)


def _axis_angle(ax, ang):
    ax = _n(ax); x, y, z = ax; c, s = np.cos(ang), np.sin(ang); C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def _slerp(R1, R2, t):
    """从 R1 转到 R2 的 t 比例。"""
    R = R2 @ R1.T
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang < 1e-7:
        return R1
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(ax) < 1e-8:
        w, V = np.linalg.eigh((R + R.T) / 2); ax = V[:, np.argmax(w)]
    return _axis_angle(ax, ang * t) @ R1


def sat_depth(A, B, extra_axes=()):
    """两个凸点集的穿插深度（>0 穿插多深；<0 至少隔开多远）。"""
    Ax = np.concatenate([FIB] + list(extra_axes), 0) if len(extra_axes) else FIB
    pa = A @ Ax.T; pb = B @ Ax.T
    ov = np.minimum(pa.max(0) - pb.min(0), pb.max(0) - pa.min(0))
    return float(ov.min())


def _pca(V):
    c = V - V.mean(0)
    if len(V) < 3:
        return np.eye(3)
    w, U = np.linalg.eigh(c.T @ c)
    return U.T          # 行 = 主轴


class Contacts:
    """mesh: {骨骼名: (n,3) 静止姿势顶点（骨架空间）}，按权重最大的骨骼分好。"""

    def __init__(self, rig, mesh, gap_frac=0.006, max_verts=500):
        self.rig = rig
        inv = {v: k for k, v in rig.names.items()}
        part_of_bone = {}
        for b in rig.bones:
            p = b
            while p is not None and p not in inv:
                p = rig.bones[p]['parent'] if p in rig.bones else None
            if p is None:
                continue
            lg = inv[p]
            for part, lgs in PARTS.items():
                if lg in lgs:
                    part_of_bone[b] = part
        self.parts = {}
        for b, V in mesh.items():
            part = part_of_bone.get(b)
            if part is None or b not in rig.bones or len(V) == 0:
                continue
            V = np.asarray(V, float)
            if len(V) > 64:      # 只留凸包上的“最外点”（沿 200 个方向的最远点），检查结果不变、快很多
                idx = np.unique(np.argmax(V @ _fib(200).T, axis=0))
                V = V[idx]
            V = V[np.lexsort(np.round(V, 6).T[::-1])]      # 顶点排好序：结果不随骨骼/物体名字和顺序变
            self.parts.setdefault(part, []).append((b, V))
        for part in self.parts:
            self.parts[part].sort(key=lambda bv: tuple(np.round(np.asarray(self.rig.bones[bv[0]]['head'], float), 6)) + (len(bv[1]),))
        ups = [np.r_[rig.bones[b]['head'], rig.bones[b]['tail']] for b in rig.bones]
        allv = np.concatenate([V for lst in self.parts.values() for _, V in lst]) if self.parts else np.zeros((1, 3))
        up = rig.world_up
        self.height = float(np.ptp(allv @ up)) or 1.0
        self.rest_min = float((allv @ up).min()) if self.parts else 0.0
        self.gap = gap_frac * self.height
        self.pca = {p: _pca(np.concatenate([V for _, V in lst])) for p, lst in self.parts.items()}
        # 静止姿势里已经重叠的部位对不检查
        D0 = {b: np.eye(3) for b in rig.bones}
        pos0 = {b: (np.asarray(rig.bones[b]['head'], float), np.asarray(rig.bones[b]['tail'], float)) for b in rig.bones}
        self.pairs = []
        self.rest_overlap = []
        for a, b, ta, tb in PAIRS:
            if a not in self.parts or b not in self.parts:
                continue
            d = self._depth(a, b, ta, tb, D0, pos0)
            if d > -0.5 * self.gap:
                self.rest_overlap.append((a, b, round(d / self.height, 4)))
            else:
                self.pairs.append((a, b, ta, tb))

    # ---------------------------------------------------------------- 几何
    def posed(self, part, D, pos, trim=0.0):
        out = []
        for b, V in self.parts[part]:
            h0 = np.asarray(self.rig.bones[b]['head'], float)
            out.append(pos[b][0] + (V - h0) @ D[b].T)
        P = np.concatenate(out)
        if trim > 0 and part in PRIMARY and self.rig.has(PRIMARY[part]):
            b = self.rig.real(PRIMARY[part])
            h, t = pos[b]
            ax = t - h; L = np.linalg.norm(ax)
            if L > 1e-9:
                ax = ax / L
                s = (P - h) @ ax
                lo = trim * L
                P = P + np.maximum(0, lo - s)[:, None] * ax[None]
        return P

    def lowest(self, D, pos):
        """摆好后整个网格（所有部位）沿“上”方向的最低点（骨架空间，根骨骼不平移）。"""
        up = self.rig.world_up
        return min(float((self.posed(p, D, pos) @ up).min()) for p in self.parts)

    def _axes(self, a, b, D, pos):
        out = []
        for p in (a, b):
            b0 = self.parts[p][0][0]
            out.append(self.pca[p] @ D[b0].T)
        cr = _cross_all(out[0], out[1])
        nr = np.sqrt((cr * cr).sum(1))
        cr = cr[nr > 1e-6] / nr[nr > 1e-6, None]
        return [out[0], out[1], cr]

    def _depth(self, a, b, ta, tb, D, pos):
        A = self.posed(a, D, pos, ta); B = self.posed(b, D, pos, tb)
        c = _n(B.mean(0) - A.mean(0))[None]
        return sat_depth(A, B, self._axes(a, b, D, pos) + [c])

    def check(self, D, pos):
        """返回 [(a, b, depth)]（depth > -gap 的都列出来：穿插或者太近）。"""
        out = []
        for a, b, ta, tb in self.pairs:
            d = self._depth(a, b, ta, tb, D, pos)
            out.append((a, b, d))
        return out

    def _side_checker(self, D, pos, C2A, sides, subtree):
        """手应在身体前（后）：和躯干比；手腕到了头的高度，再和头比（手在身前就也得在脸前）。"""
        fwd_arm = -C2A[:, 1]
        ref_geo = {}
        for part in ('torso', 'head'):
            if part in self.parts:
                b0 = self.parts[part][0][0]
                Vp = self.posed(part, D, pos)
                ref_geo[part] = (Vp.mean(0), _n(D[b0] @ fwd_arm), _n(D[b0] @ C2A[:, 2]), Vp)
        top = None
        if 'torso' in ref_geo:
            cen, f, up, Vp = ref_geo['torso']
            top = (cen, up, float(((Vp - cen) @ up).max()))
        m = 0.03 * self.height
        pel = None
        if self.rig.has('LeftUpLeg') and self.rig.has('RightUpLeg') and self.rig.has('Hips'):
            pel = ((pos[self.rig.real('LeftUpLeg')][0] + pos[self.rig.real('RightUpLeg')][0]) / 2,
                   _n(D[self.rig.real('Hips')] @ fwd_arm))

        def chk(Dn, pn, lms):
            v = 0.0
            for lm in lms:
                if lm not in (sides or {}) or lm not in subtree:
                    continue
                sg, ref = sides[lm]
                if ref == 'pelvis':
                    if pel is None:
                        continue
                    kn = pn[subtree[lm][2]][1]                  # 膝盖 = 大腿末端
                    o = float(np.dot(kn - pel[0], pel[1])) * sg
                    if o < m:
                        v += (m - o) / self.height
                    continue
                if ('head' if ref == 'head' else 'torso') not in ref_geo:
                    continue
                wr = pn[subtree[lm][3]][1]
                refs = ['head'] if ref == 'head' else ['torso']
                if ref != 'head' and top is not None and 'head' in ref_geo and float(np.dot(wr - top[0], top[1])) > top[2]:
                    refs.append('head')
                for r in refs:
                    o = float(np.dot(wr - ref_geo[r][0], ref_geo[r][1])) * sg
                    if o < m:
                        v += (m - o) / self.height
            return v
        return chk

    # ---------------------------------------------------------------- 修正
    def resolve(self, D, fk, cam, C2A, joint_fn=None, max_evals=700, sides=None, init=None):
        """D：{骨骼: 3x3}；fk(D)->pos；cam：骨架空间里镜头视线方向。返回 (D_new, report)。"""
        rig = self.rig
        pos = fk(D)
        before = self.check(D, pos)
        bad = [(a, b, d) for a, b, d in before if d > -self.gap]
        rep = dict(before_pairs=[(a, b, round(d / self.height, 4)) for a, b, d in bad if d > 0],
                   before_n=sum(1 for _, _, d in bad if d > 0),
                   before_max=max([0.0] + [d for _, _, d in bad]) / self.height,
                   height=self.height, gap=self.gap, moved={}, deviation={}, dev_deg={},
                   after_n=0, after_max=0.0, ok=True, evals=0)
        limbs = []
        for a, b, d in bad:
            cand = [x for x in (LIMB_OF.get(a), LIMB_OF.get(b)) if x]
            arms = [x for x in cand if x.startswith('arm')]
            for x in (arms if arms else cand):    # 有胳膊就先动胳膊（腿多半在撑地/坐着）
                if x not in limbs and rig.has(LIMB_BONES[x][0]) and rig.has(LIMB_BONES[x][1]):
                    limbs.append(x)
        children = {}
        for bn in rig.order:
            children.setdefault(rig.bones[bn]['parent'], []).append(bn)

        def desc(b0):
            out = [b0]; st = [b0]
            while st:
                x = st.pop()
                for c in children.get(x, []):
                    out.append(c); st.append(c)
            return out
        subtree = {}
        for lm in LIMB_BONES:
            if rig.has(LIMB_BONES[lm][0]) and rig.has(LIMB_BONES[lm][1]):
                u, l = rig.real(LIMB_BONES[lm][0]), rig.real(LIMB_BONES[lm][1])
                subtree[lm] = (desc(u), desc(l), u, l)
        # v0.4：胳膊还可以“含肩”（锁骨绕身体竖轴往前转一点，整条胳膊平移向镜头，照片里的角度完全不变）
        shoulder = {}
        for lm, sn in (('arm_l', 'LeftShoulder'), ('arm_r', 'RightShoulder')):
            if lm in subtree and rig.has(sn):
                shoulder[lm] = (desc(rig.real(sn)), rig.real(sn), -1.0 if lm == 'arm_l' else 1.0)
        sp_bone = rig.real('Spine2') if rig.has('Spine2') else (rig.real('Spine') if rig.has('Spine') else None)
        up_t = _n((D[sp_bone] if sp_bone else np.eye(3)) @ C2A[:, 2])
        nk = 'Neck' if rig.has('Neck') else ('Head' if rig.has('Head') else None)
        if nk:
            u = rig.real(nk)
            subtree['neck'] = (desc(u), [], u, u)       # 头/脖子：只在胳膊/腿怎么动都让不开头时才动（绕脖子根稍微歪一下）
        cam = _n(cam)
        # 没指定的手/膝：保持“摆姿时”它在身体哪一侧（推开时不许把它推到另一侧去）
        sides = dict(sides or {})
        fwd0 = -C2A[:, 1]
        if 'torso' in self.parts:
            tc0 = self.posed('torso', D, pos).mean(0); tf0 = _n(D[self.parts['torso'][0][0]] @ fwd0)
            for lm in ('arm_l', 'arm_r'):
                if lm in subtree and lm not in sides:
                    o0 = float(np.dot(pos[subtree[lm][3]][1] - tc0, tf0))
                    if abs(o0) > 0.06 * self.height:
                        sides[lm] = (1 if o0 > 0 else -1, 'torso')
        if rig.has('LeftUpLeg') and rig.has('RightUpLeg') and rig.has('Hips'):
            pc0 = (pos[rig.real('LeftUpLeg')][0] + pos[rig.real('RightUpLeg')][0]) / 2; pf0 = _n(D[rig.real('Hips')] @ fwd0)
            for lm in ('leg_l', 'leg_r'):
                if lm in subtree and lm not in sides:
                    o0 = float(np.dot(pos[subtree[lm][2]][1] - pc0, pf0))
                    if abs(o0) > 0.06 * self.height:
                        sides[lm] = (1 if o0 > 0 else -1, 'pelvis')
        # v0.4.1：离身体正面很近、没定前后的手：至少不许被推到另一侧去（软约束，越过 1% 身高才算）
        weak = {}
        if 'torso' in self.parts:
            for lm in ('arm_l', 'arm_r'):
                if lm in subtree and lm not in sides:
                    o0 = float(np.dot(pos[subtree[lm][3]][1] - tc0, tf0))
                    if abs(o0) > 0.004 * self.height:
                        weak[lm] = 1.0 if o0 > 0 else -1.0
        _pre_side = []
        _sv = self._side_checker(D, pos, C2A, sides, subtree)
        for lm in (sides or {}):
            if lm in subtree and _sv(D, pos, [lm]) > 0:
                _pre_side.append(lm)
                if lm not in limbs:
                    limbs.append(lm)
        rep['side_fix'] = [LIMB_ZH[x] for x in _pre_side]
        if not limbs:
            rep['after_min_gap'] = min([-d for _, _, d in before] + [9]) / self.height
            return D, rep
        def run(limbs, budget=None):
            max_ev = budget or max_evals
            moving_parts = {p for p, lm in LIMB_OF.items() if lm in limbs and p in self.parts}
            if 'neck' in limbs and 'head' in self.parts:
                moving_parts.add('head')
            pairs = [pr for pr in self.pairs if pr[0] in moving_parts or pr[1] in moving_parts]
            static = {}
            static_g = {}
            for a, b, ta, tb in pairs:
                for p, t in ((a, ta), (b, tb)):
                    if p not in moving_parts and (p, t) not in static:
                        Vp = static[(p, t)] = self.posed(p, D, pos, t)
                        c_ = Vp.sum(0) / len(Vp)
                        static_g[(p, t)] = (Vp, c_, float(np.sqrt(((Vp - c_) ** 2).sum(1).max())))

            def _rot_sub(Dn, pn, sub, R, c):
                for x in sub:
                    Dn[x] = R @ Dn[x]
                    h, t = pn[x]
                    pn[x] = (c + R @ (h - c), c + R @ (t - c))

            def _R(dirv, a_tilt, a_plane):
                R = np.eye(3)
                tilt = _cross(cam, dirv)
                if a_tilt and float(tilt @ tilt) > 1e-12:
                    R = _axis_angle(tilt, np.radians(a_tilt)) @ R
                if a_plane:
                    R = _axis_angle(cam, np.radians(a_plane)) @ R
                return R

            def apply(params):
                """直接在 D/pos 上转（不用整套 FK 重算）：上段绕肩/髋，下段绕肘/膝。"""
                Dn = dict(D); pn = dict(pos)
                for lm, prm in params.items():
                    au, bu, al, bl = prm[:4]
                    su, sl, u, l = subtree[lm]
                    if len(prm) > 4 and prm[4] and lm in shoulder:
                        ss, sb, sg_ = shoulder[lm]
                        c = pn[sb][0]
                        _rot_sub(Dn, pn, ss, _axis_angle(up_t, sg_ * np.radians(prm[4])), c)
                    if au or bu:
                        c = pn[u][0]
                        R_ = _R(_n(pn[u][1] - c), au, bu)
                        _rot_sub(Dn, pn, su, R_, c)
                        if DECOUPLE:      # v0.4.1：下一节（前臂/小腿）保持原来的方向，只跟着肘/膝平移
                            _rot_sub(Dn, pn, sl, R_.T, pn[l][0])
                    if len(prm) > 5 and prm[5] and lm.startswith('arm'):
                        # 上臂绕自己的轴拧一下（前臂方向不变）：只改上臂这块的朝向
                        c = pn[u][0]
                        R_ = _axis_angle(_n(pn[u][1] - c), np.radians(prm[5]))
                        _rot_sub(Dn, pn, su, R_, c)
                        _rot_sub(Dn, pn, sl, R_.T, pn[l][0])
                    if al or bl:
                        c = pn[l][0]
                        _rot_sub(Dn, pn, sl, _R(_n(pn[l][1] - c), al, bl), c)
                return Dn, pn

            def seg_dirs(pn, lm):
                su, sl, u, l = subtree[lm]
                return _n(pn[u][1] - pn[u][0]), _n(pn[l][1] - pn[l][0])

            dir0 = {lm: seg_dirs(pos, lm) for lm in subtree}

            def seg_dev(d0, d1):
                """照片里的方向变了多少（度）、朝镜头的倾斜变了多少（度）。"""
                p0, p1 = d0 - np.dot(d0, cam) * cam, d1 - np.dot(d1, cam) * cam
                a2 = 0.0
                if np.linalg.norm(p0) > 0.2 and np.linalg.norm(p1) > 0.2:
                    a2 = np.degrees(np.arccos(np.clip(np.dot(_n(p0), _n(p1)), -1, 1)))
                e0 = np.degrees(np.arcsin(np.clip(np.dot(d0, cam), -1, 1)))
                e1 = np.degrees(np.arcsin(np.clip(np.dot(d1, cam), -1, 1)))
                return a2, abs(e1 - e0)

            cap_a = float(getattr(self, 'ang_cap', ANG_CAP))
            # v0.4.1：照片里的“方向”最多改 cap_a；朝镜头倾斜带来的“长度”变化放宽一些（DV_MULT 倍），方向优先
            cap_v = 2 * np.sin(np.radians(max(cap_a, 0.5) * DV_MULT) / 2)
            j0 = joint_fn(D, pos) if joint_fn else 0.0
            cnt = [0]
            # 手应该在身体（或头）的哪一侧：sides = {'arm_l': (+1 前 / -1 后, 'torso'|'head')}
            side_viol = self._side_checker(D, pos, C2A, sides, subtree)

            memo = {}

            def energy(params, mu):
                key = (mu,) + tuple(round(x, 2) for lm in sorted(params) for x in params[lm])
                if key in memo:
                    return memo[key]
                r = _energy(params, mu)
                memo[key] = r
                return r

            def _energy(params, mu):
                cnt[0] += 1
                Dn, pn = apply(params)
                mv = {}
                viol = 0.0; soft = 0.0
                tol = PEN_TOL * self.height
                for a, b, ta, tb in pairs:
                    V = []
                    for p, t in ((a, ta), (b, tb)):
                        if p in moving_parts:
                            g = mv.get((p, t))
                            if g is None:
                                Vp = self.posed(p, Dn, pn, t); c_ = Vp.sum(0) / len(Vp)
                                g = mv[(p, t)] = (Vp, c_, float(np.sqrt(((Vp - c_) ** 2).sum(1).max())))
                            V.append(g)
                        else:
                            V.append(static_g[(p, t)])
                    (VA, ca, ra), (VB, cb, rb) = V
                    dc = cb - ca; dd = float(np.sqrt(dc @ dc))
                    if dd > ra + rb + 2 * self.gap:          # 包围球都碰不到：肯定没穿
                        continue
                    V = (VA, VB)
                    d = sat_depth(V[0], V[1], self._axes(a, b, Dn, pn) + [(dc / max(dd, 1e-9))[None]])
                    if d > -self.gap:
                        soft += (d + self.gap) / self.height
                    if d > tol:
                        viol += (d - tol) / self.height
                sv = side_viol(Dn, pn, params)
                for lm in params:
                    if lm in weak:
                        o1 = float(np.dot(pn[subtree[lm][3]][1] - tc0, tf0)) * weak[lm]
                        if o1 < -0.01 * self.height:
                            sv += (-0.01 * self.height - o1) / self.height
                viol += sv * 50.0          # 手在身前/身后（前后判断）最优先：比角度上限还硬
                dev = MU_SOFT * soft
                for lm in params:
                    for d0, d1 in zip(dir0[lm], seg_dirs(pn, lm)):
                        # 照片里这一节的样子 = 方向在照片平面上的投影（长度 = 不缩短时 1）。两次投影的差同时管角度和长度：
                        # 正常长度的一节，差 0.21 ≈ 转了 12°；很短（朝着镜头）的一节翻个向也只算小差别
                        p0 = d0 - float(np.dot(d0, cam)) * cam; p1 = d1 - float(np.dot(d1, cam)) * cam
                        dv = float(np.sqrt(((p1 - p0) ** 2).sum()))
                        dev += (dv / DV_SCALE) ** 2 + abs(float(np.dot(d1 - d0, cam))) * 0.3
                        if dv > cap_v:
                            dev += CAP_W * (dv - cap_v) / DV_CAP
                        n0, n1 = float(np.sqrt(p0 @ p0)), float(np.sqrt(p1 @ p1))
                        if n0 > 0.35 and n1 > 0.35:
                            a2 = np.degrees(np.arccos(np.clip(float(p0 @ p1) / (n0 * n1), -1, 1)))
                            if a2 > cap_a:
                                dev += CAP_W * (a2 - cap_a) / ANG_CAP
                    su, sl, u, l = subtree[lm]
                    for q0, q1 in ((pos[u][1], pn[u][1]), (pos[l][1], pn[l][1])):     # 肘/腕（膝/踝）在照片里挪了多少
                        dj = q1 - q0; dj = dj - float(np.dot(dj, cam)) * cam
                        dev += 0.5 * float(dj @ dj) / (0.04 * self.height) ** 2
                    if len(params[lm]) > 4:
                        dev += 0.5 * (params[lm][4] / 15.0) ** 2
                    if len(params[lm]) > 5:
                        dev += 0.5 * (params[lm][5] / 30.0) ** 2
                jc = (max(0.0, joint_fn(Dn, pn) - j0) if joint_fn else 0.0)
                return mu * viol + dev + 0.5 * jc, viol, dev, Dn

            self._probe = (energy, _energy, apply)

            def _ks(lm):
                return range(2) if lm == 'neck' else (range(6) if lm in shoulder else range(4))

            def search(params, budget, mus=(30.0, 1500.0), step0=None):
                """罚函数逐步加大 + 模式搜索（每次在所有方向里挑最好的一步）。"""
                res = None
                for mu in mus:
                    E, viol, dev, Dn = energy(params, mu)
                    step = step0 or (8.0 if mu < 100 else 4.0)
                    while step >= 1.9 and cnt[0] < budget:
                        best = None
                        for lm in params:
                            for k in _ks(lm):
                                for sg in (1, -1):
                                    trial = {x: list(v) for x, v in params.items()}
                                    lo, hi = (-12, 22) if k == 4 else ((-45, 45) if k == 5 else (-85, 85))
                                    trial[lm][k] = float(np.clip(trial[lm][k] + sg * step, lo, hi))
                                    r = energy(trial, mu)
                                    if r[0] < E - 1e-9 and (best is None or r[0] < best[0][0]):
                                        best = (r, trial)
                        if best is None:
                            step /= 2
                        else:
                            (E, viol, dev, Dn), params = best
                    res = (viol, dev, params)
                    if viol == 0 and mu >= 20:
                        break
                # 已经不穿了：把多改的往回收
                if res[0] == 0:
                    step = 2.0
                    while step >= 0.9 and cnt[0] < budget + 120:
                        improved = False
                        for lm in params:
                            for k in _ks(lm):
                                if params[lm][k] == 0:
                                    continue
                                trial = {x: list(v) for x, v in params.items()}
                                trial[lm][k] -= np.sign(trial[lm][k]) * min(step, abs(trial[lm][k]))
                                r = energy(trial, 1500.0)
                                if r[1] == 0 and r[2] < res[1] - 1e-9:   # r[2] = 偏离 + 浅接触
                                    params, res = trial, (0.0, r[2], trial); improved = True
                        if not improved:
                            step /= 2
                return res

            def grid_seed(limbs):
                """粗网格：每条要让开的肢体单独试 上段倾斜 × 平面内 × 含肩 × 拧（其它肢体不动），
                再对各肢体最好的组合做一次细搜。角度上限内的选择全部都看过一遍，不会因为一步一步走被卡住。"""
                cur = {lm: [0.0] * 6 for lm in limbs}
                E0 = energy(cur, 1500.0)
                if E0[1] == 0:
                    return None
                pa = cap_a
                for rnd in range(2):          # 两轮：第二轮在别的肢体已经让开的基础上再看一次
                    if rnd and energy(cur, 1500.0)[1] == 0:
                        break
                    for lm in limbs:
                        if lm == 'neck':
                            continue
                        best = (energy(cur, 1500.0)[0], list(cur[lm]))
                        tilts = (-36, -24, -12, 0, 12, 24, 36)
                        plane = (-pa, -pa * 2 / 3, -pa / 3, 0, pa / 3, pa * 2 / 3, pa)
                        shs = (0, 15) if lm in shoulder else (0,)
                        tws = (0,)
                        lower = (-pa / 2, 0, pa / 2)
                        for a in tilts:
                            for b in plane:
                                for sh in shs:
                                    for tw in tws:
                                        trial = {x: list(v) for x, v in cur.items()}
                                        trial[lm] = [float(a), float(b), 0.0, 0.0, float(sh), float(tw)]
                                        r = energy(trial, 1500.0)
                                        if r[0] < best[0]:
                                            best = (r[0], trial[lm])
                        if lm in shoulder:      # 拧上臂：单独试几档
                            base = list(best[1])
                            for tw in (-30, -15, 15, 30):
                                trial = {x: list(v) for x, v in cur.items()}
                                trial[lm] = base[:5] + [float(tw)]
                                r = energy(trial, 1500.0)
                                if r[0] < best[0]:
                                    best = (r[0], trial[lm])
                        # 下一节（前臂/小腿）自己也可以在上限内动一点
                        base = list(best[1])
                        for al in (-24, 0, 24):
                            for bl in lower:
                                trial = {x: list(v) for x, v in cur.items()}
                                trial[lm] = base[:2] + [float(al), float(bl)] + base[4:]
                                r = energy(trial, 1500.0)
                                if r[0] < best[0]:
                                    best = (r[0], trial[lm])
                        cur[lm] = list(best[1])
                return cur

            # 多个起点：不动；以及每条肢体整体朝“它本来在的那一侧”（镜头前/后）多倾斜一些
            NP = 6
            seeds = [{lm: [0.0] * NP for lm in limbs}]
            gres = None
            if GRID:
                g = grid_seed(limbs)
                if g is not None:
                    # 网格最好的点再细搜（只用硬约束那一档，步长 3° → 1°）；最后和普通起点的结果按总代价比
                    gres = search({x: list(v) for x, v in g.items()}, cnt[0] + max_ev // 3, mus=(1500.0,), step0=3.0)
                    seeds.insert(0, g)
            if init:
                # 视频：先从上一帧的解开始找（相邻帧的“让开”方式一致，不会这一帧往前、下一帧往后地跳）
                seeds.insert(0, {lm: (list(init.get(lm, [0.0] * NP)) + [0.0] * NP)[:NP] for lm in limbs})
            torso_c = None
            if rig.has('Spine'):
                torso_c = pos[rig.real('Spine')][0]
            for ang in (25.0, 50.0):
                sd = {}
                for lm in limbs:
                    su, sl, u, l = subtree[lm]
                    endp = pos[l][1]
                    side = 1.0
                    if torso_c is not None:
                        side = -1.0 if np.dot(endp - torso_c, cam) > 0 else 1.0     # 在镜头前面 → 往镜头方向倾
                    du = _n(pos[u][1] - pos[u][0])
                    # 让末端更靠近镜头（side=1）：绕 cross(cam, du) 转正角会把 du 往 -cam 方向带
                    sgn = side * (1.0 if np.dot(_cross(_cross(cam, du), du), -cam) > 0 else -1.0)
                    sd[lm] = [sgn * ang, 0.0, 0.0, 0.0, 0.0, 0.0]
                seeds.append(sd)
            best = None if gres is None else (1500.0 * gres[0] + gres[1], gres)
            per = max_ev // max(1, len(seeds))
            for si, sd in enumerate(seeds):
                cnt0 = cnt[0]
                r = search({x: list(v) for x, v in sd.items()}, cnt0 + (per * 2 if si == 0 else per // 2))
                key = 1500.0 * r[0] + r[1]          # v0.4：按总代价比（不再“只要少穿一点，角度差多少都行”）
                if best is None or key < best[0]:
                    best = (key, r)
                if r[0] == 0:       # v0.4：第一个起点（不动开始）就满足硬约束 → 不再试别的（最小改动）
                    break
            viol, devv, params = best[1]
            return viol, devv, params, dict(apply=apply, cnt=cnt, seg_dev=seg_dev, dir0=dir0, seg_dirs=seg_dirs)
        viol, devv, params, hp = run(limbs)
        if viol > 0:
            # 只动胳膊解不开：把穿插里涉及的腿也加进来再试一次
            pos_ = pos
            more = list(limbs)
            for a, b, d in bad:
                for x in (LIMB_OF.get(a), LIMB_OF.get(b)):
                    if x and x not in more and x in subtree:
                        more.append(x)
                if 'head' in (a, b) and 'neck' in subtree and 'neck' not in more:
                    more.append('neck')
            if len(more) > len(limbs):
                r2 = run(more)
                if 1500.0 * r2[0] + r2[1] < 1500.0 * viol + devv:
                    viol, devv, params, hp = r2
                    limbs = more
        if viol > 0 and R3_MULT > 0 and False:
            # v0.4 不再加时：解不开说明这个角度下本来就会碰到（角色比例），留下浅接触
            r3 = run(limbs, int(max_evals * R3_MULT))
            if (r3[0], r3[1]) < (viol, devv):
                viol, devv, params, hp = r3
        Dn, _ = hp['apply'](params)
        rep['evals'] = hp['cnt'][0]
        rep['fallback'] = None
        pn_ = fk(Dn)
        left = [(a, b) for a, b, d in self.check(Dn, pn_) if d > 0]
        # v0.4：不再“把胳膊收回静止姿势”保证不穿（那样和照片差太多）；剩下的浅接触如实报告
        seg_dev, dir0, seg_dirs = hp['seg_dev'], hp['dir0'], hp['seg_dirs']
        pn = fk(Dn)
        after = self.check(Dn, pn)
        rep['after_n'] = sum(1 for _, _, d in after if d > 0)
        rep['after_max'] = max([0.0] + [d for _, _, d in after]) / self.height
        rep['after_min_gap'] = min([-d for _, _, d in after] + [9]) / self.height
        rep['after_pairs'] = [(a, b, round(d / self.height, 4)) for a, b, d in after if d > -self.gap]
        for lm, prm in params.items():
            rep['moved'][LIMB_ZH[lm]] = [round(x, 1) for x in prm]
            devs = [seg_dev(d0, d1) for d0, d1 in zip(dir0[lm], seg_dirs(pn, lm))]
            rep['dev_deg'][LIMB_ZH[lm]] = dict(photo=round(float(max(a for a, _ in devs)), 1),
                                              tilt=round(float(max(e for _, e in devs)), 1))
        rep['ok'] = rep['after_n'] == 0
        rep['after_hard'] = sum(1 for _, _, d in after if d > PEN_TOL * self.height)
        rep['params'] = {lm: [float(x) for x in prm] for lm, prm in params.items()}
        return Dn, rep
