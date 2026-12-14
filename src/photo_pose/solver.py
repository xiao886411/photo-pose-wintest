# -*- coding: utf-8 -*-
"""3D 关键点 -> 骨骼旋转（正向运动学，只用 numpy，不依赖 bpy，方便单独测试）。

坐标约定
  相机空间（模型输出）：x 向右、y 向下、z 远离相机。
  骨架空间（armature space）：Blender 骨架对象自己的坐标，骨骼 matrix_local 所在空间。
  角色空间：由骨架静止姿势算出的 [左, 后, 上] 三个方向（与骨骼朝向/roll 无关）。
    照片里人“正对镜头” = 角色保持它静止时的朝向。

骨骼旋转算法
  每根骨骼求一个“相对静止姿势的旋转” D（骨架空间 3x3）。子骨骼默认继承父骨骼的 D；
  四肢只做“摆动”（把继承来的方向转到目标方向的最短旋转），躯干/头/手/脚用两个方向定一个完整朝向。
  最终写给 Blender 的局部旋转 basis = Rest_b^-1 · D_parent^-1 · D_b · Rest_b，
  与骨骼 roll、静止姿势（T/A 姿势）无关。
"""
import numpy as np

# ---------------------------------------------------------------- 关键点编号（COCO-WholeBody 133）
NOSE, LEYE, REYE, LEAR, REAR = 0, 1, 2, 3, 4
LSH, RSH, LELB, RELB, LWRI, RWRI = 5, 6, 7, 8, 9, 10
LHIP, RHIP, LKNE, RKNE, LANK, RANK = 11, 12, 13, 14, 15, 16
LBTOE, LSTOE, LHEEL, RBTOE, RSTOE, RHEEL = 17, 18, 19, 20, 21, 22
LHAND0, RHAND0 = 91, 112          # 手 21 点起始编号：0 手腕，1-4 拇指，5-8 食指，9-12 中指，13-16 无名指，17-20 小指

FLIP = list(range(133))           # 左右镜像时的编号互换表
for a, b in [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 20), (18, 21), (19, 22)]:
    FLIP[a], FLIP[b] = b, a
for i in range(21):
    FLIP[91 + i], FLIP[112 + i] = 112 + i, 91 + i
# 脸部 68 点（23-90）镜像
_FACE = {}
for a, b in list(zip(range(0, 8), range(16, 8, -1))) + list(zip(range(17, 22), range(26, 21, -1))) + \
        list(zip(range(31, 33), range(35, 33, -1))) + list(zip(range(36, 40), range(45, 41, -1))) + \
        [(40, 47), (41, 46)] + list(zip(range(48, 51), range(54, 51, -1))) + list(zip(range(55, 57), range(59, 57, -1))) + \
        list(zip(range(60, 62), range(64, 62, -1))) + [(65, 67)]:
    FLIP[23 + a], FLIP[23 + b] = 23 + b, 23 + a

# ---------------------------------------------------------------- 逻辑骨骼名
FINGERS = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky']
LOGICAL = ['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head']
for s in ('Left', 'Right'):
    LOGICAL += [s + 'Shoulder', s + 'Arm', s + 'ForeArm', s + 'Hand', s + 'UpLeg', s + 'Leg', s + 'Foot', s + 'ToeBase']
    for f in FINGERS:
        LOGICAL += ['%sHand%s%d' % (s, f, i) for i in (1, 2, 3)]
LOGICAL_EXTRA = ['HeadTop_End', 'LeftToe_End', 'RightToe_End'] + \
    ['%sHand%s4' % (s, f) for s in ('Left', 'Right') for f in FINGERS]

# 常见成年人骨长（米），只用来把照片里的 x/y 换算成与深度 z 同样的单位
CANON = [(LHIP, LKNE, .43), (LKNE, LANK, .42), (RHIP, RKNE, .43), (RKNE, RANK, .42),
         (LSH, LELB, .29), (LELB, LWRI, .26), (RSH, RELB, .29), (RELB, RWRI, .26),
         (LSH, RSH, .36), (LHIP, RHIP, .20), (LSH, LHIP, .50), (RSH, RHIP, .50)]


def _n(v):
    v = np.asarray(v, float)
    l = np.linalg.norm(v)
    return v / l if l > 1e-9 else v * 0


def swing(u, v):
    """把方向 u 转到 v 的最短旋转（3x3）。"""
    u, v = _n(u), _n(v)
    c = float(np.clip(np.dot(u, v), -1, 1))
    ax = np.cross(u, v)
    s = np.linalg.norm(ax)
    if s < 1e-8:
        if c > 0:
            return np.eye(3)
        # 180°：找一个垂直轴
        p = np.array([1., 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1., 0])
        return axis_angle(_n(np.cross(u, p)), np.pi)
    return axis_angle(ax / s, np.arctan2(s, c))


def axis_angle(ax, ang):
    ax = _n(ax)
    x, y, z = ax
    c, s = np.cos(ang), np.sin(ang)
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def frame(a, b):
    """主方向 a、副方向 b -> 正交基（列向量）。"""
    a = _n(a)
    b = _n(b - np.dot(b, a) * a)
    return np.stack([a, b, np.cross(a, b)], 1)


def align(a1, b1, a2, b2):
    """把 (a1,b1) 对齐到 (a2,b2) 的旋转。"""
    return frame(a2, b2) @ frame(a1, b1).T


def rot_angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def scale_rot(R, t):
    """把旋转 R 的角度乘以 t（轴不变）。"""
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return np.eye(3)
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(ax) < 1e-8:   # ~180°
        w, V = np.linalg.eigh((R + R.T) / 2)
        ax = V[:, np.argmax(w)]
    return axis_angle(ax, ang * t)


def slerp_rot(R1, R2, t):
    return scale_rot(R2 @ R1.T, t) @ R1


# ---------------------------------------------------------------- 关键点预处理
def prepare_points(kp3d, score, mirror=False, facing_deg=0.0, thr=0.3, depth_fix=True, plaus=True, user_flip=None, prev_plaus=None, prev_face=None):
    """模型输出 -> 角色空间点（x=左, y=后, z=上；单位≈米，骨盆中心为原点）。
    plaus=True：v0.3 按现实合理性重新判断四肢前后（见 plaus.py）；user_flip：用户手动“前后翻转”的肢体。
    返回 (P (133,3), ok (133,) bool, info)。"""
    k = np.array(kp3d, float).copy()
    s = np.array(score, float).copy()
    if mirror:
        k = k[FLIP]; s = s[FLIP]
        k[:, 0] = -k[:, 0]
    # x/y 与 z 的单位换算：用常见人体骨长做一维最小二乘（z 视为米）
    A, y, w = [], [], []
    for a, b, L in CANON:
        if s[a] < thr or s[b] < thr:
            continue
        d = k[a] - k[b]
        A.append(d[0] ** 2 + d[1] ** 2); y.append(L * L - d[2] ** 2); w.append(min(s[a], s[b]))
    if len(A) >= 3:
        A, y, w = map(np.array, (A, y, w))
        k2 = np.sum(w * A * y) / max(1e-9, np.sum(w * A * A))
        kxy = float(np.sqrt(max(k2, 1e-4)))
    else:
        kxy = 0.5
    P = np.stack([k[:, 0] * kxy, k[:, 2], -k[:, 1] * kxy], 1)   # 相机 (x,y,z) -> 角色 (左=x, 后=z, 上=-y)
    pel = (P[LHIP] + P[RHIP]) / 2
    P -= pel
    n_fix = depth_from_length(P, s >= thr) if depth_fix else 0
    n_straight = chord_limit(P, s >= thr) if depth_fix else 0
    pinfo = None
    if plaus or user_flip:
        from . import plaus as PL
        if plaus:
            P, pinfo = PL.disambiguate(P, s, s >= thr, user_flip=user_flip, prev=prev_plaus)
        else:
            P, pinfo = PL.manual_only(P, s >= thr, user_flip)
    cam = np.array([0.0, 1.0, 0.0])                 # 镜头视线方向（角色空间）
    # v0.4：头的朝向用脸部 2D 点拟合（见 headpose.py），不再靠模型猜的眼/耳深度
    face = None
    try:
        from . import headpose as HP
        fr = HP.fit(k[:, :2], s, thr, prev=prev_face)
        if fr is not None and fr['conf'] > 0.3:
            c2ch = lambda v: np.array([v[0], v[2], -v[1]])          # 相机 (x 右, y 下, z 远) -> 角色 (左, 后, 上)
            face = dict(left=_n(c2ch(fr['left'])), up=_n(c2ch(fr['up'])), conf=fr['conf'],
                        yaw=fr['yaw'], pitch=fr['pitch'], roll=fr['roll'], err=fr['err'], R=fr['R'])
    except Exception:  # noqa
        face = None
    if facing_deg:
        Rf = axis_angle([0, 0, 1], np.radians(facing_deg))
        P = P @ Rf.T
        cam = Rf @ cam
        if face is not None:
            face['left'] = Rf @ face['left']; face['up'] = Rf @ face['up']
    return P, s >= thr, dict(kxy=kxy, depth_fixed=n_fix, chord_fixed=n_straight, plaus=pinfo, cam=cam, face=face)


# 头相对胸口的人体极限（度）：左右转、抬头/低头、歪头
HEAD_LIM = dict(yaw=80.0, pitch=45.0, roll=40.0)


def head_ypr(Rc):
    """角色空间 (左, 后, 上) 里的相对旋转 Rc = Rz(yaw)·Rx(pitch)·Ry(roll) -> (yaw, pitch, roll) 度。"""
    b = np.arcsin(np.clip(Rc[2, 1], -1, 1))
    a = np.arctan2(-Rc[0, 1], Rc[1, 1])
    c = np.arctan2(-Rc[2, 0], Rc[2, 2])
    return np.degrees(a), np.degrees(b), np.degrees(c)


def head_from_ypr(y, p, r):
    return axis_angle([0, 0, 1], np.radians(y)) @ axis_angle([1, 0, 0], np.radians(p)) @ axis_angle([0, 1, 0], np.radians(r))


def clamp_head(R_head, R_up, C2A, lim=None):
    """头相对胸口限制在人体范围内。返回 (R_head, (yaw, pitch, roll) 夹之前, 是否夹过)。"""
    lim = lim or HEAD_LIM
    Rc = C2A.T @ (R_up.T @ R_head) @ C2A
    y, p, r = head_ypr(Rc)
    y2, p2, r2 = (float(np.clip(y, -lim['yaw'], lim['yaw'])), float(np.clip(p, -lim['pitch'], lim['pitch'])),
                  float(np.clip(r, -lim['roll'], lim['roll'])))
    if (y2, p2, r2) == (y, p, r):
        return R_head, (y, p, r), False
    return R_up @ C2A @ head_from_ypr(y2, p2, r2) @ C2A.T, (y, p, r), True


_HAND_L = list(range(LHAND0, LHAND0 + 21)); _HAND_R = list(range(RHAND0, RHAND0 + 21))
_FOOT_L = [LBTOE, LSTOE, LHEEL]; _FOOT_R = [RBTOE, RSTOE, RHEEL]
# (起点, 终点, 常见长度, 终点之后跟着一起移动的点, 是否“根段”)
_CHAINS = [(LSH, LELB, .29, [LWRI] + _HAND_L, True), (LELB, LWRI, .26, _HAND_L, False),
           (RSH, RELB, .29, [RWRI] + _HAND_R, True), (RELB, RWRI, .26, _HAND_R, False),
           (LHIP, LKNE, .43, [LANK] + _FOOT_L, True), (LKNE, LANK, .42, _FOOT_L, False),
           (RHIP, RKNE, .43, [RANK] + _FOOT_R, True), (RKNE, RANK, .42, _FOOT_R, False)]


def depth_from_length(P, ok):
    """照片里明显“缩短”的四肢（朝向或背向镜头），按常见骨长补足深度。
    模型给的深度方向（前/后）保留；只有模型深度明显不够时才加大。角色空间 y = 深度（远离镜头为正）。"""
    n = 0
    up = P[LSH] + P[RSH] - P[LHIP] - P[RHIP]
    left = P[LHIP] - P[RHIP] + P[LSH] - P[RSH]
    fwd = np.cross(_n(left), _n(up))           # 人自己的“前”
    for a, b, Lc, follow, root in _CHAINS:
        if not (ok[a] and ok[b]):
            continue
        d = P[b] - P[a]
        lxy = np.hypot(d[0], d[2])
        need = np.sqrt(max(0.0, (0.9 * Lc) ** 2 - lxy ** 2))
        dz = d[1]
        if need <= abs(dz):
            # v0.6：反过来也查——照片里这节已经差不多是全长，模型却给了很大的深度（等于把这节骨头拉长了，
            # 常见于背对/正对镜头时膝盖、手肘被猜成“朝镜头弯”）：把深度收回到骨长允许的范围（方向保留）
            cap = np.sqrt(max(0.0, (1.1 * Lc) ** 2 - lxy ** 2))
            if abs(dz) > cap + 0.01:
                add = np.sign(dz) * cap - dz
                P[b, 1] += add
                for i in follow:
                    P[i, 1] += add
                n += 1
            continue
        sgn = np.sign(dz)
        if abs(dz) < 0.02:
            sgn = np.sign(fwd[1]) if (root and abs(fwd[1]) > 0.2) else (sgn or 1.0)
        add = sgn * need - dz
        P[b, 1] += add
        for i in follow:
            P[i, 1] += add
        n += 1
    return n


_CHORDS = [(LHIP, LKNE, LANK, _FOOT_L), (RHIP, RKNE, RANK, _FOOT_R),
           (LSH, LELB, LWRI, _HAND_L), (RSH, RELB, RWRI, _HAND_R)]


def chord_limit(P, ok, slack=np.radians(8)):
    """v0.6：膝/肘弯多少，照片本身就给了上限——髋到脚踝（肩到手腕）在照片里的直线距离，不可能比三维里的直线距离还长。
    弯得越多，三维直线距离越短；照片里这段距离已经接近“腿伸直”的长度时，就不可能弯 60°。
    模型（和按骨长补深度）猜出的弯曲超过这个上限时，把膝/肘的深度往“髋-踝连线”上收，直到弯曲不超过上限（照片里的位置不动）。
    角色空间 y = 深度。返回改了几处。"""
    n = 0
    for a, b, c, follow in _CHORDS:
        if not (ok[a] and ok[b] and ok[c]):
            continue
        u = P[b] - P[a]; l = P[c] - P[b]
        L1, L2 = np.linalg.norm(u), np.linalg.norm(l)
        if L1 < 1e-6 or L2 < 1e-6:
            continue
        ch = P[c] - P[a]
        c2 = np.hypot(ch[0], ch[2])                       # 照片里的直线距离（米）
        cos_min = (c2 * c2 - L1 * L1 - L2 * L2) / (2 * L1 * L2)
        if cos_min <= -1:
            continue
        th_max = np.arccos(np.clip(cos_min, -1, 1))          # 弯曲角（0 = 伸直）的上限
        th = np.arccos(np.clip(np.dot(u, l) / (L1 * L2), -1, 1))
        if th <= th_max + slack:
            continue
        # 深度往连线上收：t=1 原样，t=0 膝/肘的深度正好在髋-踝连线上
        tb = np.hypot(u[0], u[2]) / max(1e-6, np.hypot(u[0], u[2]) + np.hypot(l[0], l[2]))
        y_line = P[a, 1] + tb * (P[c, 1] - P[a, 1])
        y0 = P[b, 1]
        lo_, hi_ = 0.0, 1.0
        for _ in range(20):
            t = (lo_ + hi_) / 2
            q = P[b].copy(); q[1] = y_line + t * (y0 - y_line)
            uu = q - P[a]; ll = P[c] - q
            tt = np.arccos(np.clip(np.dot(uu, ll) / (np.linalg.norm(uu) * np.linalg.norm(ll)), -1, 1))
            if tt > th_max + slack:
                hi_ = t
            else:
                lo_ = t
        P[b, 1] = y_line + lo_ * (y0 - y_line)
        n += 1
    return n


# ---------------------------------------------------------------- 骨架描述
class Rig:
    """bones: {逻辑名或真实名: dict(parent=名或None, rest=4x4 matrix_local, head=3, tail=3)}
    names: 逻辑名 -> 真实骨骼名"""

    def __init__(self, bones, names, world_up_arm=(0, 0, 1)):
        self.bones = bones
        self.names = names
        self.world_up = _n(world_up_arm)
        self.order = self._order()

    def _order(self):
        out, seen = [], set()

        def visit(b):
            if b in seen:
                return
            p = self.bones[b]['parent']
            if p is not None and p in self.bones:
                visit(p)
            seen.add(b); out.append(b)
        for b in self.bones:
            visit(b)
        return out

    def has(self, lg):
        return lg in self.names

    def real(self, lg):
        return self.names.get(lg)

    def R(self, b):
        return np.asarray(self.bones[b]['rest'], float)[:3, :3]

    def head(self, lg):
        return np.asarray(self.bones[self.names[lg]]['head'], float)

    def tail(self, lg):
        return np.asarray(self.bones[self.names[lg]]['tail'], float)

    def ydir(self, lg):
        return _n(self.tail(lg) - self.head(lg))

    def char_frame(self):
        """静止姿势下角色的 左/后/上（骨架空间）。"""
        left = self.head('LeftUpLeg') - self.head('RightUpLeg')
        top = self.head('Neck') if self.has('Neck') else self.head('Head')
        up = _n(top - self.head('Hips'))
        left = _n(left - np.dot(left, up) * up)
        back = np.cross(up, left)          # 左 × 上 = 前  =>  上 × 左 = 后
        return left, back, up


# ---------------------------------------------------------------- 主求解
DEFAULT_TWEAKS = dict(arm_bend_l=0.0, arm_bend_r=0.0, leg_bend_l=0.0, leg_bend_r=0.0,
                      arm_spread=0.0, leg_spread=0.0, finger_curl=0.0, lean=0.0)


def solve(rig, P, ok, tweaks=None, hands=True, floor=True, contacts=None, cam=None, sides=None, face=None, mesh=None, root=None, init=None, limb_prev=None):
    """返回 dict(basis={真实骨名: 3x3}, hips_delta=骨架空间平移, D={真实骨名: 3x3}, used=[逻辑名])
    contacts：contact.Contacts（角色网格），给了就做“不穿模”修正；cam：角色空间里镜头视线方向。
    v0.4：face = prepare_points 的 info['face']（脸部拟合）；mesh = 只用来“按网格最低点贴地”的 Contacts（不做防穿模时也能贴地）；
    root = 角色空间平移（按照片位置摆放，竖直分量在贴地时会被覆盖）；init = 上一帧的防穿模参数（视频连续）。"""
    tw = dict(DEFAULT_TWEAKS); tw.update(tweaks or {})
    L, B, U = rig.char_frame()
    C2A = np.stack([L, B, U], 1)            # 角色空间 -> 骨架空间
    Q = P @ C2A.T                           # 点转到骨架空间
    ok = np.array(ok, bool).copy()          # v0.6：看不见的腿会补“推断点”，不改调用方的数组
    fwd = -B
    D = {}                                  # 真实骨名 -> 相对静止的旋转
    used = []

    def Dp(b):
        p = rig.bones[b]['parent']
        while p is not None and p not in D:
            p = rig.bones[p]['parent'] if p in rig.bones else None
        return D[p] if p is not None else np.eye(3)

    def ok_all(*ids):
        return all(ok[i] for i in ids)

    def mid(a, b):
        return (Q[a] + Q[b]) / 2

    # ---------- 躯干
    have_torso = ok_all(LSH, RSH, LHIP, RHIP)
    if have_torso:
        up_t = mid(LSH, RSH) - mid(LHIP, RHIP)
        if tw['lean']:
            up_t = axis_angle(L, -np.radians(tw['lean'])) @ up_t   # 前倾：绕“左”轴把上方向往前倒
        R_low = align(U, L, up_t, Q[LHIP] - Q[RHIP])
        R_up = align(U, L, up_t, Q[LSH] - Q[RSH])
    elif ok_all(LSH, RSH):
        # v0.6：腰以下不在画面里（半身镜头很常见）：以前整个身子就留在“正对镜头”，现在用两肩定朝向，
        # 上方向默认竖直（看得见一侧髋就用它），脸的朝向用来判断是正面还是背面（和身子差 100° 以上就是肩的前后判反了）
        left_t = Q[LSH] - Q[RSH]
        up_t = U.copy()
        for h_ in (LHIP, RHIP):
            if ok[h_]:
                v_ = mid(LSH, RSH) - Q[h_]
                v_ = v_ - np.dot(v_, _n(left_t)) * _n(left_t)
                if np.dot(_n(v_), U) > 0.5:
                    up_t = _n(_n(v_) + U)
                break
        if face is not None:
            ff = np.cross(C2A @ face['left'], C2A @ face['up'])
            tf = np.cross(_n(left_t), up_t)
            ffh = ff - np.dot(ff, U) * U; tfh = tf - np.dot(tf, U) * U
            if np.linalg.norm(ffh) > 0.3 and np.linalg.norm(tfh) > 0.3 and np.dot(_n(ffh), _n(tfh)) < -0.17:
                left_t = left_t - 2 * np.dot(left_t, B) * B
        if tw['lean']:
            up_t = axis_angle(L, -np.radians(tw['lean'])) @ up_t
        R_up = align(U, L, up_t, left_t)
        lh = left_t - np.dot(left_t, U) * U
        R_low = align(U, L, U, lh) if np.linalg.norm(lh) > 1e-6 else np.eye(3)
    else:
        R_low = R_up = np.eye(3)
    spine = [lg for lg in ('Spine', 'Spine1', 'Spine2') if rig.has(lg)]
    if rig.has('Hips'):
        D[rig.real('Hips')] = R_low; used.append('Hips')
    for i, lg in enumerate(spine):
        D[rig.real(lg)] = slerp_rot(R_low, R_up, (i + 1) / len(spine)); used.append(lg)
    # 锁骨跟随胸口
    for s in ('Left', 'Right'):
        if rig.has(s + 'Shoulder'):
            D[rig.real(s + 'Shoulder')] = R_up

    # ---------- 头
    R_head = None
    head_info = dict(src='none')
    if rig.has('Head') and face is not None:
        # v0.4：脸部 2D 点拟合出的“左”“上”
        R_head = align(L, U, C2A @ face['left'], C2A @ face['up'])
        head_info = dict(src='face', conf=round(face['conf'], 2))
    elif rig.has('Head') and ok_all(LEAR, REAR, LEYE, REYE):
        left_h = Q[LEAR] - Q[REAR]
        f_h = mid(LEYE, REYE) - mid(LEAR, REAR)
        # 眼睛比耳屏略高：按解剖常识（法兰克福平面）把“眼-耳”方向往下压 12° 当作脸的正前方
        f_h = axis_angle(left_h, np.radians(12)) @ f_h
        up_h = np.cross(_n(f_h), _n(left_h))
        R_head = align(L, U, left_h, up_h)
        head_info = dict(src='ears')
    if R_head is not None:
        # 头相对胸口：左右转 ≤80°、抬/低头 ≤45°、歪头 ≤40°（超出就夹到极限，不会“仰头看天”）
        R_head, ypr, clamped = clamp_head(R_head, R_up, C2A)
        head_info.update(ypr=[round(float(x), 1) for x in ypr], clamped=clamped)
    if rig.has('Neck'):
        D[rig.real('Neck')] = slerp_rot(R_up, R_head, 0.4) if R_head is not None else R_up
    if rig.has('Head'):
        D[rig.real('Head')] = R_head if R_head is not None else D.get(rig.real('Neck'), R_up)
        used.append('Head')

    # ---------- 四肢（摆动 + 用肘/膝的弯曲平面定扭转）
    cam_arm = _n(C2A @ np.asarray(cam, float)) if cam is not None else _n(C2A @ np.array([0.0, 1.0, 0.0]))
    flips_auto = []

    def limb(s, upper, lower, a, b, c, bend_dir, bend_scale, spread):
        hang = False
        if not (rig.has(upper) and rig.has(lower) and ok_all(a, b)):
            # 胳膊肘看不到（人出画、被挡）：不再留在绑定姿势（T 字/张开），让胳膊自然垂在身体两侧
            if not (upper.endswith('Arm') and rig.has(upper) and rig.has(lower)):
                return False
            hang = True
        full = bool(ok[c]) and not hang      # 手腕/脚踝看不到（被裁掉或挡住）时只摆上段
        bu, bl = rig.real(upper), rig.real(lower)
        if hang:
            sd = 1.0 if s == 'Left' else -1.0
            u_t = R_up @ _n(-U + 0.12 * sd * L + 0.05 * fwd)
            l_t = R_up @ _n(-U + 0.05 * sd * L + 0.25 * fwd)
            full = True
        else:
            u_t = Q[b] - Q[a]
            l_t = Q[c] - Q[b] if full else u_t
        if spread:  # 张开：绕前方向轴把整条胳膊/腿往外转
            side = 1 if s == 'Left' else -1
            Rsp = axis_angle(fwd, side * np.radians(spread) * (1 if upper.endswith('Arm') else -1))
            # 胳膊：正角度 = 往上抬；腿：正角度 = 往外分
            u_t, l_t = Rsp @ u_t, Rsp @ l_t
        Dpar = Dp(bu)
        u_rest = rig.ydir(upper)
        u_inh = Dpar @ u_rest
        Rs = swing(u_inh, u_t)
        # 扭转：让关节的弯曲轴与目标弯曲平面一致
        h_rest = _n(np.cross(u_rest, bend_dir))
        h_now = Rs @ Dpar @ h_rest
        cr = np.cross(_n(u_t), _n(l_t))
        bend = np.linalg.norm(cr)
        is_leg = upper.endswith('UpLeg')
        twist_rng = np.radians(60 if is_leg else 100)      # 大腿内外旋 / 上臂扭转的大致范围
        hyper = np.radians(5 if is_leg else 10)             # 膝 / 肘最多反弓

        def plan_twist(l_):
            """给定下段方向，两种解释二选一（视频里膝/肘接近伸直或前后深度一抖，弯曲方向就反过来，以前会让大腿/上臂瞬间拧 90～160°）：
            A：照这个弯曲方向拧过去；B：少拧半圈，关节算“反弓”、再夹到上限。返回 (扭转角, 代价)。"""
            cr_ = np.cross(_n(u_t), _n(l_))
            bend_ = np.linalg.norm(cr_)
            if bend_ <= 0.05 or np.linalg.norm(h_rest) <= 0.5:
                # 几乎伸直：不扭；如果是往反方向折的，按反弓量计代价
                return 0.0, 0.0
            h_t = cr_ / bend_
            ang_ = np.arctan2(np.dot(np.cross(h_now, h_t), _n(u_t)), np.dot(h_now, h_t))
            theta = np.arctan2(bend_, np.dot(_n(u_t), _n(l_)))
            angB = ang_ - np.sign(ang_) * np.pi
            cA = max(0.0, abs(ang_) - twist_rng)
            cB = max(0.0, abs(angB) - twist_rng) + 2.0 * max(0.0, theta - hyper)
            w_ = min(1.0, (bend_ - 0.05) / 0.25)
            return (ang_ * w_, cA) if cA <= cB else (angB * w_, cB)
        tw_ang = 0.0
        if full:
            ang1, c1 = plan_twist(l_t)
            tw_ang = ang1
            # 单目深度歧义：脚踝/手腕相对膝/肘可能其实在另一侧（前后翻了）。翻过来更像真人（代价明显更小）就用翻过来的
            #   视频：上一帧翻没翻也算进来（换一种解释要多付代价），免得在两种解释之间来回跳
            if cam_arm is not None:
                l2 = l_t - 2 * np.dot(l_t, cam_arm) * cam_arm
                ang2, c2 = plan_twist(l2)
                was = bool((limb_prev or {}).get(lower, False))
                sw = np.radians(25)
                c1e = c1 + (sw if was else 0.0)
                c2e = c2 + np.radians(10) + (0.0 if was else sw)
                if c2e < c1e:
                    l_t, tw_ang = l2, ang2
                    flips_auto.append(lower)
        Rs = axis_angle(u_t, tw_ang) @ Rs
        if full:
            # 反弓超过上限：把下段夹回到上限（看成伸直），不让膝盖/手肘往反方向折
            h_fin = Rs @ Dpar @ h_rest
            if np.linalg.norm(h_fin) > 0.5:
                nu, nl = _n(u_t), _n(l_t)
                sb = np.arctan2(np.dot(np.cross(nu, nl), _n(h_fin)), np.dot(nu, nl))
                if sb < -hyper:
                    l_t = (axis_angle(_n(h_fin), -hyper) @ nu) * np.linalg.norm(l_t)
        D[bu] = Rs @ Dpar
        if not full:
            used.append(upper)
            return True
        # 下段
        l_inh = D[bu] @ rig.ydir(lower)
        Rl = swing(l_inh, l_t)
        if bend_scale:
            Rl = scale_rot(Rl, max(0.0, 1 + bend_scale))
        D[bl] = Rl @ D[bu]
        used.extend([upper, lower])
        return True

    for s, (sh, el, wr, hi, kn, an) in (('Left', (LSH, LELB, LWRI, LHIP, LKNE, LANK)),
                                         ('Right', (RSH, RELB, RWRI, RHIP, RKNE, RANK))):
        lo = s[0].lower()
        limb(s, s + 'Arm', s + 'ForeArm', sh, el, wr, fwd, tw['arm_bend_' + lo], tw['arm_spread'])
        limb(s, s + 'UpLeg', s + 'Leg', hi, kn, an, -fwd, tw['leg_bend_' + lo], tw['leg_spread'])

    # ---------- v0.6：看不见的腿（被画面裁掉/挡住）不再跟着骨盆乱转，按站/坐推断一个合理姿势，并在状态栏标明
    inferred = {}
    mode = str(tw.get('unseen_legs', 'AUTO')).upper()
    legs = (('Left', LHIP, LKNE, LANK), ('Right', RHIP, RKNE, RANK))
    unseen = [x for x in legs if rig.has(x[0] + 'UpLeg') and rig.has(x[0] + 'Leg') and (x[0] + 'Leg') not in used]
    if unseen and mode != 'KEEP':
        Rp = D.get(rig.real('Hips'), np.eye(3)) if rig.has('Hips') else np.eye(3)
        f_h = Rp @ fwd; f_h = f_h - np.dot(f_h, U) * U          # 骨盆朝前、放平
        f_h = _n(f_h) if np.linalg.norm(f_h) > 1e-6 else fwd
        posture = mode
        if mode == 'AUTO':
            # 证据只认看得见的大腿：有一条大腿看得见且接近水平 = 坐；看得见且往下 = 站。
            # 一条都看不见：沿用上一帧的判断（视频），没有上一帧就按站。v0.6 第一版用“上身后靠”判断坐，实测会站/坐来回跳，已去掉
            posture = str((limb_prev or {}).get('_legs', 'STAND'))
            for _s, h_, k_, a_ in legs:
                if ok[h_] and ok[k_]:
                    th = _n(Q[k_] - Q[h_])
                    c_ = np.dot(th, -U)
                    if c_ < 0.45:
                        posture = 'SIT'
                    elif c_ > 0.65:
                        posture = 'STAND'
                    break                                   # 中间地带：沿用上一帧，免得来回跳
        for s, hi, kn, an in unseen:
            side = 1 if s == 'Left' else -1
            Lh = _n(np.cross(U, f_h)) * (1 if np.dot(np.cross(U, f_h), L) > 0 else -1)   # 角色的“左”（放平）
            if posture == 'SIT':
                thigh = _n(f_h * np.cos(np.radians(10)) - U * np.sin(np.radians(10)) + side * Lh * 0.12)
                shin = _n(-U + f_h * 0.12)
            elif posture == 'KNEEL':
                thigh = _n(-U * 0.95 + f_h * 0.3 + side * Lh * 0.08)
                shin = _n(-f_h)
            else:
                thigh = _n(-U + side * Lh * 0.05)
                shin = _n(-U + f_h * 0.03)
            h0 = Q[hi] if ok[hi] else (Q[LHIP if s == 'Right' else RHIP] - side * Lh * 0.1 if ok[LHIP if s == 'Right' else RHIP] else np.zeros(3))
            Q[hi] = h0
            if ok[kn] and ok[hi]:
                # 膝盖看得见、脚踝看不见：大腿照看到的摆，只推小腿——大腿接近水平就让小腿自然垂下，否则顺着大腿（微弯）
                th = _n(Q[kn] - h0)
                if np.dot(th, -U) < 0.55:
                    shin = _n(-U + f_h * 0.12)
                else:
                    shin = _n(th + f_h * 0.05)
                Q[an] = Q[kn] + shin * 0.42
            else:
                Q[kn] = h0 + thigh * 0.45; Q[an] = Q[kn] + shin * 0.42
            ok[hi] = ok[kn] = ok[an] = True
            for b in (rig.real(s + 'UpLeg'), rig.real(s + 'Leg')):
                D.pop(b, None)
            if s + 'UpLeg' in used:
                used.remove(s + 'UpLeg')
            lo = s[0].lower()
            limb(s, s + 'UpLeg', s + 'Leg', hi, kn, an, -fwd, tw['leg_bend_' + lo], 0.0)
            inferred[s + 'Leg'] = posture
            for f in (s + 'Foot',):
                if rig.has(f):
                    D.pop(rig.real(f), None)

    # ---------- 脚
    for s, (an, bt, st, he) in (('Left', (LANK, LBTOE, LSTOE, LHEEL)), ('Right', (RANK, RBTOE, RSTOE, RHEEL))):
        lg = s + 'Foot'
        if not rig.has(lg):
            continue
        b = rig.real(lg)
        Dpar = Dp(b)
        if ok_all(an, bt, st):
            toe = (Q[bt] + Q[st]) / 2
            side_t = Q[st] - Q[bt]                      # 大脚趾 -> 小脚趾 = 脚的外侧
            side_r = L if s == 'Left' else -L
            f_rest = (rig.head(s + 'ToeBase') if rig.has(s + 'ToeBase') else rig.tail(lg)) - rig.head(lg)
            R = align(f_rest, side_r, toe - Q[an], side_t)
            # 脚相对小腿最多 70°
            rel = R @ Dpar.T
            if rot_angle(rel) > 70:
                R = scale_rot(rel, 70 / rot_angle(rel)) @ Dpar
            D[b] = R
            used.append(lg)
        else:
            D[b] = Dpar

    # ---------- 手和手指
    for s, h0 in (('Left', LHAND0), ('Right', RHAND0)):
        lg = s + 'Hand'
        if not rig.has(lg):
            continue
        b = rig.real(lg)
        Dpar = Dp(b)
        hk = lambda i: Q[h0 + i]
        hand_ok = hands and all(ok[h0 + i] for i in (0, 5, 9, 17))
        if hand_ok and rig.has(s + 'HandMiddle1') and rig.has(s + 'HandIndex1') and rig.has(s + 'HandPinky1'):
            d_rest = rig.head(s + 'HandMiddle1') - rig.head(lg)
            sd_rest = rig.head(s + 'HandPinky1') - rig.head(s + 'HandIndex1')
            R = align(d_rest, sd_rest, hk(9) - hk(0), hk(17) - hk(5))
            rel = R @ Dpar.T
            if rot_angle(rel) > 90:
                R = scale_rot(rel, 90 / rot_angle(rel)) @ Dpar
            D[b] = R
            used.append(lg)
        else:
            D[b] = Dpar
            continue
        # 手指
        for fi, f in enumerate(FINGERS):
            base = 1 + 4 * fi
            for j in (1, 2, 3):
                fl = '%sHand%s%d' % (s, f, j)
                if not rig.has(fl):
                    break
                fb = rig.real(fl)
                Dpf = Dp(fb)
                a, c = h0 + base + j - 1, h0 + base + j
                if not (ok[a] and ok[c]):
                    D[fb] = Dpf
                    continue
                Rf = swing(Dpf @ rig.ydir(fl), Q[c] - Q[a])
                lim = 60 if j == 1 else 100
                if f == 'Thumb':
                    lim = 60
                ang = rot_angle(Rf)
                t = 1 + tw['finger_curl']
                if ang * t > lim:
                    t = lim / max(ang, 1e-6)
                Rf = scale_rot(Rf, max(0.0, t))
                D[fb] = Rf @ Dpf
                used.append(fl)

    # ---------- 其余骨骼继承父骨骼
    for b in rig.order:
        if b not in D:
            D[b] = Dp(b)

    # ---------- 不穿模（v0.3）
    crep = None
    if contacts is not None:
        cam_c = np.array([0.0, 1.0, 0.0]) if cam is None else np.asarray(cam, float)
        D, crep = contacts.resolve(D, lambda d: fk_points(rig, d), C2A @ cam_c, C2A,
                                   joint_fn=lambda d, p=None: _rig_joint_cost(rig, d, C2A, p), sides=sides, init=init)

    # ---------- 局部旋转
    basis = {}
    for b in rig.order:
        Rb = rig.R(b)
        basis[b] = Rb.T @ Dp(b).T @ D[b] @ Rb
    res = dict(basis=basis, D=D, used=used, C2A=C2A, contact=crep, head=head_info, inferred=inferred, depth_flips=flips_auto, legs_posture=(list(inferred.values())[0] if inferred else None))
    pos = fk_points(rig, D)
    res['pos'] = pos
    # ---------- 贴地
    delta = np.zeros(3)
    gm = mesh if mesh is not None else contacts
    if root is not None:
        delta = C2A @ np.asarray(root, float)
        if floor:
            delta = delta - rig.world_up * float(np.dot(delta, rig.world_up))
        for k_ in pos:
            pos[k_] = (pos[k_][0] + delta, pos[k_][1] + delta)
    if floor:
        up = rig.world_up
        if gm is not None and getattr(gm, 'parts', None):
            # v0.4：按网格（盒子/球）最低点贴地，不按骨骼点：坐着、跪着、躺着也不会悬空/陷进地里
            rest_min = gm.rest_min
            pose_min = gm.lowest(D, pos)
        else:
            # 只看身体骨骼（控制器、根骨骼这些不动的骨骼不算，否则跳起/坐下时永远“贴”在根骨骼上）
            body = [b for b in rig.names.values() if b in pos] or list(pos)
            rest_min = min(min(np.dot(rig.bones[b]['head'], up), np.dot(rig.bones[b]['tail'], up)) for b in body)
            pose_min = min(min(np.dot(pos[b][0], up), np.dot(pos[b][1], up)) for b in body)
        dz = up * (rest_min - pose_min)
        delta = delta + dz
        for k_ in pos:
            pos[k_] = (pos[k_][0] + dz, pos[k_][1] + dz)
    res['hips_delta'] = delta
    return res


_JP = [('LeftArm', 'h', LSH), ('LeftArm', 't', LELB), ('LeftForeArm', 't', LWRI), ('RightArm', 'h', RSH), ('RightArm', 't', RELB),
       ('RightForeArm', 't', RWRI), ('LeftUpLeg', 'h', LHIP), ('LeftUpLeg', 't', LKNE), ('LeftLeg', 't', LANK),
       ('RightUpLeg', 'h', RHIP), ('RightUpLeg', 't', RKNE), ('RightLeg', 't', RANK)]


def _rig_joint_cost(rig, D, C2A, pos=None):
    from . import plaus
    if pos is None:
        pos = fk_points(rig, D)
    Pj = np.zeros((133, 3))
    for lg, ht, k in _JP:
        if not rig.has(lg):
            return 0.0
        h, t = pos[rig.real(lg)]
        Pj[k] = C2A.T @ (h if ht == 'h' else t)
    return plaus.joint_total(Pj)


def fk_points(rig, D):
    """按 D 计算每根骨骼姿势后的 head/tail（骨架空间，根骨骼不平移）。"""
    out = {}
    for b in rig.order:
        bd = rig.bones[b]
        h0, t0 = np.asarray(bd['head'], float), np.asarray(bd['tail'], float)
        p = bd['parent']
        if p is None or p not in out:
            h = h0
        else:
            # 子骨骼 head 跟随父骨骼：父 head + D_p·(h0 - 父 head0)
            ph0 = np.asarray(rig.bones[p]['head'], float)
            h = out[p][0] + D[p] @ (h0 - ph0)
        out[b] = (h, h + D[b] @ (t0 - h0))
    return out
