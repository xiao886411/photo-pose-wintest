# -*- coding: utf-8 -*-
"""v0.4：从脸部关键点估计头的朝向（只用 numpy，不依赖 bpy）。

为什么：v0.3 只用眼睛/耳朵的 3D 深度（模型猜的，侧脸时常错得离谱）定头的朝向，
例如人往侧面看，摆出来的头却仰着看天。

做法：用一张“普通人脸”的 3D 模板（眼角、鼻梁、鼻尖、鼻翼、嘴角、嘴唇、下巴、眼睛、耳朵，单位 mm），
求一个旋转 R + 缩放 + 平移，让模板投影到照片上（弱透视）最贴近检测到的 2D 脸部点（按置信度加权）。
2D 脸部点比模型猜的深度可靠得多；鼻尖在前、耳朵在后，所以抬头/低头、左右转都分得开。
返回脸的“左”“上”“前”三个方向（相机空间：x 右、y 下、z 远离相机），和一个可信度。
"""
import numpy as np

F0 = 23   # COCO-WholeBody 里 68 个脸部点的起始编号

# 模板：X = 人自己的左边，Y = 上，Z = 脸的正前方（鼻尖 = 原点）
_TPL = {
    # 68 点（编号 = 68 点编号）
    F0 + 27: (0, 33, -20), F0 + 28: (0, 22, -13), F0 + 29: (0, 11, -6), F0 + 30: (0, 0, 0),
    F0 + 31: (-11, -10, -14), F0 + 32: (-6, -12, -10), F0 + 33: (0, -13, -9), F0 + 34: (6, -12, -10), F0 + 35: (11, -10, -14),
    F0 + 36: (-45, 34, -30), F0 + 39: (-15, 33, -24), F0 + 42: (15, 33, -24), F0 + 45: (45, 34, -30),
    F0 + 48: (-25, -32, -24), F0 + 54: (25, -32, -24), F0 + 51: (0, -24, -12), F0 + 57: (0, -42, -15),
    F0 + 8: (0, -70, -20),
    F0 + 19: (-30, 45, -18), F0 + 24: (30, 45, -18),            # 眉毛中间
    # 身体 17 点里的眼睛、鼻子、耳朵
    0: (0, 0, 0), 1: (32, 34, -27), 2: (-32, 34, -27), 3: (72, 18, -95), 4: (-72, 18, -95),
}
IDX = np.array(sorted(_TPL))
TPL = np.array([_TPL[i] for i in IDX], float)
# 模板的“正视”定义：在 43 张测试照片里，平视镜头的脸按原模板会算成抬头约 13°（鼻子深度/眼睛高度的个体差异），
# 把模板绕左右轴转一下，让平视 = 0°
PITCH_BIAS = -12.0
_c, _s = np.cos(np.radians(PITCH_BIAS)), np.sin(np.radians(PITCH_BIAS))
TPL = TPL @ np.array([[1, 0, 0], [0, _c, _s], [0, -_s, _c]])
M0 = np.diag([1.0, -1.0, -1.0])    # 模板 -> 相机（正脸对着镜头时：人的左 = 画面右，上 = -y，正前 = -z）


def _rv(w):
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _resid(R, X, x, w):
    """弱透视：给定 R，最优缩放/平移闭式解，返回加权残差（相对脸宽）和 s。"""
    Y = (X @ R.T)[:, :2]
    sw = w.sum()
    my = (w[:, None] * Y).sum(0) / sw; mx = (w[:, None] * x).sum(0) / sw
    a = Y - my; b = x - mx
    s = float((w[:, None] * a * b).sum() / max(1e-12, (w[:, None] * a * a).sum()))
    if s <= 0:
        return 1e9, s
    e = np.sqrt(((s * a - b) ** 2).sum(1))
    return float((w * e).sum() / sw / (s * 90.0)), s      # 90 mm ≈ 两外眼角距离


def _ypr(yaw, pitch, roll=0.0):
    """相机空间里的脸旋转：先 roll（绕视线）、再 pitch（绕 x）、再 yaw（绕 y）。"""
    cy, sy = np.cos(yaw), np.sin(yaw); cp, sp = np.cos(pitch), np.sin(pitch); cr, sr = np.cos(roll), np.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def fit(kp_xy, score, thr=0.3, prev=None):
    """kp_xy (133,2)：x 右、y 下（任意单位，比例一致即可）。返回 dict 或 None。
    dict(left, up, fwd = 相机空间单位向量, conf 0..1, err 相对残差, yaw/pitch/roll 度)。"""
    kp_xy = np.asarray(kp_xy, float); score = np.asarray(score, float)
    sel = score[IDX] >= thr
    # 至少要有鼻尖/鼻梁 + 两个眼睛级别的点 + 一个嘴/下巴级别的点
    if sel.sum() < 6:
        return None
    X = (TPL[sel] @ M0.T); x = kp_xy[IDX[sel]]; w = np.clip(score[IDX[sel]], 0, 1) ** 2
    # 身体点（眼/耳/鼻）与 68 点重复：权重减半；耳朵深度最有用但最不准，权重再小一点
    for j, i in enumerate(IDX[sel]):
        if i < F0:
            w[j] *= 0.5 if i < 3 else 0.35
    best = None
    inits = [_ypr(y0, p0) for y0 in np.radians(np.arange(-90, 91, 30)) for p0 in np.radians((-30, 0, 30))]
    if prev is not None:
        inits.insert(0, np.asarray(prev, float))       # 视频：上一帧的结果先试
    prev_sol = None
    for ii, R in enumerate(inits):
        if True:
            e, _ = _resid(R, X, x, w)
            step = 0.25
            while step > 0.004:
                imp = False
                for k in range(3):
                    for sg in (1, -1):
                        d = np.zeros(3); d[k] = sg * step
                        R2 = _rv(d) @ R
                        e2, _ = _resid(R2, X, x, w)
                        if e2 < e - 1e-9:
                            R, e, imp = R2, e2, True
                if not imp:
                    step /= 2
            if prev is not None and ii == 0:
                prev_sol = (e, R)
            if best is None or e < best[0]:
                best = (e, R)
    if prev_sol is not None and prev_sol[0] < best[0] * 1.15 + 0.003:
        best = prev_sol         # 和上一帧连续的解只要差不多好就用它（滞后，不在两个解之间跳）
    e, R = best
    Rc = R @ M0
    left, up, fwd = Rc[:, 0], Rc[:, 1], Rc[:, 2]
    # 欧拉角（相对正脸）：yaw = 左右转，pitch = 抬低头（正 = 抬头），roll = 歪头
    yaw = np.degrees(np.arctan2(-fwd[0], -fwd[2])) if False else np.degrees(np.arctan2(fwd[0], -fwd[2]))
    pitch = np.degrees(np.arcsin(np.clip(-fwd[1], -1, 1)))
    roll = np.degrees(np.arctan2(-left[1], left[0]))
    n68 = int(sum(1 for i in IDX[sel] if i >= F0))
    conf = float(np.clip(1.0 - (e - 0.06) / 0.14, 0, 1)) * min(1.0, n68 / 8.0)
    return dict(left=left, up=up, fwd=fwd, conf=conf, err=e, yaw=float(yaw), pitch=float(pitch), roll=float(roll), n=int(sel.sum()), R=R)
