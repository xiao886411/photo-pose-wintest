# -*- coding: utf-8 -*-
"""v0.4：视频做成动画时的“流畅”处理（只用 numpy，不依赖 bpy，方便单独测试）。

  · OneEuro：关键点逐帧平滑（One Euro 滤波：动得慢时强平滑去抖，动得快时少平滑不拖影）。
  · 前后判断/头朝向/防穿模的连续性：在 solver/plaus/headpose 里用上一帧的结果做“滞后”和起点（见 ui.bake）。
  · FootLock：一只脚踩在地上不动时，把整个人水平挪一点让这只脚钉住（不滑步）；没有脚着地时保持原位
    （按照片位置摆放时慢慢回到照片给的位置）。
  · motion_metrics：抖动（关节加速度）和滑步（着地脚的水平移动）——测试用。
"""
import math
import numpy as np


class OneEuro:
    """对任意形状的数组逐元素做 One Euro 滤波。t 单位秒。"""

    def __init__(self, min_cutoff=1.0, beta=0.5, d_cutoff=1.0):
        self.mc, self.beta, self.dc = float(min_cutoff), float(beta), float(d_cutoff)
        self.x = None; self.dx = None; self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t, w=None):
        x = np.asarray(x, float)
        if self.x is None:
            self.x = x.copy(); self.dx = np.zeros_like(x); self.t = t
            return x.copy()
        dt = max(1e-3, t - self.t); self.t = t
        dx = (x - self.x) / dt
        ad = self._alpha(self.dc, dt)
        self.dx = ad * dx + (1 - ad) * self.dx
        cutoff = self.mc + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, dt)
        if w is not None:
            # 置信度低的点（被挡住/看不清）更多地相信上一帧
            a = a * np.clip(np.asarray(w, float), 0.15, 1.0)
        self.x = a * x + (1 - a) * self.x
        return self.x.copy()


def params_for(strength):
    """平滑强度 0..1 -> (min_cutoff Hz, beta)。0 = 不平滑。"""
    s = float(np.clip(strength, 0, 1))
    return 6.0 * (1 - s) + 0.6 * s, 2.0 * (1 - s) + 0.35 * s


class KeypointSmoother:
    def __init__(self, strength=0.5):
        self.strength = strength
        mc, b = params_for(strength)
        self.f3 = OneEuro(mc, b); self.f2 = OneEuro(mc, b)

    def __call__(self, det, t):
        if self.strength <= 0:
            return det
        d = dict(det)
        sc = np.asarray(det['score'], float)
        H = max(1.0, float(det['bbox'][3] - det['bbox'][1]))
        w3 = np.repeat(sc[:, None], 3, 1); w2 = np.repeat(sc[:, None], 2, 1)
        k3 = np.asarray(det['kp3d'], float)
        k2 = np.asarray(det['kp2d'], float) / H          # 用相对人高的单位，阈值和画面大小无关
        d['kp3d'] = self.f3(k3, t, w3)
        d['kp2d'] = self.f2(k2, t, w2) * H
        return d


class FootLock:
    """res['pos']（骨架空间，已含平移）里两只脚踝；踩地不动就把整个人水平挪一点钉住脚。"""

    def __init__(self, rig, height, up, ground, follow=False, h_tol=0.045, v_tol=0.035):
        self.rig = rig; self.H = height; self.up = np.asarray(up, float); self.ground = ground
        self.follow = follow; self.h_tol = h_tol; self.v_tol = v_tol
        self.acc = np.zeros(3)            # 累计的水平修正
        self.prev = {}                    # 上一帧（修正后）的脚踝位置
        self.planted = {}

    def _ankles(self, pos):
        out = {}
        for s in ('Left', 'Right'):
            lg = s + 'Leg'
            if self.rig.has(lg):
                out[s] = np.asarray(pos[self.rig.real(lg)][1], float)
        return out

    def _horiz(self, v):
        return v - self.up * float(np.dot(v, self.up))

    def __call__(self, res, t=None):
        pos = res['pos']
        # v0.6：每隔几帧算一次时（烘焙步长 2），两次之间踩地的脚相对身体本来就会挪一大截（人在往前走），
        # 以前用固定的 3.5% 身高判断“没动”，走路时一次都钉不住、脚就滑了。现在按时间放宽（每秒 1.2 倍身高以内算踩着）
        dt = (t - self.t_prev) if (t is not None and getattr(self, 't_prev', None) is not None) else None
        self.t_prev = t
        v_lim = max(self.v_tol, 1.2 * dt) if dt else self.v_tol
        shift = self.acc.copy()
        if self.follow:
            self.acc *= 0.85               # 按照片位置摆放：没有脚踩地时慢慢回到照片给的位置
            shift = self.acc.copy()
        an = {k: v + shift for k, v in self._ankles(pos).items()}
        cands = []
        for k, a in an.items():
            low = float(np.dot(a, self.up)) - self.ground < self.h_tol * self.H
            if low and k in self.prev and self.planted.get(k):
                d = self._horiz(self.prev[k] - a)
                if np.linalg.norm(d) < v_lim * self.H:
                    cands.append((float(np.dot(a, self.up)), d, k))
        corr = np.zeros(3)
        pinned = None
        if cands:
            cands.sort(key=lambda c: c[0])        # 更低的那只脚说了算
            corr = cands[0][1]; pinned = cands[0][2]
        shift = shift + corr
        self.acc = self.acc + corr
        if np.any(shift):
            res['pos'] = {b: (h + shift, t + shift) for b, (h, t) in pos.items()}
            res['hips_delta'] = np.asarray(res.get('hips_delta', np.zeros(3)), float) + shift
        an = self._ankles(res['pos'])
        for k, a in an.items():
            self.planted[k] = float(np.dot(a, self.up)) - self.ground < self.h_tol * self.H
            self.prev[k] = a
        res['foot_lock'] = dict(corr=[round(float(x), 4) for x in corr], planted=dict(self.planted), pinned=pinned)
        return res


def motion_metrics(frames, rig, height, up, ground, bones=None):
    """frames：每帧 res['pos']（骨架空间）。返回抖动（关节二阶差分 / 身高，均值和 95 分位）和滑步（着地脚每帧水平移动 / 身高）。"""
    up = np.asarray(up, float)
    names = bones or [rig.real(lg) for lg in ('LeftArm', 'LeftForeArm', 'RightArm', 'RightForeArm', 'LeftUpLeg', 'LeftLeg',
                                               'RightUpLeg', 'RightLeg', 'Head', 'Hips') if rig.has(lg)]
    J = np.array([[np.r_[f[b][0], f[b][1]] for b in names] for f in frames])     # (T, nb, 6)
    J = J.reshape(len(frames), -1, 3)
    acc = np.linalg.norm(J[2:] - 2 * J[1:-1] + J[:-2], axis=2) / height if len(frames) >= 3 else np.zeros((1, 1))
    vel = np.linalg.norm(J[1:] - J[:-1], axis=2) / height if len(frames) >= 2 else np.zeros((1, 1))
    slide = []
    for s in ('Left', 'Right'):
        lg = s + 'Leg'
        if not rig.has(lg):
            continue
        b = rig.real(lg)
        A = np.array([f[b][1] for f in frames])
        for i in range(1, len(A)):
            h0 = float(np.dot(A[i - 1], up)) - ground; h1 = float(np.dot(A[i], up)) - ground
            if h0 < 0.045 * height and h1 < 0.045 * height:
                d = A[i] - A[i - 1]; d = d - up * float(np.dot(d, up))
                slide.append(float(np.linalg.norm(d)) / height)
    return dict(jitter_mean=float(acc.mean()), jitter_p95=float(np.percentile(acc, 95)), vel_mean=float(vel.mean()),
                slide_mean=float(np.mean(slide)) if slide else 0.0, slide_p95=float(np.percentile(slide, 95)) if slide else 0.0,
                n_contact=len(slide), n_frames=len(frames))
