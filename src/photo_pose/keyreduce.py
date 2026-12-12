# -*- coding: utf-8 -*-
"""v0.4：视频做成动画时“关键帧尽量少、还要顺”（只用 numpy，不依赖 bpy）。

做法（和动画师手 K 的思路一样）：
  0. 先去掉高频抖动（Sequence 里的 One Euro 平滑），这一步之后的姿势就是“要保留的动作”。
  1. 一定留的帧：第一帧、最后一帧、脚刚踩地/刚抬起的那一帧。（不是“只留关键姿势”：真实的小动作都要保留）
  2. 只用这些帧插关键帧，看 Blender 的 Bezier（自动钳制手柄）在中间补出来的样子，和逐帧算出来的姿势差多少；
     哪一帧差得最多、超过容差，就在那一帧补一个关键帧；重复到每一帧都在容差以内。
  这里的 Bezier 是按 Blender 自动钳制手柄近似算的；真正插完后插件还会用 Blender 自己的曲线逐帧复查（见 ui.py），
  有超差的再补，所以最后的误差以 Blender 实测为准。
"""
import numpy as np


def _slopes(x, y):
    """自动钳制手柄的斜率（近似 Blender 的 auto-clamped）：极点处水平，其余按两边斜率按距离加权。"""
    n = len(x)
    m = np.zeros_like(y)
    if n < 2:
        return m
    d = np.diff(y, axis=0) / np.diff(x)[:, None]
    m[0] = 0.0          # 首尾：自动钳制手柄是水平的
    m[-1] = 0.0
    if n > 2:
        h0 = np.diff(x)[:-1][:, None]; h1 = np.diff(x)[1:][:, None]
        mi = (d[:-1] * h1 + d[1:] * h0) / (h0 + h1)
        ext = (d[:-1] * d[1:]) <= 0          # 极点（或平的）：水平
        mi = np.where(ext, 0.0, mi)
        # 钳制：不超过两边斜率的 3 倍（不会冲过头）
        lim = 3 * np.minimum(np.abs(d[:-1]), np.abs(d[1:]))
        mi = np.clip(mi, -lim, lim)
        m[1:-1] = mi
    return m


def interp(xk, yk, xs):
    """在关键帧 (xk, yk[k, c]) 之间按三次 Hermite（手柄长 = 间距/3 的 Bezier 等价）补出 xs 各帧的值。"""
    xk = np.asarray(xk, float); yk = np.asarray(yk, float); xs = np.asarray(xs, float)
    if len(xk) == 1:
        return np.repeat(yk[:1], len(xs), 0)
    m = _slopes(xk, yk)
    i = np.clip(np.searchsorted(xk, xs, side='right') - 1, 0, len(xk) - 2)
    h = (xk[i + 1] - xk[i])[:, None]
    t = ((xs - xk[i])[:, None]) / h
    t2, t3 = t * t, t * t * t
    h00 = 2 * t3 - 3 * t2 + 1; h10 = t3 - 2 * t2 + t; h01 = -2 * t3 + 3 * t2; h11 = t3 - t2
    return h00 * yk[i] + h10 * h * m[i] + h01 * yk[i + 1] + h11 * h * m[i + 1]


def extremes(Y, tol):
    """每个通道的“极点”帧号（下标）：方向反转，且这次来回的幅度 > 容差（滤掉抖动）。"""
    out = set()
    n, C = Y.shape
    for c in range(C):
        y = Y[:, c]; t = tol[c]
        if t <= 0 or np.ptp(y) < t:
            continue
        # 带滞后的转折点检测：走出 t 以上再回头 t 以上，才把转折的那一帧算极点
        lo_i = hi_i = 0; direction = 0; ext_i = 0
        for i in range(1, n):
            v = y[i]
            if direction == 0:
                if v < y[lo_i]:
                    lo_i = i
                if v > y[hi_i]:
                    hi_i = i
                if v - y[lo_i] > t:
                    if lo_i > 0:
                        out.add(lo_i)
                    direction, ext_i = 1, i
                elif y[hi_i] - v > t:
                    if hi_i > 0:
                        out.add(hi_i)
                    direction, ext_i = -1, i
            elif direction == 1:
                if v >= y[ext_i]:
                    ext_i = i
                elif y[ext_i] - v > t:
                    out.add(ext_i); direction, ext_i = -1, i
            else:
                if v <= y[ext_i]:
                    ext_i = i
                elif v - y[ext_i] > t:
                    out.add(ext_i); direction, ext_i = 1, i
    return out


def group_error(Z, Y, groups):
    """groups：[(起, 止, 'quat'|'euler'|'vec', 容差)]。返回每帧每组的 误差/容差（n, g）。
    quat：两个四元数之间的转角（度）；euler：各分量差的范数（度，近似转角）；vec：距离。"""
    out = np.zeros((len(Y), len(groups)))
    for gi, (a, b, kind, t) in enumerate(groups):
        if t <= 0:
            continue
        z, y = Z[:, a:b], Y[:, a:b]
        if kind == 'quat':
            zn = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
            yn = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
            e = 2 * np.degrees(np.arccos(np.clip(np.abs((zn * yn).sum(1)), -1, 1)))
        elif kind == 'euler':
            e = np.degrees(np.linalg.norm(z - y, axis=1))
        else:
            e = np.linalg.norm(z - y, axis=1)
        out[:, gi] = e / t
    return out


def select_keys(xs, Y, tol, events=(), max_keys=None, groups=None, use_extremes=False):
    """xs：帧号（升序）；Y[n, c]：每帧每个通道的值；tol[c]：每个通道的容差（找极点用，没给 groups 时也用来算误差）；
    groups：按骨骼分组的真误差（见 group_error）；events：一定要留的帧号。
    返回 (留下的关键帧帧号列表, 最大误差/容差)。"""
    xs = np.asarray(xs, float); Y = np.asarray(Y, float); tol = np.asarray(tol, float)
    n = len(xs)
    if n <= 2:
        return [float(x) for x in xs], 0.0
    w = np.where(tol > 0, 1.0 / np.maximum(tol, 1e-12), 0.0)
    keep = {0, n - 1}
    idx = {float(x): i for i, x in enumerate(xs)}
    for e in events:
        if float(e) in idx:
            keep.add(idx[float(e)])
    if use_extremes:      # 默认不强制留“极点”：误差检查本身就会在需要的地方补帧（极点只是起点，不是目标）
        keep |= extremes(Y, tol)
    max_keys = max_keys or n
    while True:
        k = sorted(keep)
        Z = interp(xs[k], Y[k], xs)
        if groups:
            e = group_error(Z, Y, groups).max(1)
        else:
            e = (np.abs(Z - Y) * w[None]).max(1)
        j = int(np.argmax(e))
        if e[j] <= 1.0 or len(keep) >= max_keys:
            return [float(xs[i]) for i in sorted(keep)], float(e[j])
        keep.add(j)


def tolerances(density):
    """“关键帧疏密”滑块（0 = 稀，1 = 密）-> 角度容差（度）和平移容差（相对身高）。
    原则：先去抖（平滑），再按很紧的容差减帧——真实的小动作（轻微晃动、呼吸似的起伏、手和头的小动作）都保留，
    少几帧只是附带的好处。默认 0.5 = 1°、0.15% 身高；最稀也不超过 2°、0.3%。"""
    d = min(1.0, max(0.0, float(density)))
    deg = 2.0 ** (1 - 2 * d)          # 0 -> 2°，0.5 -> 1°，1 -> 0.5°
    return deg, 0.0015 * deg
