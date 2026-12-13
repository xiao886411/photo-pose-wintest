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


# ---------------------------------------------------------------------------
# v0.6：像动画师一样 K 帧（姿势到姿势）
#   · 先找“有理由的帧”：首尾、脚落地/离地、停顿的开始和结束、全身动作变慢的那一帧（关键姿势 / 极点）；
#   · 所有在动的控制器在同一帧一起 K（整列对齐），不是每条曲线各 K 各的；
#   · 帧之间交给 Bezier 曲线补，手柄是“对齐”型（Aligned），斜率按整段数据拟合，动画师拿到还能直接拖；
#   · 误差：每根骨每帧不超过上限（默认 2°），整段平均不超过容差（默认 1°）；不够就在误差最大处补一个“中间姿势”。
#   · 抖动（识别噪声）不靠多 K 帧去追，真实的小动作（幅度超过容差的）会被保留。
# ---------------------------------------------------------------------------

KT_KEY, KT_EXTREME, KT_BREAKDOWN, KT_HOLD = 'KEYFRAME', 'EXTREME', 'BREAKDOWN', 'MOVING_HOLD'


def hermite_basis(xk, xs):
    """xs 各帧的值 = A @ [各关键帧的值; 各关键帧的斜率]。返回 A（n, 2K）。"""
    xk = np.asarray(xk, float); xs = np.asarray(xs, float)
    K = len(xk); n = len(xs)
    A = np.zeros((n, 2 * K))
    if K == 1:
        A[:, 0] = 1.0
        return A
    i = np.clip(np.searchsorted(xk, xs, side='right') - 1, 0, K - 2)
    h = xk[i + 1] - xk[i]
    t = (xs - xk[i]) / h
    t2, t3 = t * t, t * t * t
    r = np.arange(n)
    A[r, i] = 2 * t3 - 3 * t2 + 1
    A[r, i + 1] = -2 * t3 + 3 * t2
    A[r, K + i] = (t3 - 2 * t2 + t) * h
    A[r, K + i + 1] = (t3 - t2) * h
    return A


def fit_keys(xs, Y, kidx, w=None, slope_reg=0.05):
    """关键帧帧号 xs[kidx] 固定，求每个关键帧的值和斜率（最小二乘，全部通道一起解），让曲线贴着数据。
    slope_reg：斜率向“自动手柄”的斜率靠一点，避免曲线在两帧之间乱鼓包（动画师也不会这样拉手柄）。
    返回 (V[K, C], M[K, C], Z[n, C])。"""
    xs = np.asarray(xs, float); Y = np.asarray(Y, float)
    kidx = sorted(set(int(k) for k in kidx))
    xk = xs[kidx]
    K = len(kidx)
    A = hermite_basis(xk, xs)
    if w is None:
        w = np.ones(len(xs))
    sw = np.sqrt(w)[:, None]
    m0 = _slopes(xk, Y[kidx]) if K > 1 else np.zeros((1, Y.shape[1]))
    # 关键帧本身的值要贴近那一帧的数据（关键帧就是那一刻的姿势），给关键帧所在行加大权重
    wk = np.ones(len(xs)); wk[kidx] = 4.0
    sw = sw * np.sqrt(wk)[:, None]
    scale = max(1.0, float(np.median(np.diff(xk)))) if K > 1 else 1.0
    R = np.zeros((K, 2 * K)); R[np.arange(K), K + np.arange(K)] = slope_reg * scale * np.sqrt(len(xs) / max(1, K))
    AA = np.vstack([A * sw, R])
    BB = np.vstack([Y * sw, (R[:, K:] @ m0)])
    sol, *_ = np.linalg.lstsq(AA, BB, rcond=None)
    V, M = sol[:K], sol[K:]
    Z = A @ sol
    return xk, V, M, Z


def pose_speed(Y, groups):
    """每帧全身动作快慢（各骨相对容差的变化量之和，平滑过）。"""
    n = len(Y)
    if n < 3:
        return np.zeros(n)
    d = np.zeros(n)
    Yp = np.vstack([Y[:1], Y[:-1]]); Yn = np.vstack([Y[1:], Y[-1:]])
    e = group_error(Yp, Yn, groups)            # 前一帧到后一帧
    d = e.sum(1)
    k = np.array([1, 2, 3, 2, 1], float); k /= k.sum()
    pad = np.pad(d, 2, mode='edge')
    return np.convolve(pad, k, mode='valid')


def salient_frames(Y, groups, min_gap=3, hold_frac=0.25, hold_len=6):
    """动画师会先放的姿势：全身速度的低谷（动作到头、换方向、停一下的那一刻）= 关键姿势/极点；
    以及较长停顿的开始和结束（动态保持）。返回 ({下标: 类型})。"""
    v = pose_speed(Y, groups)
    n = len(v)
    out = {}
    if n < 5:
        return out
    hi = np.percentile(v, 90) if n > 10 else v.max()
    for i in range(1, n - 1):
        lo, hi_w = max(0, i - 6), min(n, i + 7)
        if v[i] <= v[i - 1] and v[i] <= v[i + 1] and v[i] < 0.6 * v[lo:hi_w].max():
            if all(abs(i - j) >= min_gap for j in out):
                out[i] = KT_EXTREME
    # 停顿：速度一直很低的一段
    slow = v < hold_frac * max(hi, 1e-9)
    i = 0
    while i < n:
        if slow[i]:
            j = i
            while j + 1 < n and slow[j + 1]:
                j += 1
            if j - i + 1 >= hold_len:
                for q in (i, j):
                    out = {k: t for k, t in out.items() if abs(k - q) >= min_gap or k == q}
                    out[q] = KT_HOLD
                for k in list(out):        # 停顿中间不放极点（中间靠曲线和动态保持带过去）
                    if i < k < j and out[k] == KT_EXTREME:
                        del out[k]
            i = j + 1
        else:
            i += 1
    return out


def sustained(E, w=3):
    """“持续的偏差”：误差按相邻 w 个采样取平均。只在一个采样上冒出来又马上回去的尖刺是识别抖动，
    肉眼看是闪一下；真的动作偏了会连着几帧都偏。"""
    if w <= 1 or len(E) < w:
        return E
    k = np.ones(w) / w
    pad = np.pad(E, ((w // 2, w // 2), (0, 0)), mode='edge')
    return np.stack([np.convolve(pad[:, j], k, mode='valid') for j in range(E.shape[1])], 1)


def select_keys_human(xs, Y, groups, events=(), mean_limit=1.0, max_limit=2.0, max_keys=None, min_gap=2, sustain=3):
    """v0.6 选帧 + 拟合。groups 的容差 t 就是“平均误差”的容差（1°）；单帧误差上限 = max_limit/mean_limit 倍。
    返回 dict(keys=[帧号], types=[类型], V, M, err_max, err_mean)。"""
    xs = np.asarray(xs, float); Y = np.asarray(Y, float)
    n = len(xs)
    types = {0: KT_KEY, n - 1: KT_KEY}
    idx = {float(x): i for i, x in enumerate(xs)}
    for e in events:
        if float(e) in idx:
            types[idx[float(e)]] = KT_KEY
    for i, t in salient_frames(Y, groups, min_gap=max(min_gap, 3)).items():
        if i not in types and all(abs(i - j) >= min_gap for j in types):
            types[i] = t
    ratio = max_limit / mean_limit
    max_keys = max_keys or n
    while True:
        kidx = sorted(types)
        xk, V, M, Z = fit_keys(xs, Y, kidx)
        E0 = group_error(Z, Y, groups)                # n, g（误差/平均容差）
        E = sustained(E0, sustain)
        emax = E.max(0); emean = E0.mean(0)
        worst_max = float(emax.max()) / ratio; worst_mean = float(emean.max())
        if (worst_max <= 1.0 and worst_mean <= 1.0) or len(types) >= max_keys:
            break
        # 先处理超得最多的那根骨
        if worst_max >= worst_mean:
            g = int(np.argmax(emax))
        else:
            g = int(np.argmax(emean))
        col = E[:, g].copy()
        cand = [i for i in np.argsort(-col) if i not in types]
        pick = None
        for i in cand[:12]:
            if all(abs(i - j) >= min_gap for j in types):
                pick = int(i); break
        if pick is None:
            pick = int(cand[0]) if cand else None
        if pick is None:
            break
        # 中间姿势放在附近“动作慢下来”的那一帧更像人放的（±2 帧内挑速度最低的，前提是误差也接近最大）
        v = pose_speed(Y, groups)
        best = pick
        for q in range(max(1, pick - 2), min(n - 1, pick + 3)):
            if q in types or any(abs(q - j) < min_gap for j in types):
                continue
            if col[q] >= 0.8 * col[pick] and v[q] < v[best]:
                best = q
        types[best] = KT_BREAKDOWN
    kidx = sorted(types)
    return dict(keys=[float(xs[i]) for i in kidx], kidx=kidx, types=[types[i] for i in kidx], xk=xk, V=V, M=M, Z=Z,
                err_max=float(E.max()), err_max_raw=float(E0.max()), err_mean=float(E0.mean(0).max()))


def relabel(xs, Y, groups, kidx, types):
    """给“中间姿势”重新认一下：这一帧大多数在动的骨骼都正好到头（换方向），那它其实是极点。"""
    Y = np.asarray(Y, float); n = len(Y)
    rng_ = np.ptp(Y, axis=0) + 1e-12
    out = list(types)
    for j, i in enumerate(kidx):
        if out[j] != KT_BREAKDOWN or i <= 0 or i >= n - 1:
            continue
        a = Y[i] - Y[i - 1]; b = Y[i + 1] - Y[i]
        turn = (a * b) <= 0
        w = rng_ / rng_.sum()
        if float((turn * w).sum()) > 0.5:
            out[j] = KT_EXTREME
    return out
