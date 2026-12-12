# -*- coding: utf-8 -*-
"""v0.3：按“现实里人会怎么摆”判断手脚在身体前面还是后面（只用 numpy，不依赖 bpy）。

为什么需要：单张照片里，一只手在身体前面还是后面，2D 位置完全一样，只有模型猜的深度不同。
模型猜错时（例如手明明放在肚子前，却被放到背后），v0.2 会照单全收。

做法（简单、能解释）：
  每条胳膊/腿分两节（上臂/前臂，大腿/小腿）。每节保持照片里的 2D 位置和长度不变，
  只把“朝镜头 / 背镜头”翻过来，就得到 4 种候选；四肢一起 4^4 = 256 种组合，逐个打分，取最低分。
  分数 = 下面几项相加（都在 info['terms'] 里记录，方便解释为什么这么选）：
    (a) 关节范围：肘/膝是铰链，不能反关节；肩往后最多约 50°、髋往后最多约 35°。
    (b) 穿模：手腕/前臂/小腿穿进躯干、头、另一条胳膊/腿（胶囊体近似）。
    (c) 遮挡：手在照片里压在躯干/大腿上面、而且手看得清（手部 21 个点的置信度高）
        → 手一定在躯干/大腿前面（相对镜头）。手看不清时，前后都允许。
    (d) 常见姿势：手看不清、压在躯干下半部 → 多半是背手；
        手腕高过眼睛、手肘高过肩、手在头附近 → 多半是抱头（手在头后）。
    (e) 模型自己的深度：模型越确定（置信度高、深度差大），翻转越要付出代价。
  另外用脸（眼/耳/鼻 3D）检查人朝向和躯干朝向是否一致（只记录，不翻躯干）。
"""
import numpy as np

LSH, RSH, LELB, RELB, LWRI, RWRI = 5, 6, 7, 8, 9, 10
LHIP, RHIP, LKNE, RKNE, LANK, RANK = 11, 12, 13, 14, 15, 16
LHAND0, RHAND0 = 91, 112
HAND_L = list(range(LHAND0, LHAND0 + 21)); HAND_R = list(range(RHAND0, RHAND0 + 21))
FOOT_L = [17, 18, 19]; FOOT_R = [20, 21, 22]

# 四肢：名字, 根, 中, 末, 末端之后跟着动的点, 是不是胳膊
LIMBS = [('左手', LSH, LELB, LWRI, HAND_L, True), ('右手', RSH, RELB, RWRI, HAND_R, True),
         ('左腿', LHIP, LKNE, LANK, FOOT_L, False), ('右腿', RHIP, RKNE, RANK, FOOT_R, False)]
LIMB_KEYS = ['arm_l', 'arm_r', 'leg_l', 'leg_r']

W = dict(model=1.0, joint=2.0, pen=3.0, occ=4.0, prior=1.5)


def _n(v):
    v = np.asarray(v, float)
    l = float(np.sqrt(v @ v)) if v.ndim == 1 else np.linalg.norm(v)
    return v / l if l > 1e-9 else v * 0


def _cx(a, b):
    """3 维叉积（比 np.cross 快很多：防穿模每次试探都要算关节范围）。"""
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def torso_frame(P):
    pel = (P[LHIP] + P[RHIP]) / 2
    nek = (P[LSH] + P[RSH]) / 2
    up = _n(nek - pel)
    left = P[LHIP] - P[RHIP] + P[LSH] - P[RSH]
    left = _n(left - np.dot(left, up) * up)
    fwd = _cx(left, up)          # 左 × 上 = 前
    return pel, nek, left, up, fwd


def limb_states(P, a, b, c, follow):
    """返回 4 个候选（上段翻? 下段翻?）的 P 副本差量：dict[(fu,fl)] = (y_b, y_c)（只改深度 y）。"""
    du = P[b, 1] - P[a, 1]
    dl = P[c, 1] - P[b, 1]
    out = {}
    for fu in (0, 1):
        for fl in (0, 1):
            yb = P[a, 1] + (-du if fu else du)
            yc = yb + (-dl if fl else dl)
            out[(fu, fl)] = (yb, yc)
    return out


def apply_state(P, limb, st):
    _, a, b, c, follow, _ = limb
    yb, yc = limb_states(P, a, b, c, follow)[st]
    Q = P.copy()
    sh_c = yc - P[c, 1]
    Q[b, 1] = yb; Q[c, 1] = yc
    for i in follow:
        Q[i, 1] += sh_c
    return Q


# ---------------------------------------------------------------- 单项打分
def _twist(u, f, a0):
    """肘/膝弯曲轴相对“中立弯曲轴” a0 绕上段 u 的转角（度）和弯曲角（度）。"""
    uh = _n(u)
    bend = np.degrees(np.arccos(np.clip(np.dot(uh, _n(f)), -1, 1)))
    a = _cx(uh, _n(f))
    if float(a @ a) < 1e-12:
        return 0.0, bend
    a = _n(a)
    a0 = _n(a0 - np.dot(a0, uh) * uh)
    phi = np.degrees(np.arctan2(np.dot(_cx(a0, a), uh), np.dot(a0, a)))
    return float(phi), float(bend)


def joint_cost(P, limb, fr):
    """(a) 关节范围。fr = torso_frame(P)。返回 (cost, 说明)。"""
    name, a, b, c, _, is_arm = limb
    pel, nek, L, U, F = fr
    B = -F
    u = P[b] - P[a]; f = P[c] - P[b]
    uh = _n(u)
    cost = 0.0; why = []
    if is_arm:
        # 肘：中立弯曲轴 = cross(上臂, 前方(+上方))，手臂下垂、前臂往前弯 = 0°；往后弯（反关节）= 180°
        n = F + 2 * max(0.0, float(np.dot(uh, F))) * U
        phi, bend = _twist(u, f, _cx(uh, n))
        if name == '右手':
            phi = -phi                       # 统一成：正 = 内旋（前臂往身体中线转）
        if bend > 20:
            # 内旋（背手、抱臂）可以很大，外旋最多约 90°；正后方（反关节）不行
            # 胳膊抬起来时（抱头、举手）外旋范围更大
            lim = 160 if phi > 0 else (135 if float(np.dot(uh, U)) > 0 else 95)
            e = max(0.0, abs(phi) - lim) / 30 * min(1.0, (bend - 20) / 30)
            if e > 0:
                cost += e; why.append('肘反向 %.0f°' % phi)
        # 肩：手臂往后最多 ~50°
        bk = float(np.dot(uh, B))
        if bk > 0.65 and np.dot(uh, U) < 0.3:
            cost += (bk - 0.65) / 0.25; why.append('肩后伸')
    else:
        Lp = _n(P[LHIP] - P[RHIP])
        phi, bend = _twist(u, f, Lp)
        if bend > 20:
            e = max(0.0, abs(phi) - 60) / 30 * min(1.0, (bend - 20) / 30)
            if e > 0:
                cost += e; why.append('膝反向 %.0f°' % phi)
        bk = float(np.dot(uh, B))
        if bk > 0.55:
            cost += (bk - 0.55) / 0.25; why.append('髋后伸')
    return cost, why


def _ell_pen(p, fr, r, shw, hpw, zlo=-0.08):
    """点 p（半径 r）进入躯干椭圆柱的深度（米）。"""
    pel, nek, L, U, F = fr
    q = p - pel
    h = float(np.dot(q, U)); H = float(np.linalg.norm(nek - pel))
    if h < zlo or h > H + 0.02:
        return 0.0
    t = np.clip(h / max(H, 1e-6), 0, 1)
    hw = (1 - t) * hpw + t * shw + r
    hd = 0.105 + r
    x, y = float(np.dot(q, L)), float(np.dot(q, F))
    s = np.sqrt((x / hw) ** 2 + (y / hd) ** 2)
    return float(max(0.0, (1 - s)) * min(hw, hd)) if s < 1 else 0.0


def _seg_dist(p1, q1, p2, q2):
    d1 = q1 - p1; d2 = q2 - p2; r = p1 - p2
    a = np.dot(d1, d1); e = np.dot(d2, d2); f = np.dot(d2, r)
    if a < 1e-12 or e < 1e-12:
        return float(np.linalg.norm(r))
    c = np.dot(d1, r); bb = np.dot(d1, d2); den = a * e - bb * bb
    s = np.clip((bb * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
    t = (bb * s + f) / e
    if t < 0:
        t = 0.0; s = np.clip(-c / a, 0, 1)
    elif t > 1:
        t = 1.0; s = np.clip((bb - c) / a, 0, 1)
    return float(np.linalg.norm(p1 + d1 * s - (p2 + d2 * t)))


def pen_torso_head(P, limb, fr, geo):
    """(b) 胳膊“穿过”躯干或头：一节骨头的两端分别在躯干（头）前面和后面，而且交点在躯干（头）里面。
    只是“贴得太近/有一点重叠”不算（模型的深度幅度本来就不准，最后由穿模修正推到表面外）。"""
    name, a, b, c, follow, is_arm = limb
    pel, nek, L, U, F = fr
    H = float(np.linalg.norm(nek - pel))
    segs = [(P[a] + (P[b] - P[a]) * 0.5, P[b]), (P[b], P[c])] if is_arm else [(P[b], P[c])]
    if is_arm:
        segs.append((P[c], geo['hc'][name]))
    cost = 0.0
    for p, q in segs:
        fp, fq = float(np.dot(p - pel, F)), float(np.dot(q - pel, F))
        if fp * fq < 0:
            t = fp / (fp - fq)
            x = p + (q - p) * t - pel
            lx, h = float(np.dot(x, L)), float(np.dot(x, U))
            tt = np.clip(h / max(H, 1e-6), 0, 1)
            hw = (1 - tt) * geo['hpw'] + tt * geo['shw']
            if 0.05 * H < h < 0.95 * H and abs(lx) < 0.85 * hw:
                cost += 3.0 * min(1.0, min(abs(fp), abs(fq)) / 0.03)
        if is_arm and geo['head'] is not None:
            hcn, hr = geo['head']
            hf = F
            fp, fq = float(np.dot(p - hcn, hf)), float(np.dot(q - hcn, hf))
            if fp * fq < 0:
                t = fp / (fp - fq)
                x = p + (q - p) * t - hcn
                if np.linalg.norm(x - np.dot(x, hf) * hf) < 0.8 * hr:
                    cost += 3.0 * min(1.0, min(abs(fp), abs(fq)) / 0.03)
    return cost


def pen_pair(PA, la, PB, lb):
    """(b) 两条肢体互相穿过（胶囊）。"""
    _, a1, b1, c1, _, arm1 = la
    _, a2, b2, c2, _, arm2 = lb
    segs1 = [(PA[b1], PA[c1], 0.035 if arm1 else 0.05)] + ([(PA[a1], PA[b1], 0.045)] if arm1 else [])
    segs2 = [(PB[b2], PB[c2], 0.035 if arm2 else 0.05), (PB[a2], PB[b2], 0.045 if arm2 else 0.07)]
    cost = 0.0
    for p1, q1, r1 in segs1:
        for p2, q2, r2 in segs2:
            d = r1 + r2 - _seg_dist(p1, q1, p2, q2)
            if d > 0:
                cost += (d / 0.03) ** 2
    return min(cost, 20.0)


def _in_poly2(p, poly):
    """点 p(2D) 到凸多边形的有符号距离（里面为正）。"""
    n = len(poly)
    cen = poly.mean(0)
    best = 1e9
    for i in range(n):
        e0, e1 = poly[i], poly[(i + 1) % n]
        ed = e1 - e0
        nrm = np.array([-ed[1], ed[0]]); nrm = nrm / (np.linalg.norm(nrm) + 1e-12)
        if np.dot(cen - e0, nrm) < 0:
            nrm = -nrm
        best = min(best, float(np.dot(p - e0, nrm)))
    return best


def _head_dist(P, c, head, ok):
    """照片里手腕到头（耳朵中点或鼻子，取近的）的距离。"""
    hcn, hr = head
    d = np.hypot(P[c, 0] - hcn[0], P[c, 2] - hcn[2])
    if ok[0]:
        d = min(d, np.hypot(P[c, 0] - P[0, 0], P[c, 2] - P[0, 2]))
    return float(d)


def occ_cost(P, limb, geo, fr):
    """(c)(d) 遮挡和常见姿势：只看手。返回 (cost, 说明)。"""
    name, a, b, c, follow, is_arm = limb
    if not is_arm:
        return 0.0, []
    hc = geo['hc'][name]; vis = geo['vis'][name]
    p2 = np.array([hc[0], hc[2]])
    cost = 0.0; why = []
    vw = float(np.clip((vis - 0.5) / 0.15, 0, 1))
    back_of_hand = geo['palm'].get(name) == 'back' and vis > 0.55
    if back_of_hand:
        vw = max(vw, 0.6)        # 看到的是手背、手又压在身体上 → 手心朝身体，贴在身前（相对镜头）
    # 躯干
    din = _in_poly2(p2, geo['torso2d'])
    if din > -0.02:
        # 躯干前表面的深度（镜头方向）：平面拟合 + 半厚度
        py = geo['plane'](p2) - geo['tdepth']
        over = hc[1] - py                       # >0 = 在躯干前表面后面
        if vw > 0 and over > -0.02:
            cost += W['occ'] * vw * float(np.clip((over + 0.02) / 0.08, 0, 2)); why.append('手压在躯干上且看得清→应在前')
        # 背手：手看不清、在躯干下半部
        hgt = float(np.dot(hc - fr[0], fr[3])) / max(1e-6, float(np.linalg.norm(fr[1] - fr[0])))
        if vis < 0.52 and hgt < 0.4 and hc[1] < geo['plane'](p2):
            cost += W['prior'] * 0.6; why.append('手看不清且在腰下→多半背手')
    # 前臂横在躯干上、手腕点很确定（抱臂时手常被另一只胳膊挡住，但前臂看得见）
    fm = (P[b] + P[c]) / 2
    if _in_poly2(np.array([fm[0], fm[2]]), geo['torso2d']) > 0 and geo['wscore'][name] > 0.68:
        py = geo['plane'](np.array([fm[0], fm[2]])) - geo['tdepth']
        over = fm[1] - py
        if over > -0.02:
            ww = float(np.clip((geo['wscore'][name] - 0.68) / 0.12, 0, 1))
            cost += W['occ'] * 0.6 * ww * float(np.clip((over + 0.02) / 0.08, 0, 2)); why.append('前臂横在躯干上→应在前')
    # 够不着：手在自己背后、胸口高度、身体中间（反手摸背）几乎不可能
    pel, nek, L_, U_, F_ = fr
    q = P[c] - pel
    hg = float(np.dot(q, U_)) / max(1e-6, float(np.linalg.norm(nek - pel)))
    if float(np.dot(q, F_)) < -0.02 and hg > 0.45 and hg < 1.0 and abs(float(np.dot(q, L_))) < geo['shw'] * 0.8:
        cost += W['prior'] * 1.0; why.append('手在背后胸口高度→够不着')
    # 大腿（坐姿手放腿上）
    for th in geo['thighs2d']:
        h2, k2, hy, ky, seated = th
        if not seated:
            continue
        d = h2 - k2; L2 = float(np.dot(d, d))
        if L2 < 1e-8:
            continue
        t = float(np.clip(np.dot(p2 - k2, d) / L2, 0, 1))
        dist = float(np.linalg.norm(p2 - (k2 + d * t)))
        if dist < 0.10:
            ty = ky + (hy - ky) * t - 0.06
            over = hc[1] - ty
            w = max(vw, 0.5)                   # 手放腿上是最常见的坐姿，看不太清也默认在前
            if over > -0.02:
                cost += W['occ'] * w * float(np.clip((over + 0.02) / 0.08, 0, 2)); why.append('手压在大腿上→应在前')
    # 托腮/手放下巴：手腕在鼻子以下、肩膀以上，水平方向在头附近，手肘低于肩 → 手在脸前
    if geo['head'] is not None and geo['nose_z'] is not None:
        hcn, hr = geo['head']
        if geo['nose_z'] - 2.2 * hr < P[c, 2] < geo['nose_z'] and P[b, 2] < P[a, 2] and abs(P[c, 0] - hcn[0]) < 1.3 * hr:
            ahead = float(np.dot(P[c] - hcn, fr[4]))
            if ahead < 0.5 * hr:
                cost += W['prior'] * 1.0 * float(np.clip((0.5 * hr - ahead) / 0.08, 0, 1.5)); why.append('托腮→手在脸前')
    # 手在头附近：照片里看到手心 → 手心朝前贴着后脑（手在头后）；看到手背 → 手心朝脸（手在脸前）
    if geo['head'] is not None and geo['palm'].get(name):
        hcn, hr = geo['head']
        if _head_dist(P, c, geo['head'], geo['ok']) < 2.4 * hr and P[c, 2] > P[a, 2] - 0.05:
            fo = float(np.dot(P[c] - hcn, fr[4]))
            if geo['palm'][name] == 'palm' and fo > -0.02:
                cost += W['prior'] * 1.0; why.append('头边上看到手心→手在头后')
            if geo['palm'][name] == 'back' and fo < 0.02:
                cost += W['prior'] * 1.0; why.append('头边上看到手背→手在脸前')
    # 抱头：手腕高过眼睛、手肘高过肩、手在头附近 → 手在头后
    if geo['head'] is not None and geo['eye_z'] is not None:
        hcn, hr = geo['head']
        if P[c, 2] > P[a, 2] + 0.10 and P[b, 2] > P[a, 2] + 0.03 and np.hypot(P[c, 0] - hcn[0], P[c, 2] - hcn[2]) < 1.8 * hr:
            ahead = hcn[1] + 0.04 - P[c, 1]          # >0 = 手腕不够靠后
            if ahead > 0:
                cost += W['prior'] * 1.2 * float(np.clip(ahead / 0.08, 0, 1.5)); why.append('抱头姿势→手应在头后')
    return cost, why


def model_cost(P0, limb, st, score):
    """(e) 离模型原始深度多远：翻转一节的代价 ∝ 置信度 × 这节深度占长度的比例。"""
    name, a, b, c, _, _ = limb
    cost = 0.0
    for flip, (p, q) in zip(st, ((a, b), (b, c))):
        if not flip:
            continue
        d = P0[q] - P0[p]
        L = np.linalg.norm(d) + 1e-6
        conf = min(score[p], score[q])
        cost += W['model'] * conf * min(1.0, abs(d[1]) / L) * 2
    return cost


def geometry(P, score, ok):
    fr = torso_frame(P)
    pel, nek, L, U, F = fr
    shw = max(0.10, np.linalg.norm(P[LSH] - P[RSH]) / 2 - 0.01)
    hpw = max(0.10, np.linalg.norm(P[LHIP] - P[RHIP]) / 2 + 0.05)
    # 2D 躯干多边形（x, z），往外扩 0.04 m（关节点在身体里面）
    quad = np.array([[P[i, 0], P[i, 2]] for i in (LSH, RSH, RHIP, LHIP)])
    quad[2:, 1] -= 0.10          # 髋关节点下面还有一截身体（臀部/裆部）
    l2 = np.array([L[0], L[2]]); l2 = l2 / (np.linalg.norm(l2) + 1e-9)
    for i, sgn, ext in ((0, 1, 0.03), (1, -1, 0.03), (2, -1, 0.07), (3, 1, 0.07)):   # 髋关节点到身体外侧还有 7 cm 左右
        quad[i] += sgn * ext * l2
    cen = quad.mean(0)
    quad = cen + (quad - cen) * (1 + 0.04 / max(1e-6, np.mean(np.linalg.norm(quad - cen, axis=1))))
    pts = np.array([[P[i, 0], P[i, 2], P[i, 1]] for i in (LSH, RSH, LHIP, RHIP)])
    A = np.c_[pts[:, 0], pts[:, 1], np.ones(4)]
    coef, *_ = np.linalg.lstsq(A, pts[:, 2], rcond=None)
    plane = lambda p2: float(coef[0] * p2[0] + coef[1] * p2[1] + coef[2])
    tdepth = 0.105 * float(abs(F[1])) + 0.04 * (1 - float(abs(F[1])))
    hc = {}; vis = {}; wsc = {'左手': float(score[LWRI]), '右手': float(score[RWRI])}
    # 手掌朝向（只用照片里的 2D：手腕→食指根、手腕→小指根 的叉积正负 = 看到的是手心还是手背）
    palm = {}
    for name, h0, sgn in (('左手', LHAND0, 1.0), ('右手', RHAND0, -1.0)):
        i0, i5, i17 = h0, h0 + 5, h0 + 17
        if min(score[i0], score[i5], score[i17]) > 0.5:
            v1 = np.array([P[i5, 0] - P[i0, 0], P[i5, 2] - P[i0, 2]])
            v2 = np.array([P[i17, 0] - P[i0, 0], P[i17, 2] - P[i0, 2]])
            cz = float(v1[0] * v2[1] - v1[1] * v2[0]) / max(1e-9, float(np.linalg.norm(v1) * np.linalg.norm(v2)))
            if abs(cz) > 0.2:
                palm[name] = 'back' if cz * sgn > 0 else 'palm'
    for name, h0, wr in (('左手', LHAND0, LWRI), ('右手', RHAND0, RWRI)):
        idx = [h0 + i for i in range(21) if score[h0 + i] > 0.3]
        hc[name] = P[idx].mean(0) if len(idx) >= 5 else P[wr].copy()
        vis[name] = float(np.mean(score[h0:h0 + 21]))
    head = None; eye_z = None
    nose_z = float(P[0, 2]) if ok[0] else None
    if ok[3] and ok[4]:
        hcn = (P[3] + P[4]) / 2
        hr = max(0.08, 0.6 * np.linalg.norm(P[3] - P[4]))
        head = (hcn, hr)
    if ok[1] and ok[2]:
        eye_z = float((P[1, 2] + P[2, 2]) / 2)
    thighs = []
    for hi, kn in ((LHIP, LKNE), (RHIP, RKNE)):
        if ok[hi] and ok[kn]:
            th = _n(P[kn] - P[hi])
            seated = float(np.dot(th, U)) > -0.6       # 大腿不是竖直往下 = 坐着/蹲着，才有“腿上”
            thighs.append((np.array([P[hi, 0], P[hi, 2]]), np.array([P[kn, 0], P[kn, 2]]), P[hi, 1], P[kn, 1], seated))
    return dict(fr=fr, shw=shw, hpw=hpw, torso2d=quad, wscore=wsc, palm=palm, plane=plane, tdepth=tdepth, hc=hc, vis=vis, head=head,
                eye_z=eye_z, nose_z=nose_z, thighs2d=thighs, ok=ok)


def face_check(P, ok, fr):
    """脸的朝向（眼睛中点 - 耳朵中点）与躯干朝向的夹角（度，水平面内）。只做记录。"""
    if not all(ok[i] for i in (1, 2, 3, 4)):
        return None
    f = (P[1] + P[2]) / 2 - (P[3] + P[4]) / 2
    U = fr[3]
    f = f - np.dot(f, U) * U
    t = fr[4]
    if np.linalg.norm(f) < 1e-6:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(_n(f), _n(t)), -1, 1))))


def disambiguate(P, score, ok, user_flip=None, prev=None, hyst=1.5):
    """P：角色空间点（x=左/镜头右, y=离镜头远, z=上，骨盆为原点）。返回 (新 P, info)。
    user_flip：{'arm_l': True, ...} 用户点了“前后翻转”的肢体：在自动结果上再整条翻一次。"""
    P0 = P.copy()
    if not all(ok[i] for i in (LSH, RSH, LHIP, RHIP)):
        return P0, dict(skipped='躯干看不全', choice={}, auto_flipped=[], user_flipped=[])
    geo = geometry(P0, score, ok)
    fr = geo['fr']
    usable = []
    for li, limb in enumerate(LIMBS):
        _, a, b, c, _, _ = limb
        usable.append(bool(ok[a] and ok[b] and ok[c]))
    states = [(0, 0), (0, 1), (1, 0), (1, 1)]
    cand = []          # cand[li][si] = (Pvariant, unary, terms)
    for li, limb in enumerate(LIMBS):
        row = []
        for st in (states if usable[li] else [(0, 0)]):
            Q = apply_state(P0, limb, st)
            g2 = dict(geo); g2['hc'] = dict(geo['hc'])
            if limb[5]:
                g2['hc'][limb[0]] = geo['hc'][limb[0]] + np.array([0, Q[limb[3], 1] - P0[limb[3], 1], 0])   # 手跟着手腕走
            jc, jwhy = joint_cost(Q, limb, fr)
            pc = pen_torso_head(Q, limb, fr, g2)
            oc, owhy = occ_cost(Q, limb, g2, fr)
            mc = model_cost(P0, limb, st, score)
            u = W['joint'] * jc + W['pen'] * pc + oc + mc
            if prev and LIMB_KEYS[li] in prev and tuple(prev[LIMB_KEYS[li]]) != tuple(st):
                u += hyst          # v0.4 视频：和上一帧选的前后不一样要多付代价（滞后），不会一帧前一帧后地闪
            row.append((st, Q, u, dict(joint=round(W['joint'] * jc, 2), pen=round(W['pen'] * pc, 2), occ=round(oc, 2),
                                       model=round(mc, 2), why=jwhy + owhy)))
        cand.append(row)
    # 两两之间穿模（胳膊-胳膊，胳膊-腿，腿-腿）
    best = None
    import itertools
    for combo in itertools.product(*[range(len(r)) for r in cand]):
        tot = sum(cand[li][si][2] for li, si in enumerate(combo))
        pair = 0.0
        for i in range(4):
            for j in range(i + 1, 4):
                if not (usable[i] and usable[j]):
                    continue
                if not LIMBS[i][5] and not LIMBS[j][5]:
                    pair += pen_pair(cand[i][combo[i]][1], LIMBS[i], cand[j][combo[j]][1], LIMBS[j]) * 0.5
                else:
                    pair += pen_pair(cand[i][combo[i]][1], LIMBS[i], cand[j][combo[j]][1], LIMBS[j])
        tot += 0.0 * pair      # 胳膊之间的贴近/重叠交给后面的穿模修正，不用来定前后
        if best is None or tot < best[0] - 1e-9:
            best = (tot, combo, pair)
    tot, combo, pair = best
    Q = P0.copy()
    choice = {}; flipped = []; terms = {}
    for li, si in enumerate(combo):
        st, Qi, u, tm = cand[li][si]
        limb = LIMBS[li]
        Q = apply_state(Q, limb, st)
        choice[LIMB_KEYS[li]] = st
        terms[limb[0]] = tm
        if st != (0, 0):
            # 只把“末端前后真的换了边”的当作翻转（深度很小的翻转看不出来）
            if abs(Qi[limb[3], 1] - P0[limb[3], 1]) > 0.03:
                flipped.append(limb[0])
    user = []
    for li, limb in enumerate(LIMBS):
        if user_flip and user_flip.get(LIMB_KEYS[li]) and usable[li]:
            Q = apply_state(Q, limb, (1, 1))     # 整条肢体以肩/髋为轴前后镜像
            user.append(limb[0])
    # 每只手最后应该在哪一侧（给“不穿模”修正用：推开时不许把手推到另一侧去）
    sides = {}
    frQ = torso_frame(Q)
    for li, (key, ref_head) in enumerate((('arm_l', None), ('arm_r', None))):
        limb = LIMBS[li]
        if not usable[li]:
            continue
        _, a, b, c, _, _ = limb
        gq = geometry(Q, score, ok)
        hd = gq['head']
        near_head = hd is not None and _head_dist(Q, c, hd, ok) < 2.4 * hd[1]
        pv = gq['palm'].get(LIMBS[li][0])
        if near_head and Q[c, 2] > Q[a, 2] - 0.05 and pv:
            sides[key] = (-1 if pv == 'palm' else 1, 'head')     # 头边上：手心可见 → 头后；手背可见 → 脸前
            continue
        if near_head and Q[c, 2] > Q[a, 2] + 0.10 and Q[b, 2] > Q[a, 2] + 0.03:
            sides[key] = (-1, 'head')            # 抱头：手在头后
            continue
        if near_head and (Q[c, 2] > Q[a, 2] or (gq['nose_z'] is not None and gq['nose_z'] - 2.2 * hd[1] < Q[c, 2] < gq['nose_z'])):
            sides[key] = (1, 'head')             # 托腮、举手机到脸前：手在脸前
            continue
        off = float(np.dot(Q[c] - frQ[0], frQ[4]))
        if abs(off) > 0.04:
            sides[key] = (1 if off > 0 else -1, 'torso')
    # 膝盖在骨盆前/后（明显的才记）
    Lp = _n(Q[LHIP] - Q[RHIP]); Fp = np.cross(Lp, frQ[3]); Fp = _n(Fp - np.dot(Fp, Lp) * Lp)
    pc = (Q[LHIP] + Q[RHIP]) / 2
    for li, key in ((2, 'leg_l'), (3, 'leg_r')):
        if not usable[li]:
            continue
        off = float(np.dot(Q[LIMBS[li][2]] - pc, Fp))
        if abs(off) > 0.08:
            sides[key] = (1 if off > 0 else -1, 'pelvis')
    info = dict(choice=choice, auto_flipped=flipped, user_flipped=user, sides=sides, terms=terms, pair_pen=round(W['pen'] * pair, 2),
                total=round(tot, 2), face_vs_torso_deg=face_check(P0, ok, fr),
                hand_vis={k: round(v, 2) for k, v in geo['vis'].items()}, palm=geo['palm'])
    return Q, info


def manual_only(P, ok, user_flip):
    """不做自动判断，只按用户的“前后翻转”镜像肢体（plaus=False 时用）。"""
    Q = P.copy(); user = []
    for li, limb in enumerate(LIMBS):
        _, a, b, c, _, _ = limb
        if user_flip and user_flip.get(LIMB_KEYS[li]) and ok[a] and ok[b] and ok[c]:
            Q = apply_state(Q, limb, (1, 1)); user.append(limb[0])
    return Q, dict(choice={}, auto_flipped=[], user_flipped=user)


def joint_total(P):
    """四肢关节范围代价之和（P 只需要肩、肘、腕、髋、膝、踝 12 个点）。"""
    fr = torso_frame(P)
    return float(sum(joint_cost(P, limb, fr)[0] for limb in LIMBS))
