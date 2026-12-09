# -*- coding: utf-8 -*-
"""骨骼对应：逻辑名（Mixamo 风格）-> 实际骨骼名。

三种来源，按顺序：
  1. 用户在面板“骨骼对应”里手动指定的（存在骨架对象上，随 .blend 保存）；
  2. 名字表（PROFILES）：Mixamo，以及内置预设（例如可乐的红蓝黄绿小人骨架）；
  3. 结构识别（auto_structure）：不看名字，看骨骼在静止姿势里的位置/方向/父子关系，
     认出 骨盆-脊椎-脖子-头、左右 锁骨-上臂-前臂-手、左右 大腿-小腿-脚。
     用于任意命名（拼音、中文、自定义）的骨架。

只在“会变形的骨骼”（use_deform）里找身体骨骼；被当作 IK 目标的骨骼不算（它们是控制器）。
"""
import re
import numpy as np

from .solver import LOGICAL, LOGICAL_EXTRA, FINGERS

_MIXAMO = {n: [n] for n in LOGICAL + LOGICAL_EXTRA}
# 常见别名（Mixamo 不同导出器/改名工具）
_MIXAMO['Hips'] += ['Hip', 'Pelvis']
_MIXAMO['Spine2'] += ['Chest']

# 预设：可乐的“红蓝黄绿小人”骨架（拼音命名；注意它的 XIAOBI 是上臂、DABI 是前臂，按位置认，不按字面意思）。
# 结构识别也能认出同样的对应，这里留一份是为了名字完全一致时直接用、不用猜。
_HONGLAN = {
    'Hips': ['base2'], 'Spine': ['hand'], 'Neck': ['骨骼.006'], 'Head': ['tou'],
    'LeftShoulder': ['jian_L'], 'LeftArm': ['XIAOBI_L'], 'LeftForeArm': ['DABI_L'],
    'RightShoulder': ['jian_R'], 'RightArm': ['XIAOBI_R'], 'RightForeArm': ['DABI_R'],
    'LeftUpLeg': ['DATUI_L'], 'LeftLeg': ['XIAOTUI_L'], 'RightUpLeg': ['DATUI_R'], 'RightLeg': ['XIAOTUI_R'],
}

PROFILES = {
    'mixamo': _MIXAMO,
    'honglan': _HONGLAN,
}
PROFILE_LABEL = {'mixamo': 'Mixamo 骨架', 'honglan': '红蓝黄绿小人骨架（预设）', 'structure': '按骨骼位置自动识别',
                 'manual': '手动指定'}

# 面板上显示/可手动改的身体部位（手指不列出，太多）
SLOTS = [('Hips', '骨盆/重心'), ('Spine', '脊椎1'), ('Spine1', '脊椎2'), ('Spine2', '脊椎3/胸'), ('Neck', '脖子'), ('Head', '头'),
         ('LeftShoulder', '左锁骨/肩'), ('LeftArm', '左上臂'), ('LeftForeArm', '左前臂'), ('LeftHand', '左手'),
         ('RightShoulder', '右锁骨/肩'), ('RightArm', '右上臂'), ('RightForeArm', '右前臂'), ('RightHand', '右手'),
         ('LeftUpLeg', '左大腿'), ('LeftLeg', '左小腿'), ('LeftFoot', '左脚'), ('LeftToeBase', '左脚尖'),
         ('RightUpLeg', '右大腿'), ('RightLeg', '右小腿'), ('RightFoot', '右脚'), ('RightToeBase', '右脚尖')]
SLOT_ZH = dict(SLOTS)

REQUIRED = ['Hips', 'LeftUpLeg', 'RightUpLeg', 'LeftArm', 'RightArm', 'LeftForeArm', 'RightForeArm',
            'LeftLeg', 'RightLeg']


def strip(name):
    n = re.sub(r'^.*[:|]', '', name)
    n = re.sub(r'^mixamorig\d*_', '', n, flags=re.I)
    return n.lower()


def match_names(bone_names, profile='auto'):
    """名字表匹配。返回 (profile 名, {逻辑名: 实际骨骼名})，选匹配数最多的 profile。"""
    idx = {}
    for b in bone_names:
        idx.setdefault(strip(b), b)
    best = (None, {})
    for pname, table in PROFILES.items():
        if profile != 'auto' and pname != profile:
            continue
        m = {}
        for lg, cands in table.items():
            for c in cands:
                if c.lower() in idx:
                    m[lg] = idx[c.lower()]
                    break
        if len(m) > len(best[1]):
            best = (pname, m)
    return best


def missing_required(m):
    return [r for r in REQUIRED if r not in m] + ([] if ('Neck' in m or 'Head' in m) else ['Neck/Head'])


def missing_zh(m):
    out = []
    for r in missing_required(m):
        out.append('脖子/头' if r == 'Neck/Head' else SLOT_ZH.get(r, r))
    return out


# ---------------------------------------------------------------- 结构识别
_SIDE_L = re.compile(r'(^|[^a-z])(l|left|lft)([^a-z]|$)|左|^left', re.I)
_SIDE_R = re.compile(r'(^|[^a-z])(r|right|rgt)([^a-z]|$)|右|^right', re.I)


def side_of_name(name):
    n = strip(name)
    l = bool(_SIDE_L.search(n)); r = bool(_SIDE_R.search(n))
    if l and not r:
        return 'L'
    if r and not l:
        return 'R'
    return None


def _n(v):
    v = np.asarray(v, float)
    l = np.linalg.norm(v)
    return v / l if l > 1e-12 else v * 0


_END = re.compile(r'(_end$|\.end$|end$|_nub$|nub$|_tip$|headtop)', re.I)


def auto_structure(bones, up=(0, 0, 1), deform=None, exclude=(), weighted=None):
    """按静止姿势的几何结构认骨骼。
    bones: {名: dict(parent, head, tail)}（骨架空间）；up: 骨架空间里“世界向上”的方向；
    deform: 会变形的骨骼名集合（None = 全部）；exclude: 不参与的骨骼（IK 目标等控制器）。
    返回 (mapping, notes)。"""
    up = _n(up)
    names = [b for b in bones if (deform is None or b in deform) and b not in exclude]
    if weighted and len([b for b in names if b in weighted]) >= 6:
        names = [b for b in names if b in weighted]      # 只看真的带动网格的骨骼
    if len(names) < 6:
        names = [b for b in bones if b not in exclude]
    kids = {}
    for b in bones:
        kids.setdefault(bones[b]['parent'], []).append(b)
    names = [b for b in names if not (_END.search(strip(b)) and not kids.get(b))]   # 末端辅助骨（xxx_End）不算
    H = {b: np.asarray(bones[b]['head'], float) for b in bones}
    T = {b: np.asarray(bones[b]['tail'], float) for b in bones}
    L = {b: float(np.linalg.norm(T[b] - H[b])) for b in bones}
    names = [b for b in names if L[b] > 1e-6]
    notes = []
    if not names:
        return {}, ['没有可用的骨骼']
    pts = np.array([H[b] for b in names] + [T[b] for b in names])
    hts = pts @ up
    floor, top = float(hts.min()), float(hts.max())
    Ht = max(top - floor, 1e-6)
    eps = 0.03 * Ht

    def hgt(p):
        return (float(np.dot(p, up)) - floor) / Ht

    # 左右方向：名字里有 L/R（左/右）的骨骼的平均位置；没有就按 Blender 习惯（角色面朝 -Y，左 = +X）
    sl = [H[b] for b in names if side_of_name(b) == 'L']
    sr = [H[b] for b in names if side_of_name(b) == 'R']
    if sl and sr:
        left = np.mean(sl, 0) - np.mean(sr, 0)
    else:
        left = np.array([1.0, 0, 0])
        notes.append('骨骼名里没有左右标记，按“角色面朝 -Y”判断左右')
    left = _n(left - np.dot(left, up) * up)
    if np.linalg.norm(left) < 0.5:
        left = _n(np.cross(up, [0, 1.0, 0]))
    ctr = float(np.mean([np.dot(H[b], left) for b in names]))

    def lat(p):
        return float(np.dot(p, left)) - ctr

    def dirn(b):
        return _n(T[b] - H[b])

    def descends(b, a):
        p = bones[b]['parent']
        n = 0
        while p is not None and n < 200:
            if p == a:
                return True
            p = bones[p]['parent'] if p in bones else None
            n += 1
        return False

    def nxt(a, cond=lambda b: True):
        """接在 a 后面的骨骼：头部位置 ≈ a 的尾部；优先选 a 的子孙。"""
        c = [b for b in names if b != a and np.linalg.norm(H[b] - T[a]) < eps and cond(b)]
        if not c:
            return None
        c.sort(key=lambda b: (not descends(b, a), np.linalg.norm(H[b] - T[a]), -L[b]))
        return c[0]

    def prev(a, cond=lambda b: True):
        c = [b for b in names if b != a and np.linalg.norm(T[b] - H[a]) < eps and cond(b)]
        if not c:
            return None
        c.sort(key=lambda b: (not descends(a, b), np.linalg.norm(T[b] - H[a])))
        return c[0]

    def side_ok(b, s):
        sn = side_of_name(b)
        if sn is not None:
            return sn == s
        v = lat((H[b] + T[b]) / 2)
        return v > 0.02 * Ht if s == 'L' else v < -0.02 * Ht

    m = {}
    # ---- 腿：朝下的骨骼，后面接着一根差不多长、也朝下的骨骼
    for s, pre in (('L', 'Left'), ('R', 'Right')):
        cands = []
        for b in names:
            if not side_ok(b, s) or L[b] < 0.12 * Ht:
                continue
            if np.dot(dirn(b), -up) < 0.6 or not (0.2 < hgt(H[b]) < 0.75):
                continue
            k = nxt(b, lambda c: np.dot(dirn(c), -up) > 0.5 and 0.55 < L[c] / L[b] < 1.8)
            if k is None or hgt(T[k]) > 0.3:        # 腿要一直伸到地面附近（A 姿势的手臂不会）
                continue
            cands.append((hgt(H[b]), b, k))
        if not cands:
            continue
        cands.sort(reverse=True)
        _, th, sh = cands[0]
        m[pre + 'UpLeg'] = th; m[pre + 'Leg'] = sh
        ft = nxt(sh, lambda c: np.dot(dirn(c), up) < 0.5 and L[c] < 0.6 * L[sh])
        if ft:
            m[pre + 'Foot'] = ft
            toe = nxt(ft, lambda c: L[c] < L[ft] * 1.5 and np.dot(dirn(c), up) < 0.5)
            if toe:
                m[pre + 'ToeBase'] = toe

    # ---- 手臂：在肩膀高度、往外伸的两节（上臂 + 前臂，长度相近）
    for s, pre in (('L', 'Left'), ('R', 'Right')):
        sg = 1 if s == 'L' else -1
        out_ok = lambda b: np.dot(dirn(b), left) * sg > 0.25          # noqa: E731  往外
        cands = []
        for b in names:
            if not side_ok(b, s) or L[b] < 0.08 * Ht or not out_ok(b):
                continue
            if hgt(H[b]) < 0.6 or b in (m.get(pre + 'UpLeg'), m.get(pre + 'Leg')):
                continue
            k = nxt(b, lambda c: out_ok(c) or np.dot(dirn(c), -up) > 0.5)
            if k is None or not (0.6 < L[k] / L[b] < 1.7) or L[k] < 0.08 * Ht:
                continue
            cands.append((abs(lat(H[b])), -hgt(H[b]), b, k))
        if not cands:
            continue
        cands.sort()
        _, _, ua, fa = cands[0]
        m[pre + 'Arm'] = ua; m[pre + 'ForeArm'] = fa
        sh = prev(ua, lambda c: abs(lat(H[c])) < abs(lat(H[ua])))
        if sh and sh not in m.values():
            m[pre + 'Shoulder'] = sh
        hd = nxt(fa, lambda c: L[c] < L[fa] * 1.2)
        if hd:
            m[pre + 'Hand'] = hd

    # ---- 头、脖子、脊椎
    used = set(m.values())
    mid = [b for b in names if b not in used and abs(lat(H[b])) < 0.06 * Ht and abs(lat(T[b])) < 0.06 * Ht]
    upish = [b for b in mid if np.dot(dirn(b), up) > 0.5]
    if upish:
        head = max(upish, key=lambda b: (hgt(T[b]), L[b]))
        m['Head'] = head
        chain = [head]
        cur = head
        while True:
            p = prev(cur, lambda c: c in upish and c not in chain)
            if p is None:
                break
            chain.append(p); cur = p
        sh_h = np.mean([hgt(H[m[k]]) for k in ('LeftArm', 'RightArm') if k in m]) if ('LeftArm' in m or 'RightArm' in m) else 0.8
        lower = chain[1:]
        # 骨盆 = 最下面那节脊椎和两条大腿的最近共同父骨骼
        legs = [m[k] for k in ('LeftUpLeg', 'RightUpLeg') if k in m]
        root_sp = lower[-1] if lower else head

        def anc(b):
            out = []
            p = bones[b]['parent']
            while p is not None:
                out.append(p)
                p = bones[p]['parent'] if p in bones else None
            return out
        hips = None
        if legs:
            common = None
            for b in [root_sp] + legs:
                a = [b] + anc(b) if b == root_sp else anc(b)
                common = a if common is None else [x for x in common if x in a]
            if common:
                hips = common[0]
        if hips is None and lower:
            hips = lower[-1]
        if hips is not None:
            m['Hips'] = hips
            lower = [b for b in lower if b != hips and descends(b, hips)]
        neck = [b for b in lower if hgt(H[b]) > sh_h - 0.02]
        spine = [b for b in lower if b not in neck]
        if neck:
            m['Neck'] = neck[-1]          # 最下面那节脖子；上面多出来的跟着走
        spine = spine[::-1]               # 从下到上
        if len(spine) > 3:
            notes.append('脊椎有 %d 节，只摆最下面 3 节，其余跟着胸口' % len(spine))
        for lg, b in zip(('Spine', 'Spine1', 'Spine2'), spine[:3]):
            m[lg] = b
    return m, notes


def ik_targets(constraints):
    """constraints: {骨骼名: [dict(type, subtarget, pole_subtarget, influence, mute, same_obj)]} -> IK 目标骨骼集合"""
    out = set()
    for b, cs in constraints.items():
        for c in cs:
            if c['type'] == 'IK' and not c['mute'] and c['influence'] > 0 and c.get('same_obj'):
                if c.get('subtarget'):
                    out.add(c['subtarget'])
                if c.get('pole_subtarget') and c.get('pole_same_obj'):
                    out.add(c['pole_subtarget'])
    return out


def match(bone_names, profile='auto', bones=None, up=(0, 0, 1), deform=None, exclude=(), weighted=None, manual=None):
    """返回 (来源, {逻辑名: 实际骨骼名})。
    manual: {逻辑名: 骨骼名 或 ''}，用户手动指定的部位优先（'' = 这个部位不摆）。"""
    names = list(bone_names)
    pname, m = match_names(names, profile)
    if not (pname and not missing_required(m)) and bones is not None:
        ms, _ = auto_structure(bones, up, deform, exclude, weighted)
        if len(ms) > len(m) or (missing_required(m) and not missing_required(ms)):
            pname, m = 'structure', ms
    if manual:
        m = dict(m)
        for k, v in manual.items():
            if not v:
                m.pop(k, None)
            elif v in names:
                m[k] = v
        # 同一根骨骼不能对应两个部位：后指定的（手动）为准
        seen = {}
        for k in [k for k in m if k not in manual] + [k for k in m if k in manual]:
            seen.setdefault(m[k], []).append(k)
        for b, ks in seen.items():
            for k in ks[:-1]:
                m.pop(k, None)
        pname = 'manual'
    return pname, m
