# -*- coding: utf-8 -*-
"""评估：把摆好姿势的骨架关节投影回照片平面，与检测到的 2D 关键点比较（不依赖 bpy）。"""
import numpy as np
from . import solver as S

# 关节 = 上一节骨骼的尾部（不要求骨架有手/脚骨骼）
BODY_PAIRS = [('LeftArm', 'h', S.LSH), ('RightArm', 'h', S.RSH), ('LeftArm', 't', S.LELB), ('RightArm', 't', S.RELB),
              ('LeftForeArm', 't', S.LWRI), ('RightForeArm', 't', S.RWRI), ('LeftUpLeg', 'h', S.LHIP), ('RightUpLeg', 'h', S.RHIP),
              ('LeftUpLeg', 't', S.LKNE), ('RightUpLeg', 't', S.RKNE), ('LeftLeg', 't', S.LANK), ('RightLeg', 't', S.RANK)]


def hand_pairs(s, h0):
    out = [(s + 'Hand', 'h', h0)]
    for fi, f in enumerate(S.FINGERS):
        b = 1 + 4 * fi
        if f == 'Thumb':
            out += [(s + 'HandThumb2', 'h', h0 + 2), (s + 'HandThumb3', 'h', h0 + 3), (s + 'HandThumb3', 't', h0 + 4)]
        else:
            out += [(s + 'Hand%s1' % f, 'h', h0 + b), (s + 'Hand%s2' % f, 'h', h0 + b + 1),
                    (s + 'Hand%s3' % f, 'h', h0 + b + 2), (s + 'Hand%s3' % f, 't', h0 + b + 3)]
    return out


def project(rig, pos, C2A, facing_deg=0.0, mirror=False):
    """骨架空间点 -> 照片平面 (x 右, y 下)，单位任意。"""
    def f(p):
        c = C2A.T @ p                      # 角色空间 (左, 后, 上)
        if facing_deg:
            c = S.axis_angle([0, 0, 1], -np.radians(facing_deg)) @ c
        x = -c[0] if mirror else c[0]
        return np.array([x, -c[2]])
    return f


def sim_fit(A, B):
    """最小二乘求 s, t 使 s*A + t ≈ B（无旋转）。"""
    ma, mb = A.mean(0), B.mean(0)
    a, b = A - ma, B - mb
    s = np.sum(a * b) / max(1e-12, np.sum(a * a))
    return s, mb - s * ma


def reproj_error(rig, pos, C2A, kp2d, score, pairs, norm, thr=0.3, facing_deg=0.0, mirror=False):
    pr = project(rig, pos, C2A, facing_deg, mirror)
    A, B = [], []
    for lg, ht, k in pairs:
        if not rig.has(lg) or score[k] < thr:
            continue
        h, t = pos[rig.real(lg)]
        A.append(pr(h if ht == 'h' else t)); B.append(kp2d[k])
    if len(A) < 3:
        return None, 0
    A, B = np.array(A), np.array(B)
    s, t = sim_fit(A, B)
    e = np.linalg.norm(s * A + t - B, axis=1) / norm
    return float(np.mean(e)), len(A)
