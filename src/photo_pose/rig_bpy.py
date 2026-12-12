# -*- coding: utf-8 -*-
"""Blender 骨架 <-> solver 的桥：读静止姿势、认骨骼、写当前帧姿势（不插关键帧）。

写姿势的方式（v0.2）：
  · 先算出每根身体骨骼“应该朝哪”（骨架空间的朝向）。
  · 骨骼如果被“复制旋转/复制变换”约束从别的骨骼（控制器）拿旋转，就把旋转写到那个控制器上
    （例如红蓝黄绿小人：XIAOBI_R 跟着 CTRL_FK_XIAOBI_R、DATUI_R 跟着 FK_右大腿）。
  · 骨骼链上有 IK：把 IK 目标挪到摆好后手腕/脚踝的位置（有极向目标也一起摆），IK 就不会把手脚拉走。
  · 写完让 Blender 真算一次，逐根检查身体骨骼是不是真的到了该到的方向；
    有骨骼没跟上（被别的约束/驱动器管着）→ 全部撤回，姿势不改，并列出是哪几根骨骼。
"""
import json
import numpy as np
from mathutils import Matrix, Vector

from . import solver as S
from . import rigmap

MAP_PROP = 'photo_pose_map'      # 手动骨骼对应存在骨架对象的这个自定义属性里（JSON）


# ---------------------------------------------------------------- 读骨架
def constraint_info(obj):
    info = {}
    for pb in obj.pose.bones:
        cs = []
        for c in pb.constraints:
            tgt = getattr(c, 'target', None)
            pt = getattr(c, 'pole_target', None)
            cs.append(dict(type=c.type, name=c.name, subtarget=getattr(c, 'subtarget', '') or '',
                           pole_subtarget=getattr(c, 'pole_subtarget', '') or '',
                           influence=float(c.influence), mute=bool(c.mute), same_obj=(tgt == obj),
                           pole_same_obj=(pt == obj), mix=getattr(c, 'mix_mode', 'REPLACE'),
                           owner_space=getattr(c, 'owner_space', ''), target_space=getattr(c, 'target_space', ''),
                           use=(getattr(c, 'use_x', True), getattr(c, 'use_y', True), getattr(c, 'use_z', True)),
                           use_tail=getattr(c, 'use_tail', True), chain_count=getattr(c, 'chain_count', 0)))
        info[pb.name] = cs
    return info


def weighted_bones(obj):
    """被网格（骨架修改器指向这个骨架）的顶点组用到的骨骼名。"""
    import bpy
    out = set()
    for o in bpy.data.objects:
        if o.type != 'MESH':
            continue
        if any(m.type == 'ARMATURE' and m.object == obj for m in o.modifiers):
            out.update(vg.name for vg in o.vertex_groups)
    return out


def get_manual(obj):
    try:
        s = obj.get(MAP_PROP)
        return json.loads(s) if s else None
    except Exception:
        return None


def set_manual(obj, m):
    if m:
        obj[MAP_PROP] = json.dumps(m, ensure_ascii=False)
    elif MAP_PROP in obj.keys():
        del obj[MAP_PROP]


def _up(obj):
    R = np.array(obj.matrix_world.to_3x3().normalized())
    return np.linalg.inv(R) @ np.array([0, 0, 1.0])


def read_rig(obj, use_manual=True):
    bones = {}
    for b in obj.data.bones:
        bones[b.name] = dict(parent=b.parent.name if b.parent else None,
                             rest=np.array(b.matrix_local), head=np.array(b.head_local), tail=np.array(b.tail_local))
    cons = constraint_info(obj)
    iks = rigmap.ik_targets(cons)
    deform = {b.name for b in obj.data.bones if b.use_deform}
    up = _up(obj)
    prof, names = rigmap.match(bones.keys(), bones=bones, up=up, deform=deform, exclude=iks,
                               weighted=weighted_bones(obj), manual=get_manual(obj) if use_manual else None)
    rig = S.Rig(bones, names, world_up_arm=up)
    rig.profile = prof
    rig.cons = cons
    return rig, prof


def check_rig(obj):
    """返回 (可以用吗, 说明文字)"""
    if obj is None or obj.type != 'ARMATURE':
        return False, '请选一个骨架（Armature）'
    rig, prof = read_rig(obj)
    m = rig.names
    miss = rigmap.missing_zh(m)
    if miss:
        return False, '认不出这个骨架：找不到 %s。请在下面“骨骼对应”里手动指定' % '、'.join(miss)
    nf = sum(1 for k in m if 'Hand' in k and k[-1].isdigit())
    via = sum(1 for b in m.values() if driver_of(rig.cons, b)[0] != b)
    s = '%s · %d 个部位已对应' % (rigmap.PROFILE_LABEL.get(prof, prof or ''), len(m))
    if nf >= 15:
        s += '（含手指）'
    if via:
        s += ' · %d 个通过控制器摆' % via
    return True, s


def mapping_rows(obj):
    """面板用：[(逻辑名, 中文, 实际骨骼名或'')]"""
    rig, prof = read_rig(obj)
    return [(lg, zh, rig.names.get(lg, '')) for lg, zh in rigmap.SLOTS], prof


# ---------------------------------------------------------------- 约束：找真正该写的骨骼
def driver_of(cons, b, depth=0):
    """骨骼 b 的旋转如果完全由“复制旋转/复制变换”约束从同一骨架的另一根骨骼拿，
    返回 (那根骨骼, 'pose'|'local')；否则 (b, 'self')。"""
    for c in reversed(cons.get(b, [])):        # 后面的约束覆盖前面的
        if c['mute'] or c['influence'] < 0.999 or c['type'] not in ('COPY_ROTATION', 'COPY_TRANSFORMS'):
            continue
        if not c['same_obj'] or not c['subtarget'] or c['subtarget'] == b:
            continue
        if c['type'] == 'COPY_ROTATION' and (c['mix'] != 'REPLACE' or not all(c['use'])):
            continue
        os_, ts = c['owner_space'], c['target_space']
        if os_ == ts and os_ in ('POSE', 'WORLD'):
            kind = 'pose'
        elif os_ == ts and os_ == 'LOCAL':
            kind = 'local'
        else:
            continue
        if depth < 5 and kind == 'pose':
            w, k2 = driver_of(cons, c['subtarget'], depth + 1)
            if k2 in ('self', 'pose'):
                return w, 'pose'
        return c['subtarget'], kind
    return b, 'self'


def _rot_of(R):
    """去掉缩放的 3x3"""
    U, _, Vt = np.linalg.svd(R)
    Q = U @ Vt
    if np.linalg.det(Q) < 0:
        U[:, -1] *= -1; Q = U @ Vt
    return Q


def _set_rot(pb, M3):
    m = Matrix([list(r) for r in M3])
    mode = pb.rotation_mode
    q = m.to_quaternion()
    if mode == 'QUATERNION':
        pb.rotation_quaternion = q
    elif mode == 'AXIS_ANGLE':
        ax, ang = q.to_axis_angle()
        pb.rotation_axis_angle = (ang, ax.x, ax.y, ax.z)
    else:
        pb.rotation_euler = m.to_euler(mode, pb.rotation_euler)


def _snapshot(obj):
    return {pb.name: (tuple(pb.rotation_quaternion), tuple(pb.rotation_euler), tuple(pb.rotation_axis_angle),
                      tuple(pb.location), tuple(pb.scale)) for pb in obj.pose.bones}


def _restore(obj, snap):
    for pb in obj.pose.bones:
        s = snap.get(pb.name)
        if s is None:
            continue
        pb.rotation_quaternion, pb.rotation_euler, pb.rotation_axis_angle, pb.location, pb.scale = s


def _depsgraph_update(obj):
    import bpy
    obj.update_tag(refresh={'OBJECT', 'DATA'})
    bpy.context.view_layer.update()


class PoseNotApplied(RuntimeError):
    pass


def apply(obj, rig, res, verify=True, tol_deg=12.0):
    """把 solver 结果写到骨架当前帧（不插关键帧）。返回 dict(written=[...], via={...}, max_err_deg=...)。"""
    import bpy
    pose = obj.pose.bones
    bpy.context.view_layer.update()
    snap = _snapshot(obj)
    B = rig.bones
    rest = {b: np.asarray(B[b]['rest'], float) for b in B}
    hips = rig.real('Hips')

    def is_desc(b, a):
        p = B[b]['parent']
        while p is not None:
            if p == a:
                return True
            p = B[p]['parent']
        return False

    # 身体骨骼摆好后应该有的朝向（骨架空间）：G · D · Rest；G = Hips 父骨骼当前相对静止的变换（角色整体移动/转向保留）
    par = B[hips]['parent'] if hips else None
    G = np.array(pose[par].matrix) @ np.linalg.inv(rest[par]) if par else np.eye(4)
    G3 = _rot_of(G[:3, :3])
    mapped = [b for b in rig.names.values() if b in pose]
    want_rot = {b: G3 @ res['D'][b] @ rest[b][:3, :3] for b in mapped}
    want_pos = {b: (G3 @ res['pos'][b][0] + G[:3, 3], G3 @ res['pos'][b][1] + G[:3, 3]) for b in mapped}

    # 该写哪根骨骼
    writes = {}          # 骨骼 -> ('pose', 3x3 朝向) | ('basis', 3x3 局部旋转)
    via = {}
    for b in mapped:
        w, kind = driver_of(rig.cons, b)
        if w not in pose:
            w, kind = b, 'self'
        if kind == 'local':
            writes[w] = ('basis', res['basis'][b])
        else:
            writes[w] = ('pose', want_rot[b])
        if w != b:
            via[b] = w
    # IK：把目标挪到摆好后的链尾，极向目标放到弯曲的一侧
    snaps = {}
    for b in mapped:
        for c in rig.cons.get(b, []):
            if c['type'] != 'IK' or c['mute'] or c['influence'] <= 0 or not c['same_obj'] or c['subtarget'] not in pose:
                continue
            tip = want_pos[b][1] if c['use_tail'] else want_pos[b][0]
            snaps[c['subtarget']] = tip
            if c['pole_same_obj'] and c['pole_subtarget'] in pose:
                parent_b = B[b]['parent']
                if parent_b in want_pos:
                    a0, el = want_pos[parent_b][0], want_pos[b][0]
                    mid = (a0 + tip) / 2
                    n = el - mid
                    if np.linalg.norm(n) < 1e-6:
                        n = G3 @ np.array([0, -1.0, 0])
                    n = n / np.linalg.norm(n)
                    snaps[c['pole_subtarget']] = el + n * np.linalg.norm(el - a0)
    # 要动的骨骼：写的、挪的，以及 Hips 到它们之间的骨骼（这些清零，跟算法假设一致）
    touched = set(writes) | set(snaps)
    path = set()
    for b in list(touched) + mapped:
        p = B[b]['parent']
        while p is not None and hips and (p == hips or is_desc(p, hips)):
            path.add(p)
            p = B[p]['parent']
    reset_set = (path | set(mapped)) - touched
    changed = touched | reset_set
    # 被驱动器控制的属性不写
    driven_props = set()
    if obj.animation_data:
        for d in obj.animation_data.drivers:
            driven_props.add(d.data_path)

    def _free(b, prop):
        return 'pose.bones["%s"].%s' % (b, prop) not in driven_props

    # 按父子顺序算（不靠 Blender 中途刷新）：P = 父的姿势矩阵 · 父静止⁻¹ · 自己静止 · 基础变换
    P = {}
    dirty_set = set()
    for b in rig.order:
        p = B[b]['parent']
        dirty = b in changed or (p is not None and p in dirty_set)
        if not dirty:
            P[b] = np.array(pose[b].matrix)
            continue
        base = (P[p] @ np.linalg.inv(rest[p]) @ rest[b]) if p is not None else rest[b].copy()
        b3 = _rot_of(base[:3, :3])
        pb = pose[b]
        if b in writes:
            kind, M = writes[b]
            Rb = (b3.T @ M) if kind == 'pose' else M
            Rb = _rot_of(Rb)
            if _free(b, 'rotation_quaternion') and _free(b, 'rotation_euler'):
                _set_rot(pb, Rb)
            loc = np.zeros(3)
            if b == hips:
                loc = np.linalg.inv(base[:3, :3]) @ (G3 @ np.asarray(res.get('hips_delta', np.zeros(3))))
            if b in snaps:
                loc = np.linalg.inv(base[:3, :3]) @ (snaps[b] - base[:3, 3])
            if _free(b, 'location'):
                pb.location = Vector(loc)
            pb.scale = (1, 1, 1)
            Bm = np.eye(4); Bm[:3, :3] = Rb; Bm[:3, 3] = loc
        elif b in snaps:
            loc = np.linalg.inv(base[:3, :3]) @ (snaps[b] - base[:3, 3])
            _set_rot(pb, np.eye(3))
            if _free(b, 'location'):
                pb.location = Vector(loc)
            Bm = np.eye(4); Bm[:3, 3] = loc
        else:
            if b in reset_set:
                _set_rot(pb, np.eye(3)); pb.location = (0, 0, 0); pb.scale = (1, 1, 1)
                Bm = np.eye(4)
            else:   # 子孙骨骼：保持自己原来的局部变换
                Bm = np.array(pb.matrix_basis)
        Pm = base @ Bm
        if b in mapped and via.get(b):                 # 被控制器驱动：朝向等于控制器给的
            Pm = Pm.copy(); Pm[:3, :3] = want_rot[b]
        P[b] = Pm
        dirty_set.add(b)
    obj.update_tag()
    _depsgraph_update(obj)

    # 检查：身体骨骼是否真的摆到了
    out = dict(written=sorted(touched), via=via, max_err_deg=0.0, bad=[])
    if verify:
        Ht = max(1e-6, float(np.ptp(np.array([want_pos[b][0] for b in mapped] + [want_pos[b][1] for b in mapped]) @ rig.world_up)))
        bad = []
        mx = 0.0
        full = {}
        out['full_err_deg'] = full
        for lg, b in rig.names.items():
            if b not in pose:
                continue
            M = np.array(pose[b].matrix)
            Rn = _rot_of(M[:3, :3]); y_now = Rn[:, 1]; y_want = want_rot[b][:, 1]
            ang = float(np.degrees(np.arccos(np.clip(np.dot(y_now, y_want), -1, 1))))
            try:   # 只记录：整根骨骼（含绕自身轴的扭转）和算法要的差多少度
                full[lg] = round(float(np.degrees(np.arccos(np.clip((np.trace(Rn.T @ _rot_of(want_rot[b])) - 1) / 2, -1, 1)))), 2)
            except Exception:  # noqa
                pass
            dp = float(np.linalg.norm(M[:3, 3] - want_pos[b][0])) / Ht
            mx = max(mx, ang)
            core = not (lg[-1].isdigit() and 'Hand' in lg)        # 手指不算硬性失败
            if core and (ang > tol_deg or dp > 0.06):
                bad.append((lg, b, ang, dp))
        out['max_err_deg'] = mx
        out['bad'] = bad
        if bad:
            _restore(obj, snap)
            obj.update_tag()
            _depsgraph_update(obj)
            names = '、'.join('%s（%s，差 %.0f°）' % (rigmap.SLOT_ZH.get(lg, lg), b, ang) for lg, b, ang, dp in bad[:6])
            raise PoseNotApplied('这些骨骼没能跟着照片摆：%s。它们可能被约束、驱动器或 IK 管着。'
                                 '姿势已经撤回、没有改动。请在“骨骼对应”里改成对应的控制器骨骼。' % names)
    return out


def reset(obj, keep_global=True):
    """所有身体骨骼清零。keep_global：Hips 上面的整体控制器（CTRL_GLOBAL 这类）保留，角色不会被“拽回原点”。"""
    keep = set()
    if keep_global:
        try:
            rig, _ = read_rig(obj)
            hips = rig.real('Hips')
            p = obj.data.bones[hips].parent if hips and hips in obj.data.bones else None
            while p is not None:
                keep.add(p.name); p = p.parent
        except Exception:  # noqa
            keep = set()
    for pb in obj.pose.bones:
        if pb.name in keep:
            continue
        pb.location = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        pb.rotation_axis_angle = (0, 0, 1, 0)
        pb.scale = (1, 1, 1)
    obj.update_tag()


def posed_points(obj):
    """Blender 实际算出来的每根骨骼 head/tail（骨架空间），测试用。"""
    return {pb.name: (np.array(pb.head), np.array(pb.tail)) for pb in obj.pose.bones}


# ---------------------------------------------------------------- 网格（v0.3：防穿模）
_MESH_CACHE = {}


def _deform_meshes(obj):
    import bpy
    out = []
    for o in bpy.data.objects:
        if o.type != 'MESH' or not o.vertex_groups:
            continue
        if any(m.type == 'ARMATURE' and m.object == obj for m in o.modifiers):
            out.append(o)
    return out


def mesh_parts(obj):
    """角色网格的静止姿势顶点，按“权重最大的骨骼”分组（骨架空间）。{骨骼名: (n,3)}。没有网格时返回 {}。"""
    meshes = _deform_meshes(obj)
    key = (obj.name, tuple((o.name, o.data.name, len(o.data.vertices)) for o in meshes))
    if key in _MESH_CACHE:
        return _MESH_CACHE[key][0]
    Ai = np.linalg.inv(np.array(obj.matrix_world))
    groups = {}
    vmap = {}
    for o in meshes:
        M = Ai @ np.array(o.matrix_world)
        names = [g.name for g in o.vertex_groups]
        n = len(o.data.vertices)
        co = np.zeros(n * 3); o.data.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
        co = co @ M[:3, :3].T + M[:3, 3]
        dom = np.full(n, -1, int)
        for v in o.data.vertices:
            best = 0.0
            for g in v.groups:
                if g.weight > best and g.group < len(names) and names[g.group] in obj.data.bones:
                    best = g.weight; dom[v.index] = g.group
        vmap[o.name] = (dom, names)
        for gi in np.unique(dom[dom >= 0]):
            groups.setdefault(names[gi], []).append(co[dom == gi])
    parts = {b: np.concatenate(v) for b, v in groups.items()}
    _MESH_CACHE.clear()
    _MESH_CACHE[key] = (parts, vmap)
    return parts


_CT_CACHE = {}


def contacts_for(obj, rig):
    """角色网格 -> contact.Contacts（缓存：同一个骨架、同一套网格、同一套骨骼对应只建一次）。"""
    from . import contact
    parts = mesh_parts(obj)
    if not parts:
        return None
    key = (obj.name, tuple(sorted(rig.names.items())), tuple(sorted((b, len(v)) for b, v in parts.items())))
    ct = _CT_CACHE.get(key)
    if ct is None:
        ct = contact.Contacts(rig, parts)
        if len(_CT_CACHE) > 8:
            _CT_CACHE.clear()
        _CT_CACHE[key] = ct
    return ct


def _parent_G(obj, rig):
    """Hips 父骨骼（整体控制器）现在相对静止的变换（骨架空间 4x4）。"""
    hips = rig.real('Hips')
    par = rig.bones[hips]['parent'] if hips else None
    if not par or par not in obj.pose.bones:
        return np.eye(4)
    return np.array(obj.pose.bones[par].matrix) @ np.linalg.inv(np.asarray(rig.bones[par]['rest'], float))


def mesh_lowest(obj, rig):
    """Blender 真算出来的角色网格（摆好姿势后）沿“世界向上”的最低点（骨架空间坐标的高度）。没有网格返回 None。"""
    import bpy
    dg = bpy.context.evaluated_depsgraph_get()
    Ai = np.linalg.inv(np.array(obj.matrix_world))
    up = rig.world_up
    lo = None
    for o in _deform_meshes(obj):
        oe = o.evaluated_get(dg)
        me = oe.to_mesh()
        try:
            n = len(me.vertices)
            if not n:
                continue
            co = np.zeros(n * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
            M = Ai @ np.array(oe.matrix_world)
            z = float(((co @ M[:3, :3].T + M[:3, 3]) @ up).min())
            lo = z if lo is None else min(lo, z)
        finally:
            oe.to_mesh_clear()
    return lo


def rest_ground(obj, rig):
    """“原来的地面”：静止姿势的网格最低点，跟着整体控制器（CTRL_GLOBAL 之类）现在的位置/转向走。"""
    parts = mesh_parts(obj)
    if not parts:
        return None
    V = np.concatenate(list(parts.values()))
    G = _parent_G(obj, rig)
    return float(((V @ G[:3, :3].T + G[:3, 3]) @ rig.world_up).min())


def ground_exact(obj, rig, res, tol=2e-4):
    """v0.4：按 Blender 真算出来的网格最低点贴地（整个角色上下挪，落在原来的地面高度）。
    返回 dict(target, before, after, shift)（高度，骨架空间单位）。"""
    tgt = rest_ground(obj, rig)
    lo = mesh_lowest(obj, rig)
    out = dict(target=tgt, before=lo, after=lo, shift=0.0)
    if tgt is None or lo is None:
        return out
    up = rig.world_up
    for _ in range(2):
        d = tgt - lo
        if abs(d) < tol * max(1e-6, float(np.ptp(np.concatenate(list(mesh_parts(obj).values())) @ up))):
            break
        G3 = _rot_of(_parent_G(obj, rig)[:3, :3])
        sb = G3.T @ (up * d)                      # 身体坐标（Hips 父骨骼之前）里的平移
        res['hips_delta'] = np.asarray(res.get('hips_delta', np.zeros(3)), float) + sb
        res['pos'] = {k: (h + sb, t + sb) for k, (h, t) in res['pos'].items()}
        apply(obj, rig, res, verify=False)
        out['shift'] += d
        lo = mesh_lowest(obj, rig)
    out['after'] = lo
    return out


def real_overlap(obj, rig, contacts):
    """用 Blender 真算出来的网格（摆姿后）检查穿模：返回 dict(n, max_depth（相对身高）, pairs, bvh_pairs)。
    同一套部位对；深度用分离轴；另外用 BVHTree 三角面相交再查一遍（两种都报）。"""
    import bpy
    from mathutils.bvhtree import BVHTree
    from . import contact
    mesh_parts(obj)
    vmap = list(_MESH_CACHE.values())[0][1] if _MESH_CACHE else {}
    dg = bpy.context.evaluated_depsgraph_get()
    Ai = np.linalg.inv(np.array(obj.matrix_world))
    inv = {v: k for k, v in rig.names.items()}
    part_of = {}
    for b in rig.bones:
        p = b
        while p is not None and p not in inv:
            p = rig.bones[p]['parent'] if p in rig.bones else None
        if p is None:
            continue
        for part, lgs in contact.PARTS.items():
            if inv[p] in lgs:
                part_of[b] = part
    verts = {}; tris = {}
    for o in _deform_meshes(obj):
        if o.name not in vmap:
            continue
        dom, names = vmap[o.name]
        oe = o.evaluated_get(dg)
        me = oe.to_mesh()
        try:
            if len(me.vertices) != len(dom):
                continue
            M = Ai @ np.array(oe.matrix_world)
            n = len(me.vertices)
            co = np.zeros(n * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
            vpart = np.array([part_of.get(names[g], '') if g >= 0 else '' for g in dom], dtype=object)
            for p in set(vpart) - {''}:
                verts.setdefault(p, []).append(co[vpart == p])
            me.calc_loop_triangles()
            for t in me.loop_triangles:
                vs = list(t.vertices)
                ps = {vpart[i] for i in vs}
                if len(ps) == 1 and '' not in ps:
                    p = ps.pop()
                    tris.setdefault(p, []).append([tuple(co[i]) for i in vs])
        finally:
            oe.to_mesh_clear()
    verts = {p: np.concatenate(v) for p, v in verts.items()}
    out = dict(n=0, max_depth=0.0, pairs=[], bvh_pairs=[])
    bvh = {}
    for p, tl in tris.items():
        flat = [v for t in tl for v in t]
        bvh[p] = BVHTree.FromPolygons(flat, [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(tl))])
    H = contacts.height
    for a, b, ta, tb in contacts.pairs:
        if a not in verts or b not in verts:
            continue
        A = _trim(verts[a], a, rig, ta, obj); Bv = _trim(verts[b], b, rig, tb, obj)
        c = A.mean(0) - Bv.mean(0)
        # v0.4：分离轴除了“截掉肩/髋那头之后”的主轴，还要用整块方块（没截）的主轴——
        # 截短后的上臂接近正方体，主轴方向会乱，只用它会把穿插深度算大（p13804180 算成 2.1%，实际 0.7%）。
        # 多加分离轴只会让估计更接近真实深度（每个轴给的都是上界），不会算小。插件内部的估算一直用的是整块的主轴。
        axes = []
        for PA, PB in ((A, Bv), (verts[a], verts[b])):
            pa, pb_ = contact._pca(PA), contact._pca(PB); cr = contact._cross_all(pa, pb_); cr = cr[np.linalg.norm(cr, axis=1) > 1e-6]
            axes += [pa, pb_, cr / np.linalg.norm(cr, axis=1)[:, None]]
        d = contact.sat_depth(A, Bv, axes + [(c / (np.linalg.norm(c) + 1e-12))[None]])
        if d > 0:
            out['n'] += 1; out['pairs'].append((a, b, round(d / H, 4)))
            out['max_depth'] = max(out['max_depth'], d / H)
        if ta == 0 and tb == 0 and a in bvh and b in bvh and bvh[a].overlap(bvh[b]):
            out['bvh_pairs'].append((a, b))
    return out


def _trim(V, part, rig, t, obj):
    from . import contact
    if t <= 0 or part not in contact.PRIMARY or not rig.has(contact.PRIMARY[part]):
        return V
    pb = obj.pose.bones[rig.real(contact.PRIMARY[part])]
    h, tl = np.array(pb.head), np.array(pb.tail)
    ax = tl - h; L = np.linalg.norm(ax); ax = ax / L
    s = (V - h) @ ax
    return V + np.maximum(0, t * L - s)[:, None] * ax[None]
