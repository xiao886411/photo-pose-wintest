# -*- coding: utf-8 -*-
"""照片 -> 3D 全身关键点（COCO-WholeBody 133 点）。

人体框：YOLOX-tiny（HumanArt）；3D 关键点：RTMW3D-x（OpenMMLab，Apache-2.0）。
前后处理按 rtmlib 0.0.16（Apache-2.0，https://github.com/Tau-J/rtmlib）改写，
只依赖 numpy + opencv + onnxruntime。
"""
import os
import numpy as np

_SESS = {}


def providers_available():
    import onnxruntime as ort
    return ort.get_available_providers()


def _session(path, prefer_gpu=True):
    import onnxruntime as ort
    key = (path, prefer_gpu)
    if key in _SESS:
        return _SESS[key]
    so = ort.SessionOptions()
    so.log_severity_level = 3
    avail = ort.get_available_providers()
    provs = []
    if prefer_gpu and not force_cpu() and 'DmlExecutionProvider' in avail:
        provs.append('DmlExecutionProvider')
        so.enable_mem_pattern = False          # DirectML 要求
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    provs.append('CPUExecutionProvider')
    with open(path, 'rb') as fh:              # 先读成字节：路径里有中文也不出错
        data = fh.read()
    try:
        s = ort.InferenceSession(data, sess_options=so, providers=provs)
    except Exception:
        so = ort.SessionOptions(); so.log_severity_level = 3
        s = ort.InferenceSession(data, sess_options=so, providers=['CPUExecutionProvider'])
    _SESS[key] = s
    return s


def session_device(sess):
    p = sess.get_providers()
    return 'DirectML' if p and p[0] == 'DmlExecutionProvider' else 'CPU'


def force_cpu():
    return os.environ.get('PHOTOPOSE_DEVICE', '').upper() == 'CPU'


def clear_sessions():
    _SESS.clear()


def _run(sess, img):
    x = np.ascontiguousarray(img.transpose(2, 0, 1), dtype=np.float32)[None]
    return sess.run([o.name for o in sess.get_outputs()], {sess.get_inputs()[0].name: x})


def _nms(boxes, scores, thr):
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thr)[0] + 1]
    return keep


def detect_people(sess, img, size=(416, 416), nms_thr=0.45, score_thr=0.5):
    """返回 [(x1,y1,x2,y2,score), ...]，按面积从大到小。"""
    import cv2
    S = size
    pad = np.ones((S[0], S[1], 3), dtype=np.uint8) * 114
    ratio = min(S[0] / img.shape[0], S[1] / img.shape[1])
    rs = cv2.resize(img, (int(img.shape[1] * ratio), int(img.shape[0] * ratio)), interpolation=cv2.INTER_LINEAR)
    pad[:rs.shape[0], :rs.shape[1]] = rs
    out = _run(sess, pad)[0]
    if out.shape[-1] == 5:
        b, sc = out[0, :, :4] / ratio, out[0, :, 4]
        m = sc > 0.3
        res = np.concatenate([b[m], sc[m, None]], 1)
    else:
        grids, strides = [], []
        for st in (8, 16, 32):
            hs, ws = S[0] // st, S[1] // st
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            g = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(g); strides.append(np.full((*g.shape[:2], 1), st))
        grids = np.concatenate(grids, 1); strides = np.concatenate(strides, 1)
        out = out.copy()
        out[..., :2] = (out[..., :2] + grids) * strides
        out[..., 2:4] = np.exp(out[..., 2:4]) * strides
        p = out[0]; boxes = p[:, :4]; scores = (p[:, 4:5] * p[:, 5:])[:, 0]
        bx = np.empty_like(boxes)
        bx[:, 0] = boxes[:, 0] - boxes[:, 2] / 2; bx[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        bx[:, 2] = boxes[:, 0] + boxes[:, 2] / 2; bx[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
        bx /= ratio
        m = scores > score_thr
        if not m.any():
            return []
        bx, sc = bx[m], scores[m]
        keep = _nms(bx, sc, nms_thr)
        res = np.concatenate([bx[keep], sc[keep, None]], 1)
    H, W = img.shape[:2]
    res[:, [0, 2]] = np.clip(res[:, [0, 2]], 0, W); res[:, [1, 3]] = np.clip(res[:, [1, 3]], 0, H)
    area = (res[:, 2] - res[:, 0]) * (res[:, 3] - res[:, 1])
    return [tuple(r) for r in res[np.argsort(-area)]]


def _warp_matrix(center, scale, out_w, out_h):
    import cv2
    src_w = scale[0]
    src_dir = np.array([0., src_w * -0.5]); dst_dir = np.array([0., out_w * -0.5])
    src = np.zeros((3, 2), np.float32); dst = np.zeros((3, 2), np.float32)
    src[0] = center; src[1] = center + src_dir
    dst[0] = [out_w * 0.5, out_h * 0.5]; dst[1] = dst[0] + dst_dir
    d = src[0] - src[1]; src[2] = src[1] + np.r_[-d[1], d[0]]
    d = dst[0] - dst[1]; dst[2] = dst[1] + np.r_[-d[1], d[0]]
    return cv2.getAffineTransform(src, dst)


def pose3d(sess, img, bbox, size=(288, 384), z_range=2.1744869):
    """RTMW3D。返回 dict:
        kp2d (133,2) 图像像素坐标；kp3d (133,3) 模型空间（x 右、y 下、z 远离相机，单位≈米，以骨盆为零点附近）；
        score (133,)；
    """
    import cv2
    x1, y1, x2, y2 = bbox[:4]
    center = np.array([x1 + x2, y1 + y2], np.float32) * 0.5
    scale = np.array([x2 - x1, y2 - y1], np.float32) * 1.25
    w, h = size; ar = w / h
    if scale[0] > scale[1] * ar:
        scale = np.array([scale[0], scale[0] / ar], np.float32)
    else:
        scale = np.array([scale[1] * ar, scale[1]], np.float32)
    M = _warp_matrix(center, scale, w, h)
    crop = cv2.warpAffine(img, M, (int(w), int(h)), flags=cv2.INTER_LINEAR).astype(np.float32)
    crop = (crop - np.array([123.675, 116.28, 103.53])) / np.array([58.395, 57.12, 57.375])
    sx, sy, sz = _run(sess, crop)
    K = sx.shape[1]
    sx = sx.reshape(K, -1); sy = sy.reshape(K, -1); sz = sz.reshape(K, -1)
    loc = np.stack([np.argmax(sx, 1), np.argmax(sy, 1), np.argmax(sz, 1)], -1).astype(np.float32)
    score = np.minimum(sx.max(1), sy.max(1))
    k = loc / 2.0
    kz = (k[:, 2] / (h / 2) - 1) * z_range
    kp2d = k[:, :2] / np.array([w, h]) * scale + center - 0.5 * scale
    # 3D：x/y 用裁剪框像素换算成“与 z 同单位”：裁剪框高度对应 z 空间的 2*z_range（RTMW3D 训练时的归一化约定，见测试报告）
    kxy = (k[:, :2] - np.array([w, h]) / 2) / h * (2 * z_range)
    kp3d = np.concatenate([kxy, kz[:, None]], 1)
    return dict(kp2d=kp2d, kp3d=kp3d, score=score, bbox=np.array(bbox[:4]), crop_scale=scale, crop_center=center)


def _iou(a, b):
    a = [float(x) for x in a[:4]]; b = [float(x) for x in b[:4]]
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


class Estimator:
    def __init__(self, det_path, pose_path, prefer_gpu=True):
        self.paths = (det_path, pose_path)
        self.det = _session(det_path, prefer_gpu)
        self.pose = _session(pose_path, prefer_gpu)
        self.fallback_reason = ''

    @property
    def device(self):
        return session_device(self.pose)

    def _to_cpu(self, why):
        self.fallback_reason = why
        self.det = _session(self.paths[0], False)
        self.pose = _session(self.paths[1], False)

    def _run_once(self, img, person, prev_box=None):
        boxes = detect_people(self.det, img)
        if not boxes:
            return None
        person = min(person, len(boxes) - 1)
        if prev_box is not None:
            # v0.6 视频：跟着上一帧的那个人走（框重叠最多的），不再每帧按大小重新排——别人走近变大时不会换人
            ious = [_iou(b, prev_box) for b in boxes]
            j = int(np.argmax(ious))
            if ious[j] > 0.2:
                person = j
        r = pose3d(self.pose, img, boxes[person])
        r['n_people'] = len(boxes)
        r['img_wh'] = (img.shape[1], img.shape[0])
        return r

    def __call__(self, img, person=0, prev_box=None):
        if img is None or getattr(img, 'ndim', 0) != 3 or img.shape[2] != 3:
            raise RuntimeError('照片读取失败（不是彩色图片）')
        gpu = self.device != 'CPU'
        try:
            r = self._run_once(img, person, prev_box)
        except Exception as e:                       # 显卡（DirectML）出错：换 CPU 再来一次
            if not gpu:
                raise
            self._to_cpu('DirectML 出错：%s' % str(e)[:80])
            r = self._run_once(img, person, prev_box)
        if gpu and r is not None and not (np.all(np.isfinite(r['kp3d'])) and np.all(np.isfinite(r['score']))
                                          and float(np.max(r['score'])) > 0.05):
            self._to_cpu('DirectML 结果异常')       # 结果不正常（NaN/全 0）：换 CPU
            r = self._run_once(img, person, prev_box)
        if r is None:
            raise RuntimeError('照片里没找到人（人太小、太暗、被挡住，或者不是真人照片）')
        return r
