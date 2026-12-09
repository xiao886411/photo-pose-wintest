# -*- coding: utf-8 -*-
"""读图/读视频帧/画骨架（opencv）。路径里有中文也能用（Windows 上 cv2.imread 不支持中文路径）。"""
import os
import struct
import tempfile
import numpy as np

IMAGE_EXT = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff')
VIDEO_EXT = ('.mp4', '.mov', '.avi', '.mkv', '.m4v', '.webm', '.flv', '.wmv')


def kind_of(path):
    e = os.path.splitext(path)[1].lower()
    if e in IMAGE_EXT:
        return 'IMAGE'
    if e in VIDEO_EXT:
        return 'VIDEO'
    return None


def _exif_orientation(data):
    """从 JPEG 字节里读 EXIF 方向（1-8），读不到返回 1。"""
    try:
        if data[:2] != b'\xff\xd8':
            return 1
        i = 2
        while i < len(data) - 4:
            if data[i] != 0xFF:
                return 1
            marker = data[i + 1]
            ln = struct.unpack('>H', data[i + 2:i + 4])[0]
            if marker == 0xE1 and data[i + 4:i + 10] == b'Exif\x00\x00':
                t = i + 10
                end = '<' if data[t:t + 2] == b'II' else '>'
                off = struct.unpack(end + 'I', data[t + 4:t + 8])[0]
                n = struct.unpack(end + 'H', data[t + off:t + off + 2])[0]
                for k in range(n):
                    e = t + off + 2 + 12 * k
                    tag = struct.unpack(end + 'H', data[e:e + 2])[0]
                    if tag == 0x0112:
                        return struct.unpack(end + 'H', data[e + 8:e + 10])[0]
                return 1
            if marker == 0xDA:
                return 1
            i += 2 + ln
    except Exception:
        pass
    return 1


def read_image(path):
    import cv2
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise RuntimeError('图片打不开（格式不支持或文件损坏）：' + os.path.basename(path))
    o = _exif_orientation(data[:65536].tobytes())
    if o == 3:
        img = cv2.rotate(img, cv2.ROTATE_180)
    elif o == 6:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif o == 8:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif o in (2, 4, 5, 7):
        img = cv2.flip(img, 1)
        if o == 4:
            img = cv2.rotate(img, cv2.ROTATE_180)
        elif o == 5:
            img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif o == 7:
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    return img


def write_jpg(path, img, q=90):
    import cv2
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError('写图片失败')
    buf.tofile(path)


def _short_path(path):
    if os.name != 'nt':
        return path
    try:
        import ctypes
        n = ctypes.windll.kernel32.GetShortPathNameW(path, None, 0)
        if n:
            b = ctypes.create_unicode_buffer(n)
            ctypes.windll.kernel32.GetShortPathNameW(path, b, n)
            return b.value
    except Exception:
        pass
    return path


_VCACHE = {}


def _open_video(path):
    import cv2
    cap = cv2.VideoCapture(path)
    if cap.isOpened():
        return cap
    sp = _short_path(path)
    if sp != path:
        cap = cv2.VideoCapture(sp)
        if cap.isOpened():
            return cap
    # 最后一招：复制到纯英文的临时路径
    import shutil
    tmp = os.path.join(tempfile.gettempdir(), 'photopose_video' + os.path.splitext(path)[1].lower())
    shutil.copyfile(path, tmp)
    cap = cv2.VideoCapture(tmp)
    if cap.isOpened():
        return cap
    raise RuntimeError('视频打不开（格式不支持或文件损坏）：' + os.path.basename(path))


def video_info(path):
    import cv2
    cap = _open_video(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    cap.release()
    return max(n, 1), fps


def read_video_frame(path, idx):
    import cv2
    cap = _open_video(path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(idx)))
        ok, img = cap.read()
        if not ok:
            # 部分格式跳转不准：从头顺序读
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            img = None
            for _ in range(int(idx) + 1):
                ok, fr = cap.read()
                if not ok:
                    break
                img = fr
        if img is None:
            raise RuntimeError('读不到视频第 %d 帧' % idx)
        return img
    finally:
        cap.release()


def fit(img, max_side):
    import cv2
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


BODY_LINES = [(5, 7), (7, 9), (6, 8), (8, 10), (11, 13), (13, 15), (12, 14), (14, 16), (5, 6), (11, 12), (5, 11), (6, 12),
              (15, 17), (15, 18), (15, 19), (16, 20), (16, 21), (16, 22), (0, 1), (0, 2), (1, 3), (2, 4)]
HAND_LINES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
              (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
LEFT_COL = (60, 60, 235)    # BGR 红 = 人物自己的左边
RIGHT_COL = (235, 140, 40)  # BGR 蓝 = 右边
MID_COL = (60, 220, 60)


def _side(a, b):
    if a in (5, 7, 9, 11, 13, 15, 17, 18, 19, 1, 3) and b in (5, 7, 9, 11, 13, 15, 17, 18, 19, 1, 3, 0):
        return LEFT_COL
    if a in (6, 8, 10, 12, 14, 16, 20, 21, 22, 2, 4) and b in (6, 8, 10, 12, 14, 16, 20, 21, 22, 2, 4, 0):
        return RIGHT_COL
    return MID_COL


def draw_skeleton(img, det, thr=0.3):
    import cv2
    out = img.copy()
    k, s = det['kp2d'], det['score']
    t = max(2, int(round(max(img.shape[:2]) / 300)))
    x1, y1, x2, y2 = [int(v) for v in det['bbox']]
    cv2.rectangle(out, (x1, y1), (x2, y2), (200, 200, 200), max(1, t // 2))
    for a, b in BODY_LINES:
        if s[a] > thr and s[b] > thr:
            c = _side(a, b) if not (a == 0 or b == 0) else (_side(b, b) if a == 0 else _side(a, a))
            if (a, b) in ((5, 6), (11, 12)):
                c = MID_COL
            cv2.line(out, tuple(int(v) for v in k[a]), tuple(int(v) for v in k[b]), c, t, cv2.LINE_AA)
    for h0, col in ((91, LEFT_COL), (112, RIGHT_COL)):
        for a, b in HAND_LINES:
            if s[h0 + a] > thr and s[h0 + b] > thr:
                cv2.line(out, tuple(int(v) for v in k[h0 + a]), tuple(int(v) for v in k[h0 + b]), col, max(1, t // 2), cv2.LINE_AA)
    for i in list(range(23)) + list(range(91, 133)):
        if s[i] > thr:
            cv2.circle(out, tuple(int(v) for v in k[i]), t if i < 23 else max(1, t // 2), (255, 255, 255), -1, cv2.LINE_AA)
    return out
