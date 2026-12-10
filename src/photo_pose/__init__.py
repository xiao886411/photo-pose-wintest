# -*- coding: utf-8 -*-
"""照片摆姿：一张照片 -> 骨架上的一个 3D 姿势（只改当前帧，不自动 K 帧）。"""
bl_info = {
    'name': '照片摆姿',
    'author': 'Hark',
    'version': (0, 3, 0),
    'blender': (4, 2, 0),
    'location': '3D 视图 > 侧边栏 (N) > 照片摆姿',
    'description': '从照片或视频帧识别人物 3D 姿势，摆到骨架上（Mixamo 或任意命名的人形骨架）',
    'category': 'Animation',
}

try:
    import bpy  # noqa
except ImportError:      # 在 Blender 外单独测试算法时
    bpy = None


def register():
    from . import ui
    ui.register()


def unregister():
    from . import ui
    ui.unregister()
