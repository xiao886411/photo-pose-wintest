# -*- coding: utf-8 -*-
"""带界面的真实流程 + 截图（Windows 上跑）：装插件 → 准备 AI → 打开可乐的骨架文件 → 选红人 → 换照片 → 识别 → 应用 → 截图。
blender --factory-startup --window-geometry 0 0 1920 1080 --python gui_shot2.py -- <插件zip> <骨架.blend> <照片> <输出目录>"""
import bpy, os, sys, json, time, traceback

a = sys.argv[sys.argv.index('--') + 1:]
ZIP, BLEND, PHOTO, OUT = [x.strip('"') for x in a[:4]]
os.makedirs(OUT, exist_ok=True)
S = {'blender': bpy.app.version_string, 'ok': True, 'errors': [], 'log': []}
st = {'phase': 'boot', 't0': time.time()}


def L(*x):
    S['log'].append(' '.join(str(i) for i in x)); save()


def save():
    with open(os.path.join(OUT, 'gui_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump(S, fh, ensure_ascii=False, indent=1, default=str)


def mods():
    m = [n for n in sys.modules if n.endswith('photo_pose.ui')][0]
    return sys.modules[m], sys.modules[m.replace('.ui', '.setup_ai')]


def fail():
    S['ok'] = False; S['errors'].append(traceback.format_exc()); save()
    bpy.ops.wm.quit_blender()


def view3d():
    win = bpy.context.window_manager.windows[0]
    for ar in win.screen.areas:
        if ar.type == 'VIEW_3D':
            return win, ar
    return win, None


def step():
    try:
        ui, AI = mods()
        ph = st['phase']
        if time.time() - st['t0'] > 2000:
            L('timeout in phase', ph); save(); bpy.ops.wm.quit_blender(); return None
        if ph == 'setup':
            if AI.JOB['running']:
                return 2.0
            S['setup_error'] = AI.JOB['error']; S['setup_s'] = round(time.time() - st['t0'], 1)
            L('setup done', AI.JOB['error'][:200], ui.ai_ready())
            st['phase'] = 'open'
            bpy.app.handlers.load_post.append(on_load)
            bpy.ops.wm.open_mainfile(filepath=BLEND)
            return None
        if ph == 'loaded':
            sc = bpy.context.scene
            ob = bpy.data.objects['红人骨骼控制器']
            for o in bpy.context.selected_objects:
                o.select_set(False)
            bpy.context.view_layer.objects.active = ob; ob.select_set(True)
            win, ar = view3d()
            rg = [r for r in ar.regions if r.type == 'WINDOW'][0]
            with bpy.context.temp_override(window=win, area=ar, region=rg):
                r = bpy.ops.photopose.open('EXEC_DEFAULT', filepath=PHOTO)
            L('open', r, sc.photo_pose.status)
            st['phase'] = 'detect'; st['t1'] = time.time()
            return 1.0
        if ph == 'detect':
            sc = bpy.context.scene
            if ui._key(sc.photo_pose) not in ui.STATE['det']:
                if ui.STATE['det_error']:
                    L('det error', ui.STATE['det_error'])
                    st['phase'] = 'apply'
                return 1.0
            S['detect_s'] = round(time.time() - st['t1'], 1)
            st['phase'] = 'apply'; return 0.5
        if ph == 'apply':
            sc = bpy.context.scene
            win, ar = view3d()
            rg = [r for r in ar.regions if r.type == 'WINDOW'][0]
            with bpy.context.temp_override(window=win, area=ar, region=rg):
                r = bpy.ops.photopose.apply('EXEC_DEFAULT')
                bpy.ops.photopose.map_edit('EXEC_DEFAULT')
            S['apply'] = list(r); S['status_immediate'] = sc.photo_pose.status
            L('apply', r, sc.photo_pose.status)
            # v0.4：界面不卡——应用在后台线程里算；这期间每 20 毫秒的定时器还能不能按时跑（最大间隔 = 界面最长卡顿）
            st['ticks'] = [time.time()]; st['t_apply'] = time.time()

            def _tick():
                st['ticks'].append(time.time())
                return 0.02 if st.get('ticking', True) else None
            bpy.app.timers.register(_tick, first_interval=0.02)
            st['phase'] = 'wait_apply'; return 0.05
        if ph == 'wait_apply':
            if ui.STATE.get('ajob') is not None and time.time() - st['t_apply'] < 120:
                return 0.05
            sc = bpy.context.scene
            tk = st['ticks']
            S['async_apply_s'] = round(time.time() - st['t_apply'], 2)
            S['ui_max_gap_s'] = round(max(b - a for a, b in zip(tk, tk[1:])) if len(tk) > 1 else -1, 3)
            S['status'] = sc.photo_pose.status; S['status2'] = sc.photo_pose.status2
            L('async apply', S['async_apply_s'], 'max ui gap', S['ui_max_gap_s'], sc.photo_pose.status)
            # 模拟拖滑块：0.3 秒里连改 6 次，只该算最后一次
            st['drag_t'] = time.time(); st['ticks'] = [time.time()]; st['drag_i'] = 0
            st['phase'] = 'drag'; return 0.05
        if ph == 'drag':
            sc = bpy.context.scene
            if st['drag_i'] < 6:
                sc.photo_pose.arm_bend_l = 0.1 * (st['drag_i'] + 1); st['drag_i'] += 1
                return 0.05
            if (ui.STATE.get('ajob') is not None or ui.STATE.get('reapply_due')) and time.time() - st['drag_t'] < 120:
                return 0.05
            tk = st['ticks']
            S['drag_total_s'] = round(time.time() - st['drag_t'], 2)
            S['drag_ui_max_gap_s'] = round(max(b - a for a, b in zip(tk, tk[1:])) if len(tk) > 1 else -1, 3)
            st['ticking'] = False
            sc.photo_pose.arm_bend_l = 0.0
            L('drag', S['drag_total_s'], 'max ui gap', S['drag_ui_max_gap_s'])
            st['phase'] = 'apply2'; return 3.0
        if ph == 'apply2':
            sc = bpy.context.scene
            win, ar = view3d()
            rg = [r for r in ar.regions if r.type == 'WINDOW'][0]
            sc.photo_pose.view_mode = 'SKEL'
            sp = ar.spaces.active
            sp.show_region_ui = True
            try:
                sp.shading.type = 'SOLID'; sp.shading.color_type = 'MATERIAL'
            except Exception:
                pass
            for r_ in ar.regions:
                if r_.type == 'UI':
                    try:
                        r_.active_panel_category = '照片摆姿'
                    except Exception as ex:
                        L('category', ex)
            # 只看红人：选中它的身体，正视图框住
            mesh = bpy.data.objects.get('红人身体模块')
            for o in bpy.context.selected_objects:
                o.select_set(False)
            if mesh:
                mesh.select_set(True); bpy.context.view_layer.objects.active = mesh
            with bpy.context.temp_override(window=win, area=ar, region=rg):
                bpy.ops.view3d.view_axis(type='FRONT')
                bpy.ops.view3d.view_selected()
            sp.region_3d.view_perspective = 'ORTHO'
            # 选回骨架（面板显示“自动：红人骨骼控制器”）
            ob = bpy.data.objects['红人骨骼控制器']
            if mesh:
                mesh.select_set(False)
            ob.select_set(True); bpy.context.view_layer.objects.active = ob
            st['phase'] = 'tab'; return 2.0
        if ph == 'tab':
            # 5.x 里不能用脚本切换侧边栏标签：在 Windows 上真的用鼠标点一下“照片摆姿”标签
            win, ar = view3d()
            uir = [r for r in ar.regions if r.type == 'UI'][0]
            x = uir.x + uir.width - 13
            y_top = 320
            S['tab_click_client'] = (x, y_top, win.width, win.height)
            if sys.platform == 'win32':
                import ctypes
                from ctypes import wintypes
                u = ctypes.windll.user32
                hwnd = u.GetForegroundWindow()
                pt = wintypes.POINT(int(x), int(y_top))
                u.ClientToScreen(hwnd, ctypes.byref(pt))
                u.SetCursorPos(pt.x, pt.y)
                u.mouse_event(0x0002, 0, 0, 0, 0); time.sleep(0.05); u.mouse_event(0x0004, 0, 0, 0, 0)
                S['tab_click_screen'] = (pt.x, pt.y)
            st['phase'] = 'shot'; return 2.0
        if ph == 'shot':
            win, ar = view3d()
            for w in bpy.context.window_manager.windows:
                for a_ in w.screen.areas:
                    a_.tag_redraw()
            p = os.path.join(OUT, 'ui_panel_windows.png')
            with bpy.context.temp_override(window=win):
                bpy.ops.screen.screenshot(filepath=p)
            S['shot'] = p; S['shot_exists'] = os.path.exists(p)
            st['phase'] = 'shot2'; return 1.0
        if ph == 'shot2':
            # 换个角度再截一张（3/4 视角）
            from mathutils import Matrix
            import math
            win, ar = view3d()
            r3 = ar.spaces.active.region_3d
            r3.view_perspective = 'PERSP'
            r3.view_rotation = (Matrix.Rotation(math.radians(-35), 3, 'Z') @ Matrix.Rotation(math.radians(80), 3, 'X')).to_quaternion()
            ar.tag_redraw()
            st['phase'] = 'shot3'; return 1.5
        if ph == 'shot3':
            win, ar = view3d()
            p = os.path.join(OUT, 'ui_panel_windows_34.png')
            with bpy.context.temp_override(window=win):
                bpy.ops.screen.screenshot(filepath=p)
            st['phase'] = 'shot4'; return 1.0
        if ph == 'shot4':
            # v0.3：侧面看（手在身前还是身后一眼能看出来），面板往下滚，露出“前后翻转”按钮和状态
            win, ar = view3d()
            rg = [r for r in ar.regions if r.type == 'WINDOW'][0]
            uir = [r for r in ar.regions if r.type == 'UI'][0]
            ar.spaces.active.region_3d.view_perspective = 'ORTHO'
            with bpy.context.temp_override(window=win, area=ar, region=rg):
                bpy.ops.view3d.view_axis(type='RIGHT')
            try:
                with bpy.context.temp_override(window=win, area=ar, region=uir):
                    for _ in range(6):
                        bpy.ops.view2d.scroll_down(deltax=0, deltay=200)
            except Exception as ex:
                L('scroll', ex)
            if sys.platform == 'win32':
                # 脚本滚动在后台计时器里不生效：真的把鼠标放到侧边栏上滚滚轮
                try:
                    import ctypes
                    from ctypes import wintypes
                    u = ctypes.windll.user32
                    hwnd = u.GetForegroundWindow()
                    pt = wintypes.POINT(int(uir.x + uir.width // 2), int(win.height - (uir.y + uir.height // 2)))
                    u.ClientToScreen(hwnd, ctypes.byref(pt))
                    u.SetCursorPos(pt.x, pt.y)
                    for _ in range(12):
                        u.mouse_event(0x0800, 0, 0, ctypes.c_ulong(-120 & 0xFFFFFFFF).value, 0); time.sleep(0.05)
                    S['wheel_at'] = (pt.x, pt.y)
                except Exception as ex:
                    L('wheel', ex)
            ar.tag_redraw()
            st['phase'] = 'shot5'; return 2.0
        if ph == 'shot5':
            win, ar = view3d()
            p = os.path.join(OUT, 'ui_panel_windows_side_flip.png')
            S['status2'] = bpy.context.scene.photo_pose.status2
            with bpy.context.temp_override(window=win):
                bpy.ops.screen.screenshot(filepath=p)
            st['phase'] = 'flip'; return 1.0
        if ph == 'flip':
            # 点一下“左手”翻转按钮（演示：按钮变成按下状态、多出“全部恢复自动”、状态栏写“手动翻转：左手”）
            win, ar = view3d()
            t0 = time.time()
            with bpy.context.temp_override(window=win, area=ar):
                r = bpy.ops.photopose.flip(limb='arm_l')
            S['flip'] = [str(r), round(time.time() - t0, 2), bpy.context.scene.photo_pose.status, bpy.context.scene.photo_pose.status2]
            ar.tag_redraw()
            st['phase'] = 'flipshot'; return 2.0
        if ph == 'flipshot':
            win, ar = view3d()
            p = os.path.join(OUT, 'ui_panel_windows_flipped.png')
            with bpy.context.temp_override(window=win):
                bpy.ops.screen.screenshot(filepath=p)
            t0 = time.time()
            with bpy.context.temp_override(window=win, area=ar):
                bpy.ops.photopose.flip_reset()
            S['flip_reset'] = [round(time.time() - t0, 2), bpy.context.scene.photo_pose.status2]
            save(); bpy.ops.wm.quit_blender(); return None
    except Exception:
        fail()
    return None


@bpy.app.handlers.persistent
def on_load(_):
    if st['phase'] == 'open':
        st['phase'] = 'loaded'
        bpy.app.timers.register(step, first_interval=3.0)


def boot():
    try:
        if hasattr(bpy.ops, 'extensions') and hasattr(bpy.ops.extensions, 'package_install_files'):
            bpy.ops.extensions.package_install_files(filepath=ZIP, repo='user_default', enable_on_install=True)
        else:
            bpy.ops.preferences.addon_install(filepath=ZIP, overwrite=True); bpy.ops.preferences.addon_enable(module='photo_pose')
        ui, AI = mods()
        bpy.ops.photopose.setup()          # 就是面板上的“准备 AI”按钮
        st['phase'] = 'setup'
        bpy.app.timers.register(step, first_interval=2.0)
    except Exception:
        fail()
    return None


bpy.app.timers.register(boot, first_interval=3.0)
