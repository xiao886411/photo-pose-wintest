# -*- coding: utf-8 -*-
"""GUI：打开烘焙好的 .blend，上面动作编辑器（红人骨架，每根骨骼一行），下面时间轴，范围 1–89，截图；再换成曲线编辑器截一张。
blender --factory-startup <baked.blend> --python tl_shot.py -- <out_dir> <f0> <f1>"""
import bpy, os, sys, json, traceback
a = sys.argv[sys.argv.index('--') + 1:]
OUT, F0, F1, BLEND = a[0], int(a[1]), int(a[2]), a[3]
S = {'log': []}
st = {'n': 0}
def save():
    json.dump(S, open(os.path.join(OUT, 'shot_summary.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=str)
def ov(win, ar):
    rg = [r for r in ar.regions if r.type == 'WINDOW'][0]
    return bpy.context.temp_override(window=win, screen=win.screen, area=ar, region=rg)
def step():
    try:
        st['n'] += 1
        if st['n'] == 2 and 'big' not in st:
            st['n'] = 101
        win = bpy.context.window_manager.windows[0]
        sc = bpy.context.scene
        ob = bpy.data.objects['红人骨骼控制器']
        if st['n'] == 1:
            for o in bpy.context.view_layer.objects:
                o.select_set(False)
            try:
                ob.hide_viewport = False; ob.hide_set(False)
            except Exception as e: S['log'].append('unhide ' + str(e))
            bpy.context.view_layer.objects.active = ob; ob.select_set(True)
            S['sel'] = [ob.select_get(), ob.visible_get(), bpy.context.view_layer.objects.active.name, ob.animation_data.action.name, str(getattr(ob.animation_data, 'action_slot', None))]
            if bpy.context.mode != 'OBJECT':
                bpy.ops.object.mode_set(mode='OBJECT')
            sc.frame_start, sc.frame_end = F0, F1
            sc.use_preview_range = False
            sc.frame_set(F0)
            act = ob.animation_data.action
            n = 0
            for ly in getattr(act, 'layers', []):
                for s_ in ly.strips:
                    for cb in s_.channelbags:
                        for g in cb.groups:
                            g.show_expanded = False; g.show_expanded_graph = False; n += 1
            try:
                for g in act.groups:
                    g.show_expanded = False; n += 1
            except Exception:
                pass
            S['groups_collapsed'] = n
            bpy.context.preferences.view.ui_scale = 0.75
            ars = sorted(win.screen.areas, key=lambda x: -x.width * x.height)
            with ov(win, ars[0]):
                bpy.ops.screen.screen_full_area()
            return 1.0
        if st['n'] == 101:
            win = bpy.context.window_manager.windows[0]
            big = sorted(win.screen.areas, key=lambda x: -x.width * x.height)[0]
            S['areas_before'] = [(x.type, x.width, x.height) for x in win.screen.areas]
            # 其它区域全部合并掉不了，就把最大的区域切成上 78% / 下 22%
            st['before'] = {x.as_pointer() for x in win.screen.areas}; st['big'] = big.as_pointer()
            with ov(win, big):
                bpy.ops.screen.area_split(direction='HORIZONTAL', factor=0.16)
            st['n'] = 1
            return 1.0
        if st['n'] == 2:
            new = [x for x in win.screen.areas if x.as_pointer() not in st['before']]
            old = [x for x in win.screen.areas if x.as_pointer() == st['big']]
            S['split'] = [len(new), len(old)]
            top, bot = (old[0], new[0]) if (new and old) else sorted(win.screen.areas, key=lambda x: -x.width * x.height)[:2]
            if top.height < bot.height:
                top, bot = bot, top
            top.type = 'DOPESHEET_EDITOR'; top.spaces[0].ui_mode = 'ACTION'
            try:
                bot.ui_type = 'TIMELINE'
            except Exception:
                bot.type = 'DOPESHEET_EDITOR'; bot.spaces[0].ui_mode = 'TIMELINE'
            S['bot_type'] = [bot.type, bot.ui_type]
            sp = top.spaces[0]
            try: sp.action = ob.animation_data.action
            except Exception: pass
            sp.dopesheet.show_only_selected = False; sp.dopesheet.show_hidden = True
            try: sp.dopesheet.show_expanded_summary = True
            except Exception as e: S['log'].append('summary ' + str(e))
            try: sp.show_region_ui = False
            except Exception: pass
            st['top'], st['bot'] = top, bot
            S['areas'] = [(x.type, x.x, x.y, x.width, x.height) for x in win.screen.areas]
            return 1.0
        top, bot = st['top'], st['bot']
        if st['n'] == 3:
            for ar in (top, bot):
                with ov(win, ar):
                    bpy.ops.anim.scene_range_frame()
            with ov(win, top):
                bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=2)
            return 1.5
        if st['n'] == 4:
            p = os.path.join(OUT, 'dopesheet.png')
            with ov(win, top):
                bpy.ops.screen.screenshot(filepath=p)
            S['dopesheet'] = [top.x, top.y, top.width, top.height, bot.x, bot.y, bot.width, bot.height, win.width, win.height]
            save()
            top.ui_type = 'FCURVES'
            try: top.spaces[0].dopesheet.show_only_selected = False; top.spaces[0].dopesheet.show_hidden = True
            except Exception: pass
            try: top.spaces[0].show_region_ui = False
            except Exception: pass
            return 1.0
        if st['n'] == 5:
            for o in ob.pose.bones:
                pass
            with ov(win, top):
                try: bpy.ops.graph.select_all(action='SELECT')
                except Exception: pass
                bpy.ops.anim.scene_range_frame()
                try: bpy.ops.graph.view_all()
                except Exception: pass
                bpy.ops.anim.scene_range_frame()
                bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=2)
            return 1.5
        if st['n'] == 6:
            with ov(win, top):
                bpy.ops.screen.screenshot(filepath=os.path.join(OUT, 'graph.png'))
            S['ok'] = True; save()
            bpy.ops.wm.quit_blender(); return None
    except Exception:
        S['error'] = traceback.format_exc(); save(); bpy.ops.wm.quit_blender(); return None
@bpy.app.handlers.persistent
def on_load(_):
    bpy.app.timers.register(step, first_interval=4.0)
def boot():
    bpy.app.handlers.load_post.append(on_load)
    bpy.ops.wm.open_mainfile(filepath=BLEND)
    return None
bpy.app.timers.register(boot, first_interval=4.0)
