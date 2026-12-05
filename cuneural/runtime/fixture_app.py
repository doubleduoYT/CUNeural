"""SYNTHETIC X11 test fixture. NOT a game, NOT Casualties: Unknown.

A tiny window used to test the real-window pipeline (Xvfb, discovery,
capture, XTEST input, reset, cleanup) end-to-end without any game files.
Holding a/d (or Left/Right) moves a block horizontally; w/space/Up makes it
jump; the HUD bar on top shows how long the current key has been held. The
background scrolls with high-contrast stripes and numbered-height pillars
every 300 px, so movement is observable in captured frames.

Run: python -m cuneural.runtime.fixture_app [--title T] [--size WxH]
"""

from __future__ import annotations

import argparse
import select
import time

from Xlib import X, XK, display as xdisplay

TITLE = "CUNeural Synthetic Fixture"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", default=TITLE)
    ap.add_argument("--size", default="320x240")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--exit-after", type=float, default=0.0, help="seconds; 0 = run until killed")
    a = ap.parse_args(argv)
    W, H = (int(v) for v in a.size.split("x"))

    d = xdisplay.Display()
    s = d.screen()
    win = s.root.create_window(0, 0, W, H, 0, s.root_depth, X.InputOutput, X.CopyFromParent,
                               background_pixel=s.black_pixel,
                               event_mask=X.ExposureMask | X.KeyPressMask | X.KeyReleaseMask
                               | X.StructureNotifyMask | X.FocusChangeMask)
    win.set_wm_name(a.title)
    win.change_property(d.intern_atom("_NET_WM_NAME"), d.intern_atom("UTF8_STRING"), 8,
                        a.title.encode())
    import os
    win.change_property(d.intern_atom("_NET_WM_PID"), d.intern_atom("CARDINAL"), 32, [os.getpid()])
    win.map()
    cmap = s.default_colormap

    def color(r, g, b):
        return cmap.alloc_color(r * 257, g * 257, b * 257).pixel

    bg = [win.create_gc(foreground=color(20, 30, 50)), win.create_gc(foreground=color(120, 130, 150))]
    pillar = win.create_gc(foreground=color(230, 200, 40))
    player = win.create_gc(foreground=color(250, 250, 250))
    hud = win.create_gc(foreground=color(80, 220, 80))
    ground = win.create_gc(foreground=color(120, 90, 60))

    keysyms = {XK.XK_a: "left", XK.XK_Left: "left", XK.XK_d: "right", XK.XK_Right: "right",
               XK.XK_w: "jump", XK.XK_space: "jump", XK.XK_Up: "jump"}
    held: dict[str, float] = {}
    world_x, y, vy = 0.0, 0.0, 0.0
    floor = H - 40
    dt = 1.0 / a.fps
    t_end = time.monotonic() + a.exit_after if a.exit_after > 0 else None
    fd = d.fileno()
    while True:
        while d.pending_events():
            ev = d.next_event()
            if ev.type in (X.KeyPress, X.KeyRelease):
                sym = d.keycode_to_keysym(ev.detail, 0)
                name = keysyms.get(sym)
                if name:
                    if ev.type == X.KeyPress:
                        held.setdefault(name, time.monotonic())
                    else:
                        held.pop(name, None)
            elif ev.type == X.DestroyNotify:
                return 0
        if "left" in held:
            world_x -= 120 * dt
        if "right" in held:
            world_x += 120 * dt
        if "jump" in held and y == 0.0:
            vy = 260.0
        vy -= 600 * dt
        y = max(0.0, y + vy * dt)
        if y == 0.0:
            vy = 0.0
        # background stripes scroll with world_x
        stripe = 40
        off = int(world_x) % (2 * stripe)
        for i in range(-2, W // stripe + 3):
            win.fill_rectangle(bg[i % 2], i * stripe - off, 10, stripe, floor - 10)
        # landmarks: a pillar every 300 world px, height depends on which one
        for k in range(int((world_x - W) // 300), int((world_x + W) // 300) + 2):
            px = int(k * 300 - world_x + W // 2)
            ph = 30 + (k % 4) * 30
            win.fill_rectangle(pillar, px - 10, floor - ph, 20, ph)
        win.fill_rectangle(ground, 0, floor, W, H - floor)
        win.fill_rectangle(player, W // 2 - 8, int(floor - 24 - y), 16, 24)
        longest = max((time.monotonic() - t for t in held.values()), default=0.0)
        win.fill_rectangle(bg[0], 0, 0, W, 10)
        win.fill_rectangle(hud, 0, 2, int(min(1.0, longest / 2.0) * W), 6)
        d.flush()
        if t_end and time.monotonic() > t_end:
            return 0
        select.select([fd], [], [], dt)


if __name__ == "__main__":
    raise SystemExit(main())
