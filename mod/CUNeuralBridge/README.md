# CUNeuralBridge (BepInEx 5 plugin)

A minimal, original BepInEx 5 plugin that turns the *runner-local copy* of
Casualties: Unknown into an RL-friendly environment. It contains no game code
and no decompiled code. The game files are never modified in place and never
committed: the `real-game` workflow unpacks BepInEx into the temporary game
directory on the runner and compiles this file against that copy's own
`Managed/*.dll`.

## What v0.1 does

- Sets `Application.runInBackground = true`, so the Unity loop keeps running
  without OS focus. Under Xvfb/Wine the content-warning screen ignored every
  XTEST input, even with openbox reporting the game as the active window
  (runs 47541859101 and 47551617696).
- Serves JSON lines on `127.0.0.1:$CUNEURAL_BRIDGE_PORT` (default 47800):
  - `ping` returns the frame counter (`Time.frameCount`), time, timeScale,
    focus, runInBackground and the scene name.
  - `state` adds the primitive, enum, string and Vector fields of each live
    instance of the watched types, read by reflection. Set the watched types
    with `CUNEURAL_WATCH`; the default is `Body,Limb,PlayerCamera,PreRunScript`,
    names taken from the metadata recon.
  - `types` lists the MonoBehaviour types present in the scene.
- Commands are answered on the Unity main thread. If the loop is stalled, the
  reply after 5 s is `{"ok":false,"error":"main thread did not answer within 5s"}`.
  That is itself the diagnostic.

## What it does not do yet

- It does not change gameplay, skip menus, or reset runs.
- It sends no reward or death signal.

Those features come only after `state` shows which fields are reliable on
real captures. Until then, every reward signal stays unverified, and the
Python side (`cuneural/runtime/bridge.py`) fails closed on any bridge error.

## Building locally

You need your own copy of the game. Point `GAME` at it and run:

    mcs -target:library -r:$GAME/CasualtiesUnknown_Data/Managed/UnityEngine.dll \
        -r:$GAME/CasualtiesUnknown_Data/Managed/UnityEngine.CoreModule.dll \
        -r:$GAME/CasualtiesUnknown_Data/Managed/netstandard.dll \
        -r:$GAME/BepInEx/core/BepInEx.dll -out:CUNeuralBridge.dll Plugin.cs

Under Wine, launch with `WINEDLLOVERRIDES="winhttp=n,b"` so the doorstop loads.
