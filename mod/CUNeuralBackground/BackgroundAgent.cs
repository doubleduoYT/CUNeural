// Experimental local-only virtual input. No OS input or game-method commands.
// Original implementation; game calls to UnityEngine.Input are redirected
// only inside the research game's managed assembly. Other applications are untouched.
using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Reflection.Emit;
using BepInEx;
using HarmonyLib;
using UnityEngine;

namespace CUNeural.Background
{
    [BepInPlugin("org.cuneural.background", "CUNeural Background Experimental", "0.1.0")]
    public class BackgroundAgent : BaseUnityPlugin
    {
        static bool armed;
        static int startFrame, endFrame = -1, key, mouse, oldKey, oldMouse;
        static int jump, ui, oldJump, oldUi, jumpReads, uiReads;
        static int mouseReleaseFrame = -1, uiReleaseFrame = -1;
        static bool worldAim;
        static bool drag;
        static Vector3 dragDestination;
        static double startedAt;
        static Vector3 targetWorld;
        Type bodyType;
        static double expires, idleUntil;
        static Vector3 cursor;
        static int keyReads, mouseReads, cursorReads, axisReads, focusReads;
        static int activeFrames, lastActiveFrame = -1;
        static bool virtualFocus;
        static int patched, failed;
        string directory;
        int sequence, pending;
        bool busy;
        Harmony harmony;
        static double Now { get { return (double)Stopwatch.GetTimestamp() / Stopwatch.Frequency; } }
        static bool Active { get { return armed && Time.frameCount >= startFrame && Now < expires; } }

        void Awake()
        {
            directory = Environment.GetEnvironmentVariable("CUNEURAL_BG_DIR");
            if (String.IsNullOrEmpty(directory) || !Directory.Exists(directory)) { enabled = false; return; }
            Application.runInBackground = true;
            virtualFocus = Environment.GetEnvironmentVariable("CUNEURAL_BG_VIRTUAL_FOCUS") == "1";
            harmony = new Harmony("org.cuneural.background");
            var transpiler = new HarmonyMethod(typeof(BackgroundAgent).GetMethod("Redirect", BindingFlags.Static | BindingFlags.NonPublic));
            foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
            {
                if (asm.GetName().Name != "Assembly-CSharp" && asm.GetName().Name != "UnityEngine.UI") continue;
                Type[] types;
                try { types = asm.GetTypes(); } catch (ReflectionTypeLoadException e) { types = e.Types; }
                foreach (var t in types)
                {
                    if (t == null || t.ContainsGenericParameters) continue;
                    if (t.Name == "Body") bodyType = t;
                    foreach (var m in t.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly))
                    {
                        if (m.IsAbstract || m.ContainsGenericParameters) continue;
                        try
                        {
                            if (!CallsInput(m)) continue;
                            harmony.Patch(m, transpiler: transpiler);
                            patched++;
                        }
                        catch { failed++; }
                    }
                }
            }
            Write("ready.json", "{\"patched\":" + patched + ",\"failed\":" + failed + ",\"protocol\":3}");
            Logger.LogInfo("Background virtual-input candidates patched=" + patched + ", failed=" + failed);
        }

        // Identify only methods whose IL contains a direct call to a supported
        // Unity input API. Parse operand widths rather than scanning arbitrary bytes.
        static readonly Dictionary<short, OpCode> Opcodes = BuildOpcodes();
        static Dictionary<short, OpCode> BuildOpcodes()
        {
            var result = new Dictionary<short, OpCode>();
            foreach (var f in typeof(OpCodes).GetFields(BindingFlags.Public | BindingFlags.Static))
                if (f.FieldType == typeof(OpCode)) { var op = (OpCode)f.GetValue(null); result[op.Value] = op; }
            return result;
        }

        static bool CallsInput(MethodInfo method)
        {
            var body = method.GetMethodBody();
            if (body == null) return false;
            var il = body.GetILAsByteArray();
            for (int i = 0; i < il.Length;)
            {
                short value = il[i++];
                if (value == 0xfe) value = unchecked((short)(0xfe00 | il[i++]));
                OpCode op;
                if (!Opcodes.TryGetValue(value, out op)) return false;
                int n;
                switch (op.OperandType)
                {
                    case OperandType.InlineNone: n = 0; break;
                    case OperandType.ShortInlineBrTarget: case OperandType.ShortInlineI: case OperandType.ShortInlineVar: n = 1; break;
                    case OperandType.InlineVar: n = 2; break;
                    case OperandType.InlineI8: case OperandType.InlineR: n = 8; break;
                    case OperandType.InlineSwitch:
                        if (i + 4 > il.Length) return false;
                        int count = BitConverter.ToInt32(il, i);
                        if (count < 0 || count > (il.Length - i - 4) / 4) return false;
                        n = 4 + count * 4; break;
                    default: n = 4; break;
                }
                if (i + n > il.Length) return false;
                if ((op == OpCodes.Call || op == OpCodes.Callvirt) && n == 4)
                {
                    try
                    {
                        var called = method.Module.ResolveMethod(BitConverter.ToInt32(il, i));
                        if (Replacement(called) != null) return true;
                    }
                    catch { }
                }
                i += n;
            }
            return false;
        }

        static MethodInfo Replacement(MethodBase original)
        {
            if (original == null || original.DeclaringType != typeof(Input) || !original.IsStatic) return null;
            var ps = original.GetParameters();
            string name = null;
            if (original.Name == "get_mousePosition" && ps.Length == 0) name = "Position";
            else if (original.Name == "get_mousePresent" && ps.Length == 0) name = "MousePresent";
            else if (ps.Length == 1 && ps[0].ParameterType == typeof(KeyCode))
            {
                if (original.Name == "GetKey") name = "Key";
                if (original.Name == "GetKeyDown") name = "KeyDown";
                if (original.Name == "GetKeyUp") name = "KeyUp";
            }
            else if (ps.Length == 1 && ps[0].ParameterType == typeof(string))
            {
                if (original.Name == "GetKey") name = "Key";
                if (original.Name == "GetKeyDown") name = "KeyDown";
                if (original.Name == "GetKeyUp") name = "KeyUp";
                if (original.Name == "GetAxis") name = "Axis";
                if (original.Name == "GetAxisRaw") name = "AxisRaw";
                if (original.Name == "GetButton") name = "Button";
                if (original.Name == "GetButtonDown") name = "ButtonDown";
                if (original.Name == "GetButtonUp") name = "ButtonUp";
            }
            else if (ps.Length == 1 && ps[0].ParameterType == typeof(int))
            {
                if (original.Name == "GetMouseButton") name = "Mouse";
                if (original.Name == "GetMouseButtonDown") name = "MouseDown";
                if (original.Name == "GetMouseButtonUp") name = "MouseUp";
            }
            if (name == null) return null;
            var signature = new Type[ps.Length];
            for (int i = 0; i < ps.Length; i++) signature[i] = ps[i].ParameterType;
            return typeof(BackgroundAgent).GetMethod(name, BindingFlags.Public | BindingFlags.Static, null, signature, null);
        }

        static IEnumerable<CodeInstruction> Redirect(IEnumerable<CodeInstruction> instructions)
        {
            foreach (var i in instructions)
            {
                if (i.opcode == OpCodes.Call || i.opcode == OpCodes.Callvirt)
                {
                    var called = i.operand as MethodBase;
                    var replacement = Replacement(called);
                    // Only methods already selected for their direct Input calls are transpiled.
                    // This does not change OS focus or bridge focus measurements.
                    if (replacement == null && virtualFocus && called != null && called.DeclaringType == typeof(Application) && called.Name == "get_isFocused" && called.GetParameters().Length == 0)
                        replacement = typeof(BackgroundAgent).GetMethod("InputFocus", BindingFlags.Public | BindingFlags.Static);
                    if (replacement != null) { i.opcode = OpCodes.Call; i.operand = replacement; }
                }
                yield return i;
            }
        }

        static int Code(KeyCode k)
        {
            switch (k) { case KeyCode.A: return 1; case KeyCode.D: return 2; case KeyCode.Space: return 3;
                case KeyCode.Tab: return 4; case KeyCode.R: return 5; case KeyCode.C: return 6; case KeyCode.W: return 7; case KeyCode.S: return 8; case KeyCode.X: return 9; case KeyCode.Q: return 10; case KeyCode.T: return 11; case KeyCode.F: return 12; case KeyCode.LeftControl: case KeyCode.RightControl: return 13; case KeyCode.LeftShift: case KeyCode.RightShift: return 14; case KeyCode.Mouse0: return 100; case KeyCode.Mouse1: return 101; default: return -1; }
        }
        static int Code(string k)
        {
            switch ((k ?? "").ToLowerInvariant()) { case "a": return 1; case "d": return 2; case "space": return 3;
                case "tab": return 4; case "r": return 5; case "c": return 6; case "w": return 7; case "s": return 8; case "x": return 9; case "q": return 10; case "t": return 11; case "f": return 12; case "left ctrl": case "right ctrl": return 13; case "left shift": case "right shift": return 14; case "mouse0": case "mouse 0": return 100; case "mouse1": case "mouse 1": return 101; default: return -1; }
        }
        static bool Matches(int k)
        {
            return k > 0 && (k == key || (k == 3 && jump == 1) ||
                (k == ui && (ui == 7 || ui == 8 || ui == 9 || ui == 13 || ui == 14 || Time.frameCount == startFrame)));
        }
        static bool CountKey(int k)
        {
            if (k == 3) jumpReads++; else if (k >= 4) uiReads++; else keyReads++;
            return true;
        }
        static bool Held(int k) { return Active && Matches(k) && CountKey(k); }
        static bool Edge(int k) { return Active && Time.frameCount == startFrame && Matches(k) && CountKey(k); }
        static bool Released(int k)
        {
            return k > 0 && ((Time.frameCount == endFrame && (k == oldKey || (k == 3 && oldJump == 1))) ||
                (Time.frameCount == uiReleaseFrame && k == oldUi));
        }
        public static bool Key(KeyCode k) { return armed ? (Code(k) >= 100 ? Mouse(Code(k)-100) : Held(Code(k))) : Input.GetKey(k); }
        public static bool Key(string k) { return armed ? (Code(k) >= 100 ? Mouse(Code(k)-100) : Held(Code(k))) : Input.GetKey(k); }
        public static bool KeyDown(KeyCode k) { return armed ? (Code(k) >= 100 ? MouseDown(Code(k)-100) : Edge(Code(k))) : Input.GetKeyDown(k); }
        public static bool KeyDown(string k) { return armed ? (Code(k) >= 100 ? MouseDown(Code(k)-100) : Edge(Code(k))) : Input.GetKeyDown(k); }
        public static bool KeyUp(KeyCode k) { return armed ? (Code(k) >= 100 ? MouseUp(Code(k)-100) : Released(Code(k))) : Input.GetKeyUp(k); }
        public static bool KeyUp(string k) { return armed ? (Code(k) >= 100 ? MouseUp(Code(k)-100) : Released(Code(k))) : Input.GetKeyUp(k); }
        // Protocol mouse: 1=left hold (legacy), 2=left click, 3=right hold, 4=right click.
        static bool ButtonMatches(int b, int mode) { return (b == 0 && (mode == 1 || mode == 2)) || (b == 1 && (mode == 3 || mode == 4)); }
        static bool IsClick(int mode) { return mode == 2 || mode == 4; }
        public static bool Mouse(int b)
        {
            if (!armed) return Input.GetMouseButton(b);
            if (Active && ButtonMatches(b, mouse) && (!IsClick(mouse) || Time.frameCount == startFrame)) { mouseReads++; return true; }
            return false;
        }
        public static bool MouseDown(int b)
        {
            if (!armed) return Input.GetMouseButtonDown(b);
            if (Active && ButtonMatches(b, mouse) && Time.frameCount == startFrame) { mouseReads++; return true; }
            return false;
        }
        public static bool MouseUp(int b)
        {
            if (!armed) return Input.GetMouseButtonUp(b);
            return (IsClick(mouse) && ButtonMatches(b, mouse) && Time.frameCount == mouseReleaseFrame) ||
                (!IsClick(oldMouse) && ButtonMatches(b, oldMouse) && Time.frameCount == endFrame);
        }
        static int NamedButton(string name) { return name == "Fire1" ? 0 : name == "Fire2" ? 1 : -1; }
        public static bool Button(string name) { return armed ? Mouse(NamedButton(name)) : Input.GetButton(name); }
        public static bool ButtonDown(string name) { return armed ? MouseDown(NamedButton(name)) : Input.GetButtonDown(name); }
        public static bool ButtonUp(string name) { return armed ? MouseUp(NamedButton(name)) : Input.GetButtonUp(name); }
        public static bool InputFocus() { if (armed && virtualFocus) { focusReads++; return true; } return Application.isFocused; }
        static float Horizontal(string axis)
        {
            if (!String.Equals(axis, "Horizontal", StringComparison.OrdinalIgnoreCase)) return 0f;
            if (!Active) return 0f;
            axisReads++;
            return key == 1 ? -1f : key == 2 ? 1f : 0f;
        }
        public static float Axis(string axis) { return armed ? Horizontal(axis) : Input.GetAxis(axis); }
        public static float AxisRaw(string axis) { return armed ? Horizontal(axis) : Input.GetAxisRaw(axis); }
        public static bool MousePresent() { return armed || Input.mousePresent; }
        public static Vector3 Position()
        {
            if (!armed) return Input.mousePosition;
            cursorReads++;
            if (drag) return Vector3.Lerp(cursor, dragDestination, Mathf.Clamp01((float)((Now-startedAt)/Math.Max(.05, expires-startedAt)*1.5)));
            if (worldAim && Camera.main != null)
            {
                Vector3 point = Camera.main.WorldToScreenPoint(targetWorld);
                return new Vector3(Mathf.Clamp(point.x, 0f, Screen.width - 1f),
                    Mathf.Clamp(point.y, 0f, Screen.height - 1f), 0f);
            }
            return cursor;
        }

        void Write(string name, string data)
        {
            var dest = Path.Combine(directory, name);
            var tmp = dest + ".tmp";
            File.WriteAllText(tmp, data);
            if (File.Exists(dest)) File.Delete(dest);
            File.Move(tmp, dest);
        }

        void Update()
        {
            if (Active && Time.frameCount != lastActiveFrame)
            {
                activeFrames++;
                lastActiveFrame = Time.frameCount;
            }
            if (armed && Now >= idleUntil && !busy) { armed = false; key = mouse = jump = ui = 0; }
            if (busy && pending != 0 && Now >= expires)
            {
                oldKey = key; oldMouse = mouse; oldJump = jump;
                if (ui == 7 || ui == 8 || ui == 9 || ui == 13 || ui == 14) uiReleaseFrame = Time.frameCount + 1;
                key = mouse = jump = ui = 0; endFrame = Time.frameCount + 1;
                int seq = pending; pending = 0;
                StartCoroutine(Capture(seq, true));
            }
            var file = Path.Combine(directory, "command.txt");
            if (!File.Exists(file)) return;
            string line;
            try { line = File.ReadAllText(file).Trim(); File.Delete(file); } catch (IOException) { return; }
            var p = line.Split(' ');
            int seqId;
            if (p.Length < 2 || !Int32.TryParse(p[0], out seqId) || seqId <= sequence) return;
            sequence = seqId;
            if (p[1] == "stop") { armed = false; key = mouse = jump = ui = pending = 0; busy = false; return; }
            if (busy) return;
            if (p[1] == "capture" && p.Length == 2)
            {
                keyReads = mouseReads = cursorReads = axisReads = focusReads = activeFrames = jumpReads = uiReads = 0;
                lastActiveFrame = -1;
                busy = true; StartCoroutine(Capture(seqId)); return;
            }
            // Manual demonstration sessions are capture-only, even if a command file is supplied.
            if (Environment.GetEnvironmentVariable("CUNEURAL_DEMO") == "1") return;
            int k, b, ms, j = 0, u = 0, aim = 0;
            float x, y;
            bool dragging = p.Length == 12 && p[1] == "drag";
            bool extended = (p.Length == 10 && p[1] == "step2") || dragging;
            bool legacy = p.Length == 7 && p[1] == "step";
            if ((!extended && !legacy) || patched == 0 ||
                !Int32.TryParse(p[2], out k) || k < 0 || k > 2) return;
            if (extended)
            {
                if (!Int32.TryParse(p[3], out j) || j < 0 || j > 1 ||
                    !Int32.TryParse(p[4], out b) || b < 0 || b > 4 ||
                    !Int32.TryParse(p[5], out u) || (u != 0 && (u < 4 || u > 14)) ||
                    !Int32.TryParse(p[6], out aim) || aim < 0 || aim > 1 ||
                    !Single.TryParse(p[7], NumberStyles.Float, CultureInfo.InvariantCulture, out x) ||
                    !Single.TryParse(p[8], NumberStyles.Float, CultureInfo.InvariantCulture, out y) ||
                    !Int32.TryParse(p[9], out ms)) return;
            }
            else
            {
                if (!Int32.TryParse(p[3], out b) || b < 0 || b > 1 ||
                    !Single.TryParse(p[4], NumberStyles.Float, CultureInfo.InvariantCulture, out x) ||
                    !Single.TryParse(p[5], NumberStyles.Float, CultureInfo.InvariantCulture, out y) ||
                    !Int32.TryParse(p[6], out ms)) return;
            }
            float dx = 0, dy = 0;
            if (dragging && (aim != 0 || b != 3 || !Single.TryParse(p[10], NumberStyles.Float, CultureInfo.InvariantCulture, out dx) ||
                !Single.TryParse(p[11], NumberStyles.Float, CultureInfo.InvariantCulture, out dy) ||
                !(dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1))) return;
            if (ms < 50 || ms > 3000 || (aim == 1 ? !(x >= -4 && x <= 4 && y >= -4 && y <= 4) :
                !(x >= 0 && x <= 1 && y >= 0 && y <= 1))) return;
            if (aim == 1)
            {
                var bodies = bodyType == null ? new UnityEngine.Object[0] : UnityEngine.Object.FindObjectsOfType(bodyType);
                if (bodies.Length != 1 || Camera.main == null) { Write("reply_" + seqId + ".json", "{\"ok\":false,\"seq\":" + seqId + "}"); return; }
                targetWorld = ((Component)bodies[0]).transform.position + new Vector3(x, y, 0f);
            }
            worldAim = aim == 1;
            drag = dragging;
            dragDestination = new Vector3(dx*(Screen.width-1), (1f-dy)*(Screen.height-1), 0);
            keyReads = mouseReads = cursorReads = axisReads = focusReads = activeFrames = jumpReads = uiReads = 0;
            lastActiveFrame = -1;
            cursor = new Vector3(x * (Screen.width - 1), (1f - y) * (Screen.height - 1), 0);
            key = k; mouse = b; jump = j; ui = u; armed = true; startFrame = Time.frameCount + 1;
            oldUi = ui; uiReleaseFrame = (ui == 7 || ui == 8 || ui == 9 || ui == 13 || ui == 14) ? -1 : startFrame + 1; mouseReleaseFrame = startFrame + 1;
            startedAt = Now; expires = startedAt + ms / 1000.0; idleUntil = expires + 5.0;
            pending = seqId; busy = true;
        }

        IEnumerator Capture(int seq, bool afterRelease = false)
        {
            // Wait until game rendering is complete, not a desktop screenshot.
            // Minimized / suspended Unity may not render: caller must time out.
            if (afterRelease) yield return null;
            yield return new WaitForEndOfFrame();
            Texture2D tex = null;
            RenderTexture full = null, small = null;
            var previousActive = RenderTexture.active;
            bool manual = Environment.GetEnvironmentVariable("CUNEURAL_DEMO") == "1";
            double captureStart = Now;
            try
            {
                if (manual)
                {
                    // Preserve aspect ratio and shrink on GPU before readback.
                    int w = Screen.width, h = Screen.height;
                    float scale = Math.Min(1f, 640f / Math.Max(w, h));
                    int sw = Math.Max(84, Mathf.RoundToInt(w * scale));
                    int sh = Math.Max(84, Mathf.RoundToInt(h * scale));
                    full = RenderTexture.GetTemporary(w, h, 0, RenderTextureFormat.ARGB32);
                    small = RenderTexture.GetTemporary(sw, sh, 0, RenderTextureFormat.ARGB32);
                    ScreenCapture.CaptureScreenshotIntoRenderTexture(full);
                    Graphics.Blit(full, small);
                    RenderTexture.active = small;
                    tex = new Texture2D(sw, sh, TextureFormat.RGB24, false);
                    tex.ReadPixels(new Rect(0, 0, sw, sh), 0, 0, false);
                    tex.Apply(false, false);
                    RenderTexture.active = previousActive;
                }
                else tex = ScreenCapture.CaptureScreenshotAsTexture();
                if (tex == null || tex.width < 84 || tex.height < 84) throw new InvalidOperationException("capture unavailable");
                var bodies = bodyType == null ? new UnityEngine.Object[0] : UnityEngine.Object.FindObjectsOfType(bodyType);
                int bodyId = bodies.Length == 1 ? bodies[0].GetInstanceID() : 0;
                var name = "frame_" + seq + ".png";
                File.WriteAllBytes(Path.Combine(directory, name), ImageConversion.EncodeToPNG(tex));
                Write("reply_" + seq + ".json", "{\"ok\":true,\"seq\":" + seq +
                    ",\"frame\":" + Time.frameCount + ",\"body_id\":" + bodyId + ",\"focused\":" + (Application.isFocused ? "true" : "false") +
                    ",\"key_reads\":" + keyReads + ",\"mouse_reads\":" + mouseReads + ",\"cursor_reads\":" + cursorReads + ",\"axis_reads\":" + axisReads + ",\"focus_reads\":" + focusReads + ",\"jump_reads\":" + jumpReads + ",\"ui_reads\":" + uiReads + ",\"active_frames\":" + activeFrames + ",\"action_started\":" + startFrame +
                    ",\"capture_ms\":" + ((Now-captureStart)*1000.0).ToString("F1", CultureInfo.InvariantCulture) +
                    ",\"capture_mode\":\"" + (manual ? "manual_gpu_downsample" : "full") + "\"}");
            }
            catch (Exception)
            {
                Write("reply_" + seq + ".json", "{\"ok\":false,\"seq\":" + seq + "}");
            }
            finally
            {
                RenderTexture.active = previousActive;
                if (small != null) RenderTexture.ReleaseTemporary(small);
                if (full != null) RenderTexture.ReleaseTemporary(full);
                if (tex != null) Destroy(tex);
                busy = false;
            }
        }

        void OnDestroy()
        {
            armed = false; key = mouse = 0;
            if (harmony != null) harmony.UnpatchSelf();
        }
    }
}
