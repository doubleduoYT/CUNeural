// CUNeural bridge plugin (BepInEx 5, Unity Mono). Original code; contains no game code.
//
// v0 goals: keep the game loop running without focus, prove the loop is alive,
// and expose game state *by reflection* (no hard-coded game internals) over a
// localhost TCP socket using JSON lines.
//
// Commands (one JSON-ish word per line, response is one JSON line):
//   ping                -> {"ok":true,"frame":N,"time":T,"scene":"...","focused":b,"runInBackground":b,"timeScale":x}
//   state               -> ping fields + "objects": {TypeName: {field: value, ...}} for watched types
//   types               -> names of loaded MonoBehaviour types present in the scene (first 300)
//
// Watched types come from the CUNEURAL_WATCH env var (comma separated), default "Body,Limb,PlayerCamera,PreRunScript".
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using System.Threading;
using BepInEx;
using HarmonyLib;
using UnityEngine;

namespace CUNeural.Bridge
{
    [BepInPlugin("org.cuneural.bridge", "CUNeural Bridge", "0.1.0")]
    public class Plugin : BaseUnityPlugin
    {
        class Request { public string Cmd; public string Reply; public volatile bool Cancelled; public ManualResetEvent Done = new ManualResetEvent(false); }

        const int MaxClients = 4, MaxLine = 256, MaxQueue = 16;
        static int _clients;

        // v1 allowlist: our schema name -> game field read by reflection. Anything missing is
        // reported as null (never guessed). Whether a signal is *verified* is decided outside
        // the plugin, by recorded tests (docs/bridge/signals.md).
        static readonly string[][] BodySignals = {
            new[] { "grounded", "grounded" }, new[] { "consciousness", "consciousness" },
            new[] { "brain_health", "brainHealth" }, new[] { "blood_volume", "bloodVolume" },
            new[] { "blood_oxygen", "bloodOxygen" }, new[] { "shock", "shock" },
            new[] { "pain_avg", "averagePain" }, new[] { "bleed_rate", "totalBleedSpeed" },
            new[] { "internal_bleeding", "internalBleeding" }, new[] { "stamina", "stamina" },
            new[] { "hunger", "hunger" }, new[] { "thirst", "thirst" }, new[] { "energy", "energy" },
            new[] { "temperature", "temperature" }, new[] { "sickness", "sicknessAmount" },
            new[] { "radiation", "radiationSickness" },
        };
        static readonly string[][] LimbSignals = {
            new[] { "skin", "skinHealth" }, new[] { "muscle", "muscleHealth" }, new[] { "broken", "broken" },
            new[] { "dislocated", "dislocated" }, new[] { "infected", "infected" },
            new[] { "infection", "infectionAmount" }, new[] { "pain", "pain" }, new[] { "bleed", "bleedAmount" },
            new[] { "dismembered", "dismembered" },
        };

        static readonly string[] ItemTypes = { "Item", "Container", "InventorySlot", "UsableObject", "PlayerCamera", "ItemInfo" };

        readonly Queue<Request> _queue = new Queue<Request>();
        readonly object _lock = new object();
        Thread _server;
        volatile bool _running;
        int _port = 47800;
        string[] _watch = { "Body", "Limb", "PlayerCamera", "PreRunScript", "TutorialHandler" };
        readonly Dictionary<string, Type> _types = new Dictionary<string, Type>();

        void Awake()
        {
            Application.runInBackground = true;
            var p = Environment.GetEnvironmentVariable("CUNEURAL_BRIDGE_PORT");
            int parsed;
            if (!string.IsNullOrEmpty(p) && int.TryParse(p, out parsed)) _port = parsed;
            var w = Environment.GetEnvironmentVariable("CUNEURAL_WATCH");
            if (!string.IsNullOrEmpty(w)) _watch = w.Split(',');
            ResolveTypes();
            _mainThreadId = Thread.CurrentThread.ManagedThreadId;
            var trace = Environment.GetEnvironmentVariable("CUNEURAL_TRACE");
            if (!string.IsNullOrEmpty(trace) && trace != "off") InstallTrace(trace);
            int bw;
            if (int.TryParse(Environment.GetEnvironmentVariable("CUNEURAL_BLOCK_WINDOW") ?? "", out bw)) BlockWindow = Math.Max(1, Math.Min(12, bw));
            InstallBlockHooks();
            _running = true;
            _server = new Thread(Serve) { IsBackground = true, Name = "CUNeuralBridge" };
            _server.Start();
            Logger.LogInfo("CUNeural bridge starting on 127.0.0.1:" + _port + " (runInBackground=true, frame " + Time.frameCount + ")");
        }

        void ResolveTypes()
        {
            foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
            {
                if (!asm.GetName().Name.StartsWith("Assembly-CSharp")) continue;
                foreach (var name in _watch)
                {
                    var t = asm.GetType(name.Trim(), false);
                    if (t != null) _types[name.Trim()] = t;
                }
                // always resolved (read-only item / interaction signals), whatever CUNEURAL_WATCH says
                foreach (var name in ItemTypes)
                {
                    var t = asm.GetType(name, false);
                    if (t != null && !_types.ContainsKey(name)) _types[name] = t;
                }
            }
        }

        // Note: _running stays true here on purpose; if the game destroys the BepInEx manager
        // object (use HideManagerGameObject=true), the network thread must still answer "alive".
        void OnDestroy() { Logger.LogWarning("bridge component destroyed at frame " + Time.frameCount + " (Update will stop)"); }

        // ---- terrain signals (mining verification) ------------------------------------------
        // Counts calls of the world's block damage / block set methods (postfix, any overload)
        // and probes the block grid around the player. Values are counts only; which call means
        // "a block was mined" is decided by recorded tests, not here.
        static int _blockDamageCalls, _blockSetCalls, _blockDamageTotal, _blockSetTotal, _blockRemoved, _blockRemovedTotal;
        Type _worldT;
        MethodInfo _toBlock, _getBlock;
        string _blockApi = "none";

        void InstallBlockHooks()
        {
            foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
                if (asm.GetName().Name == "Assembly-CSharp") _worldT = asm.GetType("WorldGeneration", false);
            if (_worldT == null) { Logger.LogWarning("terrain: WorldGeneration not found"); return; }
            const BindingFlags F = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
            var harmony = new Harmony("org.cuneural.bridge.terrain");
            var dmg = new HarmonyMethod(typeof(Plugin).GetMethod("CountDamage", BindingFlags.Static | BindingFlags.NonPublic));
            var set = new HarmonyMethod(typeof(Plugin).GetMethod("CountSet", BindingFlags.Static | BindingFlags.NonPublic));
            int ok = 0;
            foreach (var m in _worldT.GetMethods(F))
            {
                if (m.ContainsGenericParameters || m.GetMethodBody() == null) continue;
                HarmonyMethod post = m.Name == "DamageBlock" ? dmg : (m.Name == "SetBlock" || m.Name == "SetBlockNoUpdate") ? set : null;
                if (post == null) continue;
                try { harmony.Patch(m, postfix: post); ok++; Logger.LogInfo("terrain hook: " + m); }
                catch (Exception e) { Logger.LogWarning("terrain hook failed: " + m + ": " + e.Message); }
            }
            foreach (var m in _worldT.GetMethods(F))
            {
                var ps = m.GetParameters();
                if (m.Name == "WorldToBlockPos" && ps.Length == 1 && _toBlock == null) _toBlock = m;
                if (m.Name == "GetBlock" && ps.Length == 2 && ps[0].ParameterType == typeof(int) && ps[1].ParameterType == typeof(int)) _getBlock = m;
            }
            if (_getBlock == null && _toBlock != null)
                foreach (var m in _worldT.GetMethods(F))
                {
                    var ps = m.GetParameters();
                    if (m.Name == "GetBlock" && ps.Length == 1 && ps[0].ParameterType == _toBlock.ReturnType) _getBlock = m;
                }
            if (_getBlock != null) _blockApi = _getBlock.GetParameters().Length == 2 ? "int2" : "pos";
            Logger.LogInfo("terrain: hooks=" + ok + " toBlock=" + _toBlock + " getBlock=" + _getBlock);
        }

        static void CountDamage() { _blockDamageCalls++; _blockDamageTotal++; }
        // A set call whose block id argument is 0 turns a cell into air (removal); placing is non-zero.
        static void CountSet(object[] __args)
        {
            _blockSetCalls++; _blockSetTotal++;
            if (__args != null && __args.Length > 0 && __args[__args.Length - 1] is ushort && (ushort)__args[__args.Length - 1] == 0)
            { _blockRemoved++; _blockRemovedTotal++; }
        }

        static int Coord(object v, string axis)
        {
            if (v == null) return int.MinValue;
            var t = v.GetType();
            var f = t.GetField(axis);
            if (f != null) return Convert.ToInt32(f.GetValue(v));
            var p = t.GetProperty(axis);
            return p != null ? Convert.ToInt32(p.GetValue(v, null)) : int.MinValue;
        }

        // Converts a world point to block coordinates using the game's own method.
        bool BlockAt(object world, Vector3 w, out int bx, out int by)
        {
            bx = by = int.MinValue;
            if (_toBlock == null) return false;
            var pt = _toBlock.GetParameters()[0].ParameterType;
            object arg = pt == typeof(Vector2) ? (object)(Vector2)w : pt == typeof(Vector3) ? (object)w : null;
            if (arg == null) return false;
            object r;
            try { r = _toBlock.Invoke(_toBlock.IsStatic ? null : world, new[] { arg }); } catch { return false; }
            bx = Coord(r, "x"); by = Coord(r, "y");
            return bx != int.MinValue && by != int.MinValue;
        }

        object GetBlock(object world, int x, int y)
        {
            object target = _getBlock.IsStatic ? null : world;
            if (_blockApi == "int2") return _getBlock.Invoke(target, new object[] { x, y });
            var pt = _getBlock.GetParameters()[0].ParameterType;
            var pos = Activator.CreateInstance(pt);
            var boxed = (object)pos;
            var fx = pt.GetField("x") ; var fy = pt.GetField("y");
            if (fx != null && fy != null) { fx.SetValue(boxed, x); fy.SetValue(boxed, y); }
            else
            {
                var px = pt.GetProperty("x"); var py = pt.GetProperty("y");
                if (px == null || py == null) return null;
                px.SetValue(boxed, x, null); py.SetValue(boxed, y, null);
            }
            return _getBlock.Invoke(target, new[] { boxed });
        }

        static bool Solid(object b)
        {
            if (b == null) return false;
            if (b is int || b is short || b is byte || b is ushort || b is long) return Convert.ToInt64(b) != 0;
            if (b is bool) return (bool)b;
            return true;
        }

        // Half-size of the occupancy window (default 4 -> 9x9); CUNEURAL_BLOCK_WINDOW=1..12 for probes.
        static int BlockWindow = 4;

        void Terrain(StringBuilder sb, Vector3 player, Vector3? cursor)
        {
            sb.Append(",\"terrain\":{\"api\":").Append(Json.Str(_blockApi))
              .Append(",\"damage_calls_total\":").Append(_blockDamageTotal)
              .Append(",\"set_calls_total\":").Append(_blockSetTotal)
              .Append(",\"removed_total\":").Append(_blockRemovedTotal);
            var worlds = _worldT == null ? new UnityEngine.Object[0] : UnityEngine.Object.FindObjectsOfType(_worldT);
            int px, py;
            if (worlds.Length == 1 && _getBlock != null && BlockAt(worlds[0], player, out px, out py))
            {
                int solid = 0, errors = 0;
                // Occupancy rows from top (dy=+W) to bottom (dy=-W), columns dx=-W..+W: '#' solid, '.' air.
                var rows = new StringBuilder("[");
                for (int dy = BlockWindow; dy >= -BlockWindow; dy--)
                {
                    rows.Append(dy == BlockWindow ? "\"" : ",\"");
                    for (int dx = -BlockWindow; dx <= BlockWindow; dx++)
                    {
                        bool sol = false;
                        try { sol = Solid(GetBlock(worlds[0], px + dx, py + dy)); } catch { errors++; }
                        if (sol) solid++;
                        rows.Append(sol ? '#' : '.');
                    }
                    rows.Append("\"");
                }
                rows.Append("]");
                sb.Append(",\"player_block\":[").Append(px).Append(",").Append(py).Append("]")
                  .Append(",\"near\":").Append(rows.ToString())
                  .Append(",\"solid_near\":").Append(errors > 0 ? "null" : solid.ToString())
                  .Append(",\"window\":").Append(2 * BlockWindow + 1);
                int cx, cy;
                if (cursor.HasValue && BlockAt(worlds[0], cursor.Value, out cx, out cy))
                {
                    object cb = null;
                    try { cb = GetBlock(worlds[0], cx, cy); } catch { }
                    sb.Append(",\"cursor_block\":[").Append(cx).Append(",").Append(cy).Append("]")
                      .Append(",\"cursor_solid\":").Append(Solid(cb) ? "true" : "false");
                }
            }
            else sb.Append(",\"n_worlds\":").Append(worlds.Length);
            sb.Append("}");
        }

        // ---- stall tracer (diagnostics only; enabled with CUNEURAL_TRACE=lifecycle|all) ----------
        // Records which game methods the main thread has entered but not exited. A watchdog
        // thread logs that stack when Update() stops ticking. Output goes to the BepInEx log,
        // which CI keeps private (encrypted), because it names game methods.
        static int _mainThreadId;
        static readonly MethodBase[] _stack = new MethodBase[512];
        static volatile int _depth;
        static long _enters;
        static volatile int _ticks;
        Thread _watchdog;

        static readonly HashSet<string> Lifecycle = new HashSet<string> {
            "Awake", "Start", "OnEnable", "Update", "LateUpdate", "FixedUpdate", "MoveNext" };

        void InstallTrace(string mode)
        {
            var harmony = new Harmony("org.cuneural.bridge.trace");
            var pre = new HarmonyMethod(typeof(Plugin).GetMethod("TraceEnter", BindingFlags.Static | BindingFlags.NonPublic));
            var fin = new HarmonyMethod(typeof(Plugin).GetMethod("TraceExit", BindingFlags.Static | BindingFlags.NonPublic));
            int ok = 0, failed = 0;
            const BindingFlags F = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;
            foreach (var asm in AppDomain.CurrentDomain.GetAssemblies())
            {
                if (asm.GetName().Name != "Assembly-CSharp") continue;
                Type[] types;
                try { types = asm.GetTypes(); } catch (ReflectionTypeLoadException e) { types = e.Types; }
                foreach (var t in types)
                {
                    if (t == null || t.IsInterface || t.ContainsGenericParameters) continue;
                    foreach (var m in t.GetMethods(F))
                    {
                        if (m.IsAbstract || m.ContainsGenericParameters || m.GetMethodBody() == null) continue;
                        if (m.IsSpecialName) continue;  // property accessors / operators: hot and tiny
                        if (mode == "lifecycle" && !Lifecycle.Contains(m.Name)) continue;
                        try { harmony.Patch(m, prefix: pre, finalizer: fin); ok++; }
                        catch { failed++; }
                    }
                }
            }
            Logger.LogInfo("trace installed: mode=" + mode + " patched=" + ok + " failed=" + failed);
            _watchdog = new Thread(Watchdog) { IsBackground = true, Name = "CUNeuralWatchdog" };
            _watchdog.Start();
        }

        static void TraceEnter(MethodBase __originalMethod)
        {
            if (Thread.CurrentThread.ManagedThreadId != _mainThreadId) return;
            int d = _depth;
            if (d < _stack.Length) _stack[d] = __originalMethod;
            _depth = d + 1;
            Interlocked.Increment(ref _enters);
        }

        static Exception TraceExit(Exception __exception)
        {
            if (Thread.CurrentThread.ManagedThreadId == _mainThreadId && _depth > 0) _depth--;
            return __exception;
        }

        void Watchdog()
        {
            int lastTicks = -1, stalledFor = 0, reports = 0;
            long lastEnters = 0;
            while (_running && reports < 8)
            {
                Thread.Sleep(3000);
                int t = _ticks;
                long e = Interlocked.Read(ref _enters);
                if (t == lastTicks) stalledFor += 3; else stalledFor = 0;
                if (stalledFor >= 9 && stalledFor % 30 == 9)
                {
                    reports++;
                    var sb = new StringBuilder();
                    int d = _depth;
                    sb.Append("STALL update_ticks=").Append(t).Append(" stalled_s=").Append(stalledFor)
                      .Append(" depth=").Append(d).Append(" enters_delta_3s=").Append(e - lastEnters).Append(" stack:");
                    for (int i = 0; i < Math.Min(d, _stack.Length); i++)
                    {
                        var m = _stack[i];
                        sb.Append(" > ").Append(m == null ? "?" : m.DeclaringType.FullName + "." + m.Name);
                    }
                    Logger.LogWarning(sb.ToString());
                }
                lastTicks = t;
                lastEnters = e;
            }
        }

        // ---- network thread -------------------------------------------------
        void Serve()
        {
            TcpListener listener = null;
            try
            {
                listener = new TcpListener(IPAddress.Loopback, _port);
                listener.Start();
                Logger.LogInfo("bridge accept loop running on " + listener.LocalEndpoint);
                while (_running)
                {
                    var client = listener.AcceptTcpClient();
                    Logger.LogInfo("bridge client connected");
                    var t = new Thread(() => Handle(client)) { IsBackground = true };
                    t.Start();
                }
            }
            catch (Exception e) { Logger.LogError("bridge server stopped: " + e); }
            finally { if (listener != null) listener.Stop(); }
        }

        void Handle(TcpClient client)
        {
            if (Interlocked.Increment(ref _clients) > MaxClients)
            {
                Interlocked.Decrement(ref _clients);
                client.Close();
                return;
            }
            try { HandleInner(client); }
            finally { Interlocked.Decrement(ref _clients); }
        }

        void HandleInner(TcpClient client)
        {
            client.ReceiveTimeout = 120000;
            using (client)
            using (var stream = client.GetStream())
            {
                var reader = new System.IO.StreamReader(stream, Encoding.UTF8);
                var writer = new System.IO.StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true, NewLine = "\n" };
                string line;
                while (_running && (line = ReadLineCapped(reader)) != null)
                {
                    if (line.Length > MaxLine) { writer.WriteLine("{\"ok\":false,\"error\":\"line too long\"}"); break; }
                    if (line.Trim() == "alive")
                    {
                        // Answered on the network thread, no Unity API: proves the plugin and socket
                        // are alive even when the main thread / Update() is not.
                        writer.WriteLine("{\"ok\":true,\"alive\":true,\"update_ticks\":" + _ticks + ",\"pending\":" + _queue.Count + "}");
                        continue;
                    }
                    var req = new Request { Cmd = line.Trim() };
                    lock (_lock)
                    {
                        if (_queue.Count >= MaxQueue) { req = null; }
                        else _queue.Enqueue(req);
                    }
                    if (req == null) { writer.WriteLine("{\"ok\":false,\"error\":\"queue full\"}"); continue; }
                    // Answered on the main thread in Update(); time out if the game loop is stalled.
                    if (!req.Done.WaitOne(5000))
                    {
                        req.Cancelled = true;  // Update() drops it instead of answering late
                        writer.WriteLine("{\"ok\":false,\"error\":\"main thread did not answer within 5s\"}");
                        continue;
                    }
                    writer.WriteLine(req.Reply);
                }
            }
        }

        static string ReadLineCapped(System.IO.StreamReader r)
        {
            var sb = new StringBuilder();
            int c;
            while ((c = r.Read()) != -1)
            {
                if (c == '\n') return sb.ToString().TrimEnd('\r');
                if (sb.Length <= MaxLine) sb.Append((char)c);  // keep reading; length check rejects it
            }
            return sb.Length > 0 ? sb.ToString() : null;
        }

        // ---- main thread ------------------------------------------------------
        float _nextBeat;
        int _beats;

        // Per-frame accumulation between get_state calls, so short events (a jump at ~4 fps)
        // are not missed by sampling.
        Component _body;
        float _nextBodyLookup, _accStartY, _accMaxY, _accMinY;
        int _accFrames, _accAirFrames;
        // frames in which Unity's legacy Input reported each key held (diagnostic: does input arrive?)
        static readonly KeyCode[] WatchedKeys = { KeyCode.Space, KeyCode.W, KeyCode.UpArrow, KeyCode.A, KeyCode.D };
        readonly int[] _keyFrames = new int[5];
        bool _legacyInputBroken;
        bool _accInit;

        void Accumulate()
        {
            var bodyT = T("Body");
            if (bodyT == null) return;
            if (_body == null && Time.realtimeSinceStartup >= _nextBodyLookup)
            {
                _nextBodyLookup = Time.realtimeSinceStartup + 2f;
                var all = UnityEngine.Object.FindObjectsOfType(bodyT);
                _body = all.Length == 1 ? (Component)all[0] : null;
            }
            if (_body == null) return;
            if (!_legacyInputBroken)
            {
                try { for (int i = 0; i < WatchedKeys.Length; i++) if (Input.GetKey(WatchedKeys[i])) _keyFrames[i]++; }
                catch (Exception e) { _legacyInputBroken = true; Logger.LogWarning("legacy Input unavailable: " + e.GetType().Name); }
            }
            float y = _body.transform.position.y;
            if (!_accInit) { _accStartY = _accMaxY = _accMinY = y; _accInit = true; }
            _accMaxY = Math.Max(_accMaxY, y);
            _accMinY = Math.Min(_accMinY, y);
            _accFrames++;
            var g = Read(_body, bodyT, "grounded");
            if (g is bool && !(bool)g) _accAirFrames++;
        }

        void Update()
        {
            _ticks++;
            Accumulate();
            // Heartbeat in the BepInEx log: proves the Unity loop runs even if TCP does not.
            if (_beats < 60 && Time.realtimeSinceStartup >= _nextBeat)
            {
                _nextBeat = Time.realtimeSinceStartup + 5f;
                _beats++;
                Logger.LogInfo("heartbeat frame=" + Time.frameCount + " realtime=" + Time.realtimeSinceStartup.ToString("F1")
                               + " focused=" + Application.isFocused + " server_alive=" + (_server != null && _server.IsAlive));
            }
            while (true)
            {
                Request req;
                lock (_lock) { if (_queue.Count == 0) break; req = _queue.Dequeue(); }
                if (req.Cancelled) continue;
                try { req.Reply = Dispatch(req.Cmd); }
                catch (Exception e) { req.Reply = "{\"ok\":false,\"error\":" + Json.Str(e.GetType().Name + ": " + e.Message) + "}"; }
                req.Done.Set();
            }
        }

        string Dispatch(string cmd)
        {
            var sb = new StringBuilder();
            sb.Append("{\"ok\":true,");
            Header(sb);
            if (cmd == "ping") { }
            else if (cmd == "state") { sb.Append(",\"objects\":"); Objects(sb); }
            else if (cmd == "types") { sb.Append(",\"types\":"); SceneTypes(sb); }
            else if (cmd == "get_state") { sb.Append(",\"schema\":\"cuneural.state.v1-draft\",\"state\":"); State(sb); }
            else return "{\"ok\":false,\"error\":" + Json.Str("unknown command " + cmd) + "}";
            sb.Append("}");
            return sb.ToString();
        }

        void Header(StringBuilder sb)
        {
            sb.Append("\"frame\":").Append(Time.frameCount)
              .Append(",\"time\":").Append(Json.Num(Time.time))
              .Append(",\"realtime\":").Append(Json.Num(Time.realtimeSinceStartup))
              .Append(",\"timeScale\":").Append(Json.Num(Time.timeScale))
              .Append(",\"focused\":").Append(Application.isFocused ? "true" : "false")
              .Append(",\"runInBackground\":").Append(Application.runInBackground ? "true" : "false")
              .Append(",\"scene\":").Append(Json.Str(UnityEngine.SceneManagement.SceneManager.GetActiveScene().name))
              .Append(",\"watched_types_found\":").Append(_types.Count);
        }

        void Objects(StringBuilder sb)
        {
            sb.Append("{");
            bool first = true;
            foreach (var kv in _types)
            {
                var objs = UnityEngine.Object.FindObjectsOfType(kv.Value);
                if (!first) sb.Append(",");
                first = false;
                sb.Append(Json.Str(kv.Key)).Append(":[");
                int n = 0;
                foreach (var o in objs)
                {
                    if (n >= 32) break;
                    if (n++ > 0) sb.Append(",");
                    Fields(sb, o, kv.Value);
                }
                sb.Append("]");
            }
            sb.Append("}");
        }

        static void Fields(StringBuilder sb, object o, Type t)
        {
            sb.Append("{");
            bool first = true;
            const BindingFlags F = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
            foreach (var f in t.GetFields(F))
            {
                var ft = f.FieldType;
                if (!(ft.IsPrimitive || ft.IsEnum || ft == typeof(string) || ft == typeof(Vector2) || ft == typeof(Vector3))) continue;
                object v;
                try { v = f.GetValue(o); } catch { continue; }
                if (!first) sb.Append(",");
                first = false;
                sb.Append(Json.Str(f.Name)).Append(":").Append(Json.Val(v));
            }
            var mb = o as Component;
            if (mb != null)
            {
                var p = mb.transform.position;
                sb.Append(first ? "" : ",").Append("\"__name\":").Append(Json.Str(mb.gameObject.name))
                  .Append(",\"__pos\":[").Append(Json.Num(p.x)).Append(",").Append(Json.Num(p.y)).Append("]");
            }
            sb.Append("}");
        }

        Type T(string name) { Type t; return _types.TryGetValue(name, out t) ? t : null; }

        static object Read(object o, Type t, string field)
        {
            const BindingFlags F = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
            var f = t.GetField(field, F);
            if (f == null) return null;
            try { return f.GetValue(o); } catch { return null; }
        }

        void State(StringBuilder sb)
        {
            var bodyT = T("Body");
            var limbT = T("Limb");
            var bodies = bodyT == null ? new UnityEngine.Object[0] : UnityEngine.Object.FindObjectsOfType(bodyT);
            object forced = null;
            var tutT = T("TutorialHandler");
            if (tutT != null)
            {
                var tut = UnityEngine.Object.FindObjectsOfType(tutT);
                forced = tut.Length == 0 ? (object)false : Read(tut[0], tutT, "forcePlayerAlive");
            }
            sb.Append("{\"context\":{\"forced_alive\":").Append(Json.Val(forced)).Append("}");
            sb.Append(",\"player_found\":").Append(bodies.Length == 1 ? "true" : "false")
              .Append(",\"n_bodies\":").Append(bodies.Length);
            if (bodies.Length == 1)
            {
                var body = bodies[0];
                var pos = ((Component)body).transform.position;
                sb.Append(",\"pos_x\":").Append(Json.Num(pos.x)).Append(",\"pos_y\":").Append(Json.Num(pos.y));
                // liveness for long-play restarts (never reward): Body.alive / Body.conscious and the
                // camera's death-screen flag; dead = not alive or death screen shown
                object alive = Member(body, "alive"), conscious = Member(body, "conscious"), dscreen = null;
                var pcT = T("PlayerCamera");
                if (pcT != null) { var pcs = UnityEngine.Object.FindObjectsOfType(pcT); if (pcs.Length > 0) dscreen = Member(pcs[0], "didDeathScreen"); }
                bool deadNow = (alive is bool && !(bool)alive) || (dscreen is bool && (bool)dscreen);
                sb.Append(",\"alive\":").Append(Json.Val(alive)).Append(",\"conscious\":").Append(Json.Val(conscious))
                  .Append(",\"death_screen\":").Append(Json.Val(dscreen))
                  .Append(",\"dead\":").Append(alive == null && dscreen == null ? "null" : (deadNow ? "true" : "false"));
                // Screen mapping for mouse aiming: normalized, top-left origin (same as capture).
                var cam = Camera.main;
                if (cam != null && Screen.width > 0 && Screen.height > 0)
                {
                    var sp = cam.WorldToScreenPoint(pos);
                    sb.Append(",\"player_screen\":[").Append(Json.Num(sp.x / Screen.width)).Append(",")
                      .Append(Json.Num(1.0 - sp.y / Screen.height)).Append("]");
                    var mp = Input.mousePosition;
                    var mw = cam.ScreenToWorldPoint(new Vector3(mp.x, mp.y, -cam.transform.position.z));
                    sb.Append(",\"cursor_screen\":[").Append(Json.Num(mp.x / Screen.width)).Append(",")
                      .Append(Json.Num(1.0 - mp.y / Screen.height)).Append("]")
                      .Append(",\"cursor_world\":[").Append(Json.Num(mw.x)).Append(",").Append(Json.Num(mw.y)).Append("]")
                      .Append(",\"screen_px\":[").Append(Screen.width).Append(",").Append(Screen.height).Append("]");
                }
                else sb.Append(",\"player_screen\":null");
                Vector3? cursorWorld = null;
                if (cam != null)
                {
                    var mp2 = Input.mousePosition;
                    cursorWorld = cam.ScreenToWorldPoint(new Vector3(mp2.x, mp2.y, -cam.transform.position.z));
                }
                Safe(sb, "terrain", x => Terrain(x, pos, cursorWorld));
                foreach (var s in BodySignals)
                    sb.Append(",").Append(Json.Str(s[0])).Append(":").Append(Json.Val(Read(body, bodyT, s[1])));
                sb.Append(",\"limbs\":[");
                if (limbT != null)
                {
                    bool first = true;
                    foreach (var limb in UnityEngine.Object.FindObjectsOfType(limbT))
                    {
                        if (!first) sb.Append(",");
                        first = false;
                        sb.Append("{\"name\":").Append(Json.Val(Read(limb, limbT, "fullName")));
                        foreach (var s in LimbSignals)
                            sb.Append(",").Append(Json.Str(s[0])).Append(":").Append(Json.Val(Read(limb, limbT, s[1])));
                        sb.Append("}");
                    }
                }
                sb.Append("]");
                Safe(sb, "items", x => Items(x, body, bodyT, pos));
                sb.Append(",\"since_last\":{\"frames\":").Append(_accFrames)
                  .Append(",\"airborne_frames\":").Append(_accAirFrames)
                  .Append(",\"block_damage_calls\":").Append(_blockDamageCalls)
                  .Append(",\"block_set_calls\":").Append(_blockSetCalls)
                  .Append(",\"blocks_removed\":").Append(_blockRemoved)
                  .Append(",\"max_rise\":").Append(_accInit ? Json.Num(_accMaxY - _accStartY) : "null")
                  .Append(",\"max_drop\":").Append(_accInit ? Json.Num(_accStartY - _accMinY) : "null")
                  .Append(",\"legacy_input\":").Append(_legacyInputBroken ? "null" : "{\"space\":" + _keyFrames[0] + ",\"w\":" + _keyFrames[1]
                          + ",\"up\":" + _keyFrames[2] + ",\"a\":" + _keyFrames[3] + ",\"d\":" + _keyFrames[4] + "}")
                  .Append("}");
                for (int i = 0; i < _keyFrames.Length; i++) _keyFrames[i] = 0;
                _accInit = false;
                _accFrames = _accAirFrames = 0;
                _blockDamageCalls = _blockSetCalls = _blockRemoved = 0;
            }
            sb.Append("}");
        }

        // ---- item / interaction signals (read-only) -----------------------------------------
        // Counts and distances only: what the player carries (the body's own item listing),
        // loose items, containers and usable objects within the body's interaction range, and
        // the nearest of each (world position, for aiming). Whether any control changes them
        // is decided by recorded tests (docs/bridge/signals.md), not here.
        static IEnumerable<object> AsSeq(object v)
        {
            var e = v as System.Collections.IEnumerable;
            if (e == null) yield break;
            foreach (var x in e) if (x != null) yield return x;
        }

        object Nearest(StringBuilder sb, string key, Type t, Vector3 pos, float range, HashSet<object> skip, string countProp)
        {
            int n = 0, inside = 0; float best = float.MaxValue; Vector3 bp = new Vector3(); string bname = null; object bobj = null;
            if (t != null)
                foreach (var o in UnityEngine.Object.FindObjectsOfType(t))
                {
                    var c = o as Component;
                    if (c == null || (skip != null && skip.Contains(o))) continue;
                    var cp = c.transform.position;
                    float d = (float)Math.Sqrt((cp.x - pos.x) * (cp.x - pos.x) + (cp.y - pos.y) * (cp.y - pos.y));
                    if (d <= range) n++;
                    if (d < best) { best = d; bp = cp; bname = c.gameObject.name; bobj = o; }
                    if (countProp != null && d <= range)
                    {
                        var pr = t.GetProperty(countProp, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
                        try { if (pr != null) inside += Convert.ToInt32(pr.GetValue(o, null)); } catch { }
                    }
                }
            sb.Append(",").Append(Json.Str("near_" + key)).Append(":").Append(n)
              .Append(",").Append(Json.Str("nearest_" + key)).Append(":").Append(best < float.MaxValue ? Json.Num(best) : "null")
              .Append(",").Append(Json.Str("nearest_" + key + "_pos")).Append(":")
              .Append(best < float.MaxValue ? "[" + Json.Num(bp.x) + "," + Json.Num(bp.y) + "]" : "null")
              .Append(",").Append(Json.Str("nearest_" + key + "_name")).Append(":").Append(Json.Str(bname));
            if (countProp != null) sb.Append(",").Append(Json.Str("near_" + key + "_items")).Append(":").Append(inside);
            return bobj;
        }

        static object Member(object o, string name)
        {
            if (o == null) return null;
            const BindingFlags F = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
            var t = o.GetType();
            try
            {
                var f = t.GetField(name, F);
                if (f != null) return f.GetValue(o);
                var p = t.GetProperty(name, F);
                if (p != null && p.GetIndexParameters().Length == 0) return p.GetValue(o, null);
            }
            catch { }
            return null;
        }

        string ItemId(object it)
        {
            var itemT = T("Item");
            return it == null || itemT == null || !itemT.IsInstanceOfType(it) ? null : Convert.ToString(Read(it, itemT, "id"));
        }

        // what the game says about an item: edibility / use (ItemInfo via Item.Stats) and condition
        // an optional section renders into its own buffer; an exception there (an object destroyed
        // mid-read) drops only that section and reports it, instead of failing the whole state
        static void Safe(StringBuilder sb, string name, Action<StringBuilder> section)
        {
            var part = new StringBuilder();
            try { section(part); sb.Append(part.ToString()); }
            catch (Exception e) { sb.Append(",\"").Append(name).Append("_error\":").Append(Json.Str(e.GetType().Name)); }
        }

        void ItemStats(StringBuilder sb, string prefix, object it)
        {
            object st = Member(it, "Stats");
            sb.Append(",").Append(Json.Str(prefix + "_category")).Append(":").Append(Json.Val(Member(st, "category")))
              .Append(",").Append(Json.Str(prefix + "_usable")).Append(":").Append(Json.Val(Member(st, "usable")))
              .Append(",").Append(Json.Str(prefix + "_use_action")).Append(":").Append(Json.Val(Member(st, "useAction")))
              .Append(",").Append(Json.Str(prefix + "_lmb")).Append(":").Append(Json.Val(Member(st, "usableWithLMB")))
              .Append(",").Append(Json.Str(prefix + "_hands_only")).Append(":").Append(Json.Val(Member(st, "onlyHoldInHands")))
              .Append(",").Append(Json.Str(prefix + "_condition")).Append(":").Append(Json.Val(Member(it, "condition")));
        }

        void Items(StringBuilder sb, object body, Type bodyT, Vector3 pos)
        {
            var itemT = T("Item");
            sb.Append(",\"items\":{");
            var carried = new HashSet<object>();
            var ids = new List<string>();
            string api = "none";
            var m = bodyT.GetMethod("GetAllItemsThorough", BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null, Type.EmptyTypes, null);
            if (m != null)
            {
                try { foreach (var it in AsSeq(m.Invoke(body, null))) { carried.Add(it); if (itemT != null && ids.Count < 64) ids.Add(Convert.ToString(Read(it, itemT, "id"))); } api = "body_list"; }
                catch (Exception e) { api = "error:" + e.GetType().Name; }
            }
            sb.Append("\"inv_api\":").Append(Json.Str(api)).Append(",\"inv_count\":").Append(carried.Count).Append(",\"inv_ids\":[");
            for (int i = 0; i < ids.Count; i++) sb.Append(i > 0 ? "," : "").Append(Json.Str(ids[i]));
            sb.Append("]");
            object r = Read(body, bodyT, "interactionRange");
            float range = 2f;
            try { if (r != null) range = Convert.ToSingle(r, CultureInfo.InvariantCulture); } catch { }
            sb.Append(",\"range\":").Append(Json.Num(range));
            var nearestItem = Nearest(sb, "item", itemT, pos, range, carried, null);
            ItemStats(sb, "nearest_item", nearestItem);
            // the 8 nearest loose items (position, name, use info) so a test or a policy feature can
            // pick a reachable or edible one, not only the nearest
            var near = new List<KeyValuePair<float, Component>>();
            if (itemT != null)
                foreach (var o in UnityEngine.Object.FindObjectsOfType(itemT))
                {
                    var c = o as Component;
                    if (c == null || carried.Contains(o)) continue;
                    var cp = c.transform.position;
                    near.Add(new KeyValuePair<float, Component>(
                        (float)Math.Sqrt((cp.x - pos.x) * (cp.x - pos.x) + (cp.y - pos.y) * (cp.y - pos.y)), c));
                }
            near.Sort((x, y) => x.Key.CompareTo(y.Key));
            sb.Append(",\"near_items\":[");
            for (int i = 0; i < near.Count && i < 8; i++)
            {
                var c = near[i].Value; var cp = c.transform.position;
                sb.Append(i > 0 ? "," : "").Append("{\"d\":").Append(Json.Num(near[i].Key))
                  .Append(",\"pos\":[").Append(Json.Num(cp.x)).Append(",").Append(Json.Num(cp.y)).Append("]")
                  .Append(",\"name\":").Append(Json.Str(c.gameObject.name));
                var tmp = new StringBuilder();
                ItemStats(tmp, "i", c);
                sb.Append(tmp.ToString()).Append("}");
            }
            sb.Append("]");
            Nearest(sb, "container", T("Container"), pos, range, null, "itemCount");
            Nearest(sb, "usable", T("UsableObject"), pos, range, null, null);
            // body slots (hands, back, mouth...): which item each holds, as far as the slot object shows it
            sb.Append(",\"slots\":[");
            int ns = 0;
            foreach (var sl in AsSeq(Member(body, "slots")))
            {
                if (ns >= 16) break;
                object held = null;
                foreach (var f in sl.GetType().GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic))
                {
                    if (itemT == null || !itemT.IsAssignableFrom(f.FieldType)) continue;
                    try { held = f.GetValue(sl); } catch { }
                    if (held != null) break;
                }
                sb.Append(ns > 0 ? "," : "").Append("{\"hand\":").Append(Json.Val(Member(sl, "isHand")))
                  .Append(",\"main\":").Append(Json.Val(Member(sl, "isMainHand")))
                  .Append(",\"item\":").Append(Json.Str(ItemId(held))).Append("}");
                ns++;
            }
            sb.Append("],\"hand_slot\":").Append(Json.Val(Member(body, "handSlot")))
              .Append(",\"eat_time\":").Append(Json.Val(Member(body, "eatTime")));
            // inventory UI and eating counters, from the game's camera/UI object
            var camT = T("PlayerCamera");
            object cam = null;
            if (camT != null) { var cams = UnityEngine.Object.FindObjectsOfType(camT); if (cams.Length > 0) cam = cams[0]; }
            sb.Append(",\"ui\":{\"found\":").Append(cam != null ? "true" : "false");
            if (cam != null)
            {
                object drag = Member(cam, "dragItem"), focus = Member(cam, "focusedItem");
                sb.Append(",\"radial_open\":").Append(Json.Val(Member(cam, "radialOpen")))
                  .Append(",\"drag_item\":").Append(Json.Str(ItemId(drag)))
                  .Append(",\"focused_item\":").Append(Json.Str(ItemId(focus)))
                  .Append(",\"calories_consumed\":").Append(Json.Val(Member(cam, "caloriesConsumed")));
                if (focus != null) ItemStats(sb, "focused", focus);
            }
            sb.Append("}");
            sb.Append("}");
        }

        static void SceneTypes(StringBuilder sb)
        {
            var seen = new HashSet<string>();
            foreach (var mb in UnityEngine.Object.FindObjectsOfType<MonoBehaviour>())
            {
                if (mb == null) continue;
                seen.Add(mb.GetType().FullName);
                if (seen.Count >= 300) break;
            }
            sb.Append("[");
            bool first = true;
            foreach (var s in seen) { if (!first) sb.Append(","); first = false; sb.Append(Json.Str(s)); }
            sb.Append("]");
        }
    }

    static class Json
    {
        public static string Num(double d)
        {
            if (double.IsNaN(d) || double.IsInfinity(d)) return "null";
            return d.ToString("R", CultureInfo.InvariantCulture);
        }

        public static string Str(string s)
        {
            if (s == null) return "null";
            var sb = new StringBuilder("\"");
            foreach (var c in s)
            {
                if (c == '"' || c == '\\') sb.Append('\\').Append(c);
                else if (c < 0x20) sb.Append("\\u").Append(((int)c).ToString("x4"));
                else sb.Append(c);
            }
            return sb.Append('"').ToString();
        }

        public static string Val(object v)
        {
            if (v == null) return "null";
            if (v is bool) return (bool)v ? "true" : "false";
            if (v is string) return Str((string)v);
            if (v is Enum) return Str(v.ToString());
            if (v is float) return Num((float)v);
            if (v is double) return Num((double)v);
            if (v is Vector2) { var q = (Vector2)v; return "[" + Num(q.x) + "," + Num(q.y) + "]"; }
            if (v is Vector3) { var q = (Vector3)v; return "[" + Num(q.x) + "," + Num(q.y) + "," + Num(q.z) + "]"; }
            if (v is IConvertible) return Num(Convert.ToDouble(v, CultureInfo.InvariantCulture));
            return Str(v.ToString());
        }
    }
}
