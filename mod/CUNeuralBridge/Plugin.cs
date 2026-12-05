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
using UnityEngine;

namespace CUNeural.Bridge
{
    [BepInPlugin("org.cuneural.bridge", "CUNeural Bridge", "0.1.0")]
    public class Plugin : BaseUnityPlugin
    {
        class Request { public string Cmd; public string Reply; public ManualResetEvent Done = new ManualResetEvent(false); }

        readonly Queue<Request> _queue = new Queue<Request>();
        readonly object _lock = new object();
        Thread _server;
        volatile bool _running;
        int _port = 47800;
        string[] _watch = { "Body", "Limb", "PlayerCamera", "PreRunScript" };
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
            }
        }

        void OnDestroy() { _running = false; }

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
                    var t = new Thread(() => Handle(client)) { IsBackground = true };
                    t.Start();
                }
            }
            catch (Exception e) { Logger.LogError("bridge server stopped: " + e); }
            finally { if (listener != null) listener.Stop(); }
        }

        void Handle(TcpClient client)
        {
            using (client)
            using (var stream = client.GetStream())
            {
                var reader = new System.IO.StreamReader(stream, Encoding.UTF8);
                var writer = new System.IO.StreamWriter(stream, new UTF8Encoding(false)) { AutoFlush = true, NewLine = "\n" };
                string line;
                while (_running && (line = reader.ReadLine()) != null)
                {
                    var req = new Request { Cmd = line.Trim() };
                    lock (_lock) _queue.Enqueue(req);
                    // Answered on the main thread in Update(); time out if the game loop is stalled.
                    if (!req.Done.WaitOne(5000)) { writer.WriteLine("{\"ok\":false,\"error\":\"main thread did not answer within 5s\"}"); continue; }
                    writer.WriteLine(req.Reply);
                }
            }
        }

        // ---- main thread ------------------------------------------------------
        float _nextBeat;
        int _beats;

        void Update()
        {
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
