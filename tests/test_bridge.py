"""BridgeClient against a fake in-process server (no game, no Unity)."""

import json
import socket
import threading

import pytest

from cuneural.bridge import BridgeClient, BridgeError


def _server(handler):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def run():
        conn, _ = srv.accept()
        with conn:
            f = conn.makefile("rwb")
            for line in f:
                reply = handler(line.decode().strip())
                if reply is None:
                    return
                f.write(reply.encode() + b"\n")
                f.flush()

    threading.Thread(target=run, daemon=True).start()
    return srv, srv.getsockname()[1]


def test_ping_and_state_roundtrip():
    frames = iter(range(10, 100))

    def h(cmd):
        if cmd == "ping":
            return json.dumps({"ok": True, "frame": next(frames)})
        return json.dumps({"ok": True, "frame": next(frames), "objects": {"Body": [{"x": 1.5}]}})

    srv, port = _server(h)
    with BridgeClient(port=port, timeout=2) as c:
        a = c.wait(timeout=5)
        b = c.call("state")
    srv.close()
    assert a["frame"] == 10 and b["frame"] == 11
    assert b["objects"]["Body"][0]["x"] == 1.5


def test_error_reply_raises():
    srv, port = _server(lambda cmd: json.dumps({"ok": False, "error": "main thread did not answer within 5s"}))
    with BridgeClient(port=port, timeout=2) as c, pytest.raises(BridgeError, match="did not answer"):
        c.call("ping")
    srv.close()


def test_closed_connection_and_bad_json_raise():
    srv, port = _server(lambda cmd: None)
    with BridgeClient(port=port, timeout=2) as c, pytest.raises(BridgeError, match="closed"):
        c.call("ping")
    srv.close()
    srv, port = _server(lambda cmd: "not json")
    with BridgeClient(port=port, timeout=2) as c, pytest.raises(BridgeError, match="invalid JSON"):
        c.call("ping")
    srv.close()


def test_unreachable_fails_closed():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    with pytest.raises(BridgeError):
        BridgeClient(port=port, timeout=0.5).wait(timeout=1.0, poll=0.2)


def test_public_summaries_hide_names_and_values():
    from cuneural.bridge import changed_field_counts, summarize_objects
    a = {"T": [{"secret_field": 1.0, "other": "x", "__name": "obj"}], "U": []}
    b = {"T": [{"secret_field": 2.0, "other": "x", "__name": "obj"}], "U": []}
    s = summarize_objects(a)
    assert s == {"T": {"instances": 1, "fields": 2}, "U": {"instances": 0, "fields": 0}}
    c = changed_field_counts(a, b)
    assert c["T"] == {"changed_values": 1, "instances_before": 1, "instances_after": 1}
    assert "secret_field" not in repr(s) + repr(c)


def test_get_state_roundtrip_v1_draft():
    state = {"player_found": True, "n_bodies": 1, "pos_x": 1.5, "pos_y": 0.6, "consciousness": None,
             "limbs": [{"name": "x", "broken": False}]}
    srv, port = _server(lambda cmd: json.dumps({"ok": True, "frame": 1, "schema": "cuneural.state.v1-draft",
                                                "state": state}))
    with BridgeClient(port=port, timeout=2) as c:
        r = c.call("get_state")
    srv.close()
    assert r["schema"] == "cuneural.state.v1-draft" and r["state"]["consciousness"] is None


def test_eof_disconnect_allows_next_call_to_reconnect_without_replay():
    srv=socket.socket()
    srv.bind(("127.0.0.1",0))
    srv.listen(2)
    srv.settimeout(3)
    received=[]
    def serve():
        for reply in (None,b'{"ok":true,"frame":42}\n'):
            conn,_=srv.accept()
            with conn:
                with conn.makefile("rb") as stream:
                    received.append(stream.readline())
                    if reply is not None:
                        conn.sendall(reply)
    worker=threading.Thread(target=serve,daemon=True)
    worker.start()
    try:
        with BridgeClient(port=srv.getsockname()[1],timeout=2) as client:
            with pytest.raises(BridgeError,match="closed"):
                client.call("get_state")
            assert client._sock is None
            assert client.call("ping")["frame"]==42
        worker.join(timeout=3)
        assert received==[b"get_state\n",b"ping\n"]
    finally:
        srv.close()
