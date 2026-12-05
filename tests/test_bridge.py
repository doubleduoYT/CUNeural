"""BridgeClient against a fake in-process server (no game, no Unity)."""

import json
import socket
import threading

import pytest

from cuneural.runtime.bridge import BridgeClient, BridgeError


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
