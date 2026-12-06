"""Client for the CUNeural BepInEx bridge plugin (mod/CUNeuralBridge).

The plugin runs inside the game (runner-local copy only) and answers one JSON
line per command line on 127.0.0.1. Nothing here trusts the bridge blindly:
every call has a timeout, and callers must treat ``BridgeError`` as "no
verified signal" (fail closed), never as a default value.
"""

from __future__ import annotations

import json
import socket
import time
from typing import Optional

DEFAULT_PORT = 47800


class BridgeError(RuntimeError):
    """The bridge is unreachable, timed out, or returned an error."""


class BridgeClient:
    def __init__(self, host: str = "127.0.0.1", port: int = DEFAULT_PORT, timeout: float = 8.0):
        self.host, self.port, self.timeout = host, port, timeout
        self._sock: Optional[socket.socket] = None
        self._buf = b""

    def connect(self) -> "BridgeClient":
        self.close()
        try:
            self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        except OSError as e:
            raise BridgeError(f"cannot connect to bridge on {self.host}:{self.port}: {e}") from e
        self._buf = b""
        return self

    def wait(self, timeout: float = 60.0, poll: float = 1.0, cmd: str = "ping") -> dict:
        """Connect and send ``cmd`` until the bridge answers or ``timeout`` passes.

        ``cmd="alive"`` is answered by the plugin's network thread without the Unity
        main thread, so it separates "socket dead" from "main loop not ticking".
        """
        deadline, last = time.monotonic() + timeout, None
        while time.monotonic() < deadline:
            try:
                return self.connect().call(cmd)
            except BridgeError as e:
                last = e
                self.close()
                time.sleep(poll)
        raise BridgeError(f"bridge did not answer within {timeout}s: {last}")

    def call(self, cmd: str) -> dict:
        if "\n" in cmd:
            raise ValueError("command must be one line")
        if self._sock is None:
            self.connect()
        try:
            self._sock.sendall(cmd.encode() + b"\n")
            while b"\n" not in self._buf:
                chunk = self._sock.recv(1 << 16)
                if not chunk:
                    self.close()
                    raise BridgeError("bridge closed the connection")
                self._buf += chunk
        except OSError as e:
            self.close()
            raise BridgeError(f"bridge I/O failed: {e}") from e
        line, self._buf = self._buf.split(b"\n", 1)
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as e:
            raise BridgeError(f"bridge sent invalid JSON: {line[:200]!r}") from e
        if not msg.get("ok"):
            raise BridgeError(f"bridge error for {cmd!r}: {msg.get('error')}")
        return msg

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# -- public-safe summaries ----------------------------------------------------
# Raw bridge output (field names and values of a proprietary game) must not go
# to public logs or artifacts. These reduce it to counts that still answer
# "is the loop alive / are the objects there / does state change".

def summarize_objects(objects: Optional[dict]) -> dict:
    out = {}
    for tname, insts in (objects or {}).items():
        insts = insts or []
        fields = {k for i in insts for k in i if not k.startswith("__")}
        out[tname] = {"instances": len(insts), "fields": len(fields)}
    return out


def changed_field_counts(a: Optional[dict], b: Optional[dict]) -> dict:
    """Per watched type: how many (instance, field) values differ between two snapshots."""
    out = {}
    for tname in sorted(set(a or {}) | set(b or {})):
        ia, ib = (a or {}).get(tname) or [], (b or {}).get(tname) or []
        n = sum(1 for x, y in zip(ia, ib) for k in x if not k.startswith("__") and x.get(k) != y.get(k))
        out[tname] = {"changed_values": n, "instances_before": len(ia), "instances_after": len(ib)}
    return out
