#!/usr/bin/env python3
"""Read-only YouTube Live status: the broadcast (lifecycle) and the ingest stream (health), separately.

Needs OAuth (the YouTube Data API cannot read live status with an API key): environment variables
YT_OAUTH_CLIENT_ID, YT_OAUTH_CLIENT_SECRET, YT_OAUTH_REFRESH_TOKEN (scope youtube.readonly), kept
as repository secrets. Without them it prints "not configured" and exits 0.

Output (no secrets): for each of the channel's live streams, its status (active / inactive /
ready / error), health (good / ok / bad / noData), configuration issues, and whether it is the
stream our key feeds (compared by a hash of YT_STREAM_KEY, never printed); for each active or
upcoming broadcast, its life cycle (created / ready / testing / live / complete), the bound stream,
and the auto-start / auto-stop flags.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request

API = "https://www.googleapis.com/youtube/v3/"


def token() -> str | None:
    cid, sec, ref = (os.environ.get(k, "") for k in ("YT_OAUTH_CLIENT_ID", "YT_OAUTH_CLIENT_SECRET",
                                                     "YT_OAUTH_REFRESH_TOKEN"))
    if not (cid and sec and ref):
        return None
    data = urllib.parse.urlencode({"client_id": cid, "client_secret": sec, "refresh_token": ref,
                                   "grant_type": "refresh_token"}).encode()
    with urllib.request.urlopen("https://oauth2.googleapis.com/token", data=data, timeout=20) as r:
        return json.load(r)["access_token"]


def get(tok, path, **params):
    url = API + path + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:12] if s else ""


def main():
    try:
        tok = token()
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"youtube_api": "token error", "error": type(e).__name__}))
        return 0
    if not tok:
        print(json.dumps({"youtube_api": "not configured (needs YT_OAUTH_* secrets)"}))
        return 0
    key_h = h(os.environ.get("YT_STREAM_KEY", ""))
    out = {"youtube_api": "ok", "streams": [], "broadcasts": []}
    try:
        for s in get(tok, "liveStreams", part="status,cdn,snippet", mine="true", maxResults=10).get("items", []):
            st = s.get("status", {}); hs = st.get("healthStatus", {})
            name = (s.get("cdn", {}).get("ingestionInfo") or {}).get("streamName", "")
            out["streams"].append({
                "id": s.get("id"), "ours": bool(key_h) and h(name) == key_h,
                "status": st.get("streamStatus"), "health": hs.get("status"),
                "issues": [i.get("type") for i in hs.get("configurationIssues", [])][:8],
                "resolution": s.get("cdn", {}).get("resolution"), "frame_rate": s.get("cdn", {}).get("frameRate")})
        for status in ("active", "upcoming"):
            for b in get(tok, "liveBroadcasts", part="status,contentDetails,snippet", broadcastStatus=status,
                         maxResults=10).get("items", []):
                cd = b.get("contentDetails", {})
                out["broadcasts"].append({
                    "id": b.get("id"), "life_cycle": b.get("status", {}).get("lifeCycleStatus"),
                    "bound_stream": cd.get("boundStreamId"), "auto_start": cd.get("enableAutoStart"),
                    "auto_stop": cd.get("enableAutoStop"), "privacy": b.get("status", {}).get("privacyStatus")})
    except Exception as e:  # noqa: BLE001
        out["error"] = type(e).__name__ + ": " + str(getattr(e, "code", ""))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
