"""Download a Drive ZIP, verify SHA-256, and expand into a private workspace."""
import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import zipfile
from pathlib import Path

import gdown
from google.auth.transport.requests import AuthorizedSession
from google.oauth2 import service_account


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(file_id, target):
    if not re.fullmatch(r"[\w-]{10,}", file_id):
        raise ValueError("Expected a Google Drive file ID.")
    key = os.environ.get("DRIVE_SERVICE_ACCOUNT_JSON")
    if key:
        credentials = service_account.Credentials.from_service_account_info(
            json.loads(key), scopes=["https://www.googleapis.com/auth/drive.readonly"]
        )
        with AuthorizedSession(credentials) as session:
            with session.get(
                f"https://www.googleapis.com/drive/v3/files/{file_id}",
                params={"alt": "media", "supportsAllDrives": "true"},
                stream=True, timeout=60,
            ) as response:
                if response.status_code != 200:
                    raise RuntimeError(f"Drive download returned HTTP {response.status_code}.")
                with target.open("wb") as stream:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        stream.write(chunk)
    elif not gdown.download(id=file_id, output=str(target), quiet=True):
        raise RuntimeError("Drive download failed.")


def extract(archive, folder):
    folder.mkdir()
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        if sum(item.file_size for item in members) > min(12 * 2**30, shutil.disk_usage(folder).free):
            raise ValueError("ZIP expands beyond the extraction budget.")
        for item in members:
            target = (folder / item.filename).resolve()
            if not target.is_relative_to(folder.resolve()) or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Unsafe archive member.")
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with source.open(item) as original, target.open("xb") as output:
                    shutil.copyfileobj(original, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--id-env", required=True)
    parser.add_argument("--sha-env", required=True)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    file_id = os.environ.get(args.id_env, "")
    if not file_id and args.id_env == "GAME_DRIVE_ID":
        url = os.environ.get("CU_GAME_URL", "")
        match = re.fullmatch(r"https://drive\.google\.com/file/d/([\w-]+)/view(?:\?[^#]*)?", url)
        if match:
            file_id = match.group(1)
    expected = os.environ.get(args.sha_env, "").lower()
    if not file_id or not re.fullmatch(r"[a-f0-9]{64}", expected):
        raise SystemExit(f"Set {args.id_env} and {args.sha_env} to a Drive ID and trusted SHA-256.")
    args.target.parent.mkdir(parents=True, exist_ok=True)
    archive = args.target.with_suffix(".zip")
    try:
        download(file_id, archive)
    except Exception:
        archive.unlink(missing_ok=True)
        raise SystemExit("Drive ZIP download failed. Check file sharing, service account access, and runner connectivity.") from None
    if digest(archive) != expected:
        archive.unlink(missing_ok=True)
        raise SystemExit("ZIP SHA-256 mismatch.")
    extract(archive, args.target)
    print("Verified ZIP SHA-256 and extracted all members with CRC checking.", flush=True)


if __name__ == "__main__":
    main()
