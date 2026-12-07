#!/usr/bin/env bash
# Rebuild and decrypt ENCB64 blobs from a job log: decrypt_log_blobs.sh job.log private_key.pem outdir
set -euo pipefail
log="$1"; key="$2"; out="$3"
mkdir -p "$out"
for f in private_diagnostics.key.enc private_diagnostics.tgz.enc; do
  grep -o "ENCB64 $f .*" "$log" | cut -d' ' -f3- | tr -d '\r\n' | base64 -d > "$out/$f"
done
openssl pkeyutl -decrypt -inkey "$key" -pkeyopt rsa_padding_mode:oaep -pkeyopt rsa_oaep_md:sha256 \
  -in "$out/private_diagnostics.key.enc" -out "$out/key.bin"
if ! openssl enc -d -aes-256-cbc -pbkdf2 -in "$out/private_diagnostics.tgz.enc" -pass file:"$out/key.bin" \
     -out "$out/private.tgz" 2>/dev/null; then
  # blobs made before the hex key: Windows openssl read the binary key only up to a 0x1A byte
  python3 -I - "$out/key.bin" "$out/private_diagnostics.tgz.enc" "$out/private.tgz" <<'PY'
import hashlib, sys
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
k = open(sys.argv[1], "rb").read(); d = open(sys.argv[2], "rb").read()
pw = k.split(b"\x1a")[0].replace(b"\r\n", b"\n").split(b"\n")[0]
dk = hashlib.pbkdf2_hmac("sha256", pw, d[8:16], 10000, 48)
dec = Cipher(algorithms.AES(dk[:32]), modes.CBC(dk[32:])).decryptor()
pt = dec.update(d[16:]) + dec.finalize()
pt = pt[:-pt[-1]]
assert pt[:2] == b"\x1f\x8b", "not decryptable"
open(sys.argv[3], "wb").write(pt)
PY
fi
tar xzf "$out/private.tgz" -C "$out"; rm -f "$out/private.tgz"
rm -f "$out/key.bin"
