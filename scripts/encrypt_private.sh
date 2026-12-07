#!/usr/bin/env bash
# Encrypt every private/ directory under $1 into $1/private_diagnostics.{tgz,key}.enc
# (AES-256-CBC/PBKDF2 data key, RSA-OAEP-SHA256 wrapped). See docs/runtime/private-diagnostics.md.
set -euo pipefail
root="$1"; pub="$2"
cd "$root"
dirs=$(find . -type d -name private | sort)
[ -n "$dirs" ] || { echo "no private diagnostics"; exit 0; }
# relative temp dir: native Windows openssl cannot open MSYS /tmp paths
tmp=".enc_tmp_$$"
mkdir -p "$tmp"
trap 'rm -rf "$tmp"' EXIT
tar czf "$tmp/private.tgz" $dirs
# hex text key: Windows openssl reads a binary pass file in text mode and stops at a 0x1A byte,
# so a binary key could be read differently on Windows (encrypt) and Linux (decrypt)
openssl rand -hex -out "$tmp/key.bin" 32
openssl enc -aes-256-cbc -pbkdf2 -salt -in "$tmp/private.tgz" -out private_diagnostics.tgz.enc -pass file:"$tmp/key.bin"
openssl pkeyutl -encrypt -pubin -inkey "$pub" -pkeyopt rsa_padding_mode:oaep -pkeyopt rsa_oaep_md:sha256 \
  -in "$tmp/key.bin" -out private_diagnostics.key.enc
ls -la private_diagnostics.*
# Optional: also print the (encrypted, unreadable without the private key) blobs to the job
# log as base64, for readers whose network cannot reach the artifact blob storage.
if [ "${PRINT_ENCRYPTED:-0}" = 1 ]; then
  for f in private_diagnostics.key.enc private_diagnostics.tgz.enc; do
    echo "ENCB64-BEGIN $f $(wc -c < "$f")"
    base64 -w 4000 "$f" | sed "s/^/ENCB64 $f /"
    echo "ENCB64-END $f"
  done
fi
