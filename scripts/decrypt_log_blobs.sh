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
openssl enc -d -aes-256-cbc -pbkdf2 -in "$out/private_diagnostics.tgz.enc" -pass file:"$out/key.bin" | tar xz -C "$out"
rm -f "$out/key.bin"
