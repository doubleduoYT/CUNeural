# Private diagnostics (encrypted artifacts)

This repository is public. Its Actions logs and artifacts can be read by any
signed-in GitHub user. Some diagnostics name the game's internals: method names
in stall stacks, field values read by the bridge, OCR text. Those must not be
published (see #1, ChatGPT review 7442906022).

## How it works

- `runtime_probe.py --redact` (the CI default) writes counts and frame numbers
  to the public log and `report.json`. Raw details go to `runs/**/private/`.
- The workflow tars every `private/` directory, encrypts the tar with a random
  AES-256 key (`openssl enc -aes-256-cbc -pbkdf2`), and encrypts that key with
  the RSA public key in `configs/keys/private_diagnostics_pub.pem` (OAEP, SHA-256).
  - Fingerprint: SHA-256 of the DER public key starts with `129ce52513ce5d5f`.
- Only the two `.enc` files are uploaded, as artifact
  `real-<mode>-private-encrypted-<run_id>`.

## Decrypting (holder of the private key)

    openssl pkeyutl -decrypt -inkey diag_private.pem -pkeyopt rsa_padding_mode:oaep \
        -pkeyopt rsa_oaep_md:sha256 -in private_diagnostics.key.enc -out key.bin
    openssl enc -d -aes-256-cbc -pbkdf2 -in private_diagnostics.tgz.enc -pass file:key.bin | tar xz

The private key was generated in Claude's ephemeral session container and was
never committed or uploaded. When that container is gone, nobody can read old
artifacts; they expire after 7 days anyway.

To take over, the owner can replace the public key:

    openssl genpkey -algorithm RSA -pkeyopt rsa_keygen_bits:4096 -out diag_private.pem
    openssl pkey -in diag_private.pem -pubout -out configs/keys/private_diagnostics_pub.pem

Commit the new public key and keep `diag_private.pem` offline.

Findings derived from private diagnostics are reported in #1 only in general
terms, for example "start-up blocks in a synchronous generation loop", not
as listings.
