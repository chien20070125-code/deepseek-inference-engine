# NOTICE - ds-state

Nothing is ported from another project. The block/prefix-tree idea, the restore-point kinds and the resume
rule are this project's own design. The 128-bit hash in `src/key.rs` is written here (a folded-multiply
mixer, not cryptographic). No third-party crate is used.

Review addition: `src/sha256.rs` is SHA-256 written from FIPS 180-4 (public specification, constants from the
standard); no third-party code. Used for picture keys only.
