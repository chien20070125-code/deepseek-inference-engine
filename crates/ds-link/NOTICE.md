# NOTICE (ds-link)

Nothing was ported from another project's source. The crate uses no external crates.

Implemented from public specifications, with their published test vectors in the unit tests:

- SHA-256: FIPS 180-4 (vectors: NIST examples, one million "a").
- HMAC-SHA-256: RFC 2104 / RFC 4231 (test cases 1, 2, 6).
- AES-128 and GMAC: FIPS 197, NIST SP 800-38D, POLYVAL as in RFC 8452, appendix A (vectors: FIPS 197 C.1, RFC 8452 appendix A, the GCM specification's test case 1, two of NIST's gcmEncryptExtIV128, and three tags by OpenSSL 3.5.6).
- SipHash-2-4: Aumasson and Bernstein, "SipHash: a fast short-input PRF" (reference vectors for the empty message and the 15-byte message).
- bf16 packing: round to nearest even, checked against an integer reference and over all 65,536 bf16 patterns.
