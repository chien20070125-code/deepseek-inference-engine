//! AES-128-GMAC (NIST SP 800-38D: AES-GCM with nothing to encrypt), incremental: the tag of every frame after the handshake.
//!
//! The sum is taken in the bit order of POLYVAL (RFC 8452, appendix A: GHASH(H, X..) = reverse(POLYVAL(H' = reverse(H) * x, reverse(X)..))),
//! where a product needs no shift. Two ways that give the same tags: 32 bytes at a time where the processor has AES, AVX2 and VPCLMULQDQ, and a
//! plain one.

/// S-box of AES, from the powers of 3 and their inverses.
const SBOX: [u8; 256] = {
    let (mut s, mut p, mut q) = ([0x63u8; 256], 1u8, 1u8);
    loop {
        p ^= p << 1 ^ (p >> 7) * 0x1b;
        q ^= q << 1;
        q ^= q << 2;
        q ^= q << 4;
        q ^= (q >> 7) * 9;
        s[p as usize] = q ^ q.rotate_left(1) ^ q.rotate_left(2) ^ q.rotate_left(3) ^ q.rotate_left(4) ^ 0x63;
        if p == 1 {
            break s;
        }
    }
};

type Rounds = [[u8; 16]; 11];

fn expand(key: &[u8; 16]) -> Rounds {
    let (mut k, mut rc) = ([*key; 11], 1u8);
    for r in 1..11 {
        let last = k[r - 1];
        for i in 0..16 {
            let s = if i < 4 { SBOX[last[12 + (i + 1) % 4] as usize] ^ if i == 0 { rc } else { 0 } } else { k[r][i - 4] };
            k[r][i] = last[i] ^ s;
        }
        rc = rc << 1 ^ (rc >> 7) * 0x1b;
    }
    k
}

fn aes(k: &Rounds, block: [u8; 16]) -> [u8; 16] {
    let mut s: [u8; 16] = std::array::from_fn(|i| block[i] ^ k[0][i]);
    for (r, k) in k.iter().enumerate().skip(1) {
        let t: [u8; 16] = std::array::from_fn(|i| SBOX[s[(i + 4 * (i % 4)) % 16] as usize]);
        let two = |v: u8| v << 1 ^ (v >> 7) * 0x1b;
        s = std::array::from_fn(|i| {
            let c = |j: usize| t[i / 4 * 4 + (i + j) % 4];
            k[i] ^ if r == 10 { t[i] } else { two(c(0) ^ c(1)) ^ c(1) ^ c(2) ^ c(3) }
        });
    }
    s
}

/// Product of two polynomials of 64 bits, in the same time for all of them.
fn mul64(a: u64, b: u64) -> u128 {
    (0..64).fold(0, |r, i| r ^ (a as u128) << i & ((b >> i & 1) as u128).wrapping_neg())
}

/// x^63 + x^62 + x^57: what the polynomial x^128 + x^127 + x^126 + x^121 + 1 has between 1 and x^128, divided by x^64.
const POLY: u64 = 0xc200_0000_0000_0000;

/// a * b / x^128.
fn dot(a: u128, b: u128) -> u128 {
    let (al, ah, bl, bh) = (a as u64, (a >> 64) as u64, b as u64, (b >> 64) as u64);
    let mid = mul64(al, bh) ^ mul64(ah, bl);
    let fold = |v: u128| v.rotate_left(64) ^ mul64(v as u64, POLY);
    fold(fold(mul64(al, bl) ^ mid << 64)) ^ mul64(ah, bh) ^ mid >> 64
}

/// Blocks that are summed up before their sum is reduced.
const WIDE: usize = 16;

/// A key, ready for use.
#[derive(Clone)]
pub struct Gmac {
    rounds: Rounds,
    /// Powers of the hash key, the 16th to the first.
    h: [u128; WIDE],
    wide: bool,
}

/// The sum of a message of which more may come.
#[derive(Clone, Default)]
pub struct Sum {
    y: u128,
    /// The last bytes, fewer than a block.
    rest: [u8; 16],
    len: u64,
}

/// Does the processor have what the fast way needs?
pub fn fast() -> bool {
    #[cfg(target_arch = "x86_64")]
    return is_x86_feature_detected!("aes") && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("pclmulqdq") && is_x86_feature_detected!("vpclmulqdq");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

impl Gmac {
    pub fn new(key: &[u8; 16]) -> Gmac {
        let wide = fast();
        let rounds = expand(key);
        let v = u128::from_be_bytes(aes(&rounds, [0; 16]));
        // times x
        let h1 = v << 1 ^ (v >> 127).wrapping_neg() & ((POLY as u128) << 64 | 1);
        let mut h = [h1; WIDE];
        for i in (0..WIDE - 1).rev() {
            h[i] = dot(h[i + 1], h1);
        }
        Gmac { rounds, h, wide }
    }

    fn blocks(&self, y: u128, d: &[u8]) -> u128 {
        #[cfg(target_arch = "x86_64")]
        if self.wide {
            // SAFETY: the processor has all of it.
            return unsafe { wide::blocks(&self.h, y, d) };
        }
        d.chunks_exact(16).fold(y, |y, b| dot(y ^ u128::from_be_bytes(b.try_into().unwrap()), self.h[WIDE - 1]))
    }

    /// The message goes on with `d`.
    pub fn add(&self, s: &mut Sum, mut d: &[u8]) {
        let have = s.len as usize % 16;
        s.len += d.len() as u64;
        if have > 0 {
            let n = d.len().min(16 - have);
            s.rest[have..have + n].copy_from_slice(&d[..n]);
            d = &d[n..];
            if have + n < 16 {
                return;
            }
            s.y = self.blocks(s.y, &s.rest);
        }
        let whole = d.len() / 16 * 16;
        s.y = self.blocks(s.y, &d[..whole]);
        s.rest[..d.len() - whole].copy_from_slice(&d[whole..]);
    }

    /// The tag of a message that is whole now. `number`: must be another one for every message of a key.
    pub fn tag(&self, mut s: Sum, number: u64) -> [u8; 16] {
        let mut nonce = [0; 12];
        nonce[4..].copy_from_slice(&number.to_be_bytes());
        self.tag_with(&mut s, nonce)
    }

    fn tag_with(&self, s: &mut Sum, nonce: [u8; 12]) -> [u8; 16] {
        let have = s.len as usize % 16;
        if have > 0 {
            s.rest[have..].fill(0);
            s.y = self.blocks(s.y, &s.rest);
        }
        let y = self.blocks(s.y, &((s.len as u128 * 8) << 64).to_be_bytes());
        let mut first = [0; 16];
        first[..12].copy_from_slice(&nonce);
        first[15] = 1;
        #[cfg(target_arch = "x86_64")]
        // SAFETY: the processor has AES.
        let mask = if self.wide { unsafe { wide::aes(&self.rounds, first) } } else { aes(&self.rounds, first) };
        #[cfg(not(target_arch = "x86_64"))]
        let mask = aes(&self.rounds, first);
        (y ^ u128::from_be_bytes(mask)).to_be_bytes()
    }
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::{Rounds, POLY, WIDE};
    use std::arch::x86_64::*;

    #[target_feature(enable = "aes")]
    pub fn aes(k: &Rounds, block: [u8; 16]) -> [u8; 16] {
        // SAFETY: 16 bytes each.
        unsafe {
            let k = |r: usize| _mm_loadu_si128(k[r].as_ptr().cast());
            let mut s = _mm_xor_si128(_mm_loadu_si128(block.as_ptr().cast()), k(0));
            for r in 1..10 {
                s = _mm_aesenc_si128(s, k(r));
            }
            let mut out = [0; 16];
            _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_aesenclast_si128(s, k(10)));
            out
        }
    }

    /// `super::dot` of `y` and the first block with the highest of as many powers as there are blocks, and so on: the products are added
    /// and reduced once for every 16 blocks.
    #[target_feature(enable = "avx2,pclmulqdq,vpclmulqdq")]
    pub fn blocks(h: &[u128; WIDE], y: u128, d: &[u8]) -> u128 {
        debug_assert!(d.len() % 16 == 0);
        let turn = _mm256_broadcastsi128_si256(_mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
        // SAFETY: a u128 is 16 bytes, here and at the end.
        let mut y: __m128i = unsafe { std::mem::transmute(y) };
        for part in d.chunks(16 * WIDE) {
            let n = part.len() / 16;
            let powers = h[WIDE - n..].as_ptr();
            let (mut lo, mut mid, mut hi) = (_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256());
            let mut first = _mm256_zextsi128_si256(y);
            let mut i = 0;
            while i < n {
                // SAFETY: two blocks and two powers, or one of each that are left.
                let (x, p) = unsafe {
                    let (x, p) = (part.as_ptr().add(16 * i), powers.add(i));
                    if i + 2 <= n {
                        (_mm256_loadu_si256(x.cast()), _mm256_loadu_si256(p.cast()))
                    } else {
                        (_mm256_zextsi128_si256(_mm_loadu_si128(x.cast())), _mm256_zextsi128_si256(_mm_loadu_si128(p.cast())))
                    }
                };
                let x = _mm256_xor_si256(_mm256_shuffle_epi8(x, turn), first);
                first = _mm256_setzero_si256();
                lo = _mm256_xor_si256(lo, _mm256_clmulepi64_epi128::<0x00>(x, p));
                hi = _mm256_xor_si256(hi, _mm256_clmulepi64_epi128::<0x11>(x, p));
                mid = _mm256_xor_si256(mid, _mm256_xor_si256(_mm256_clmulepi64_epi128::<0x10>(x, p), _mm256_clmulepi64_epi128::<0x01>(x, p)));
                i += 2;
            }
            let one = |v: __m256i| _mm_xor_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            let (lo, mid, hi) = (one(lo), one(mid), one(hi));
            let poly = _mm_set_epi64x(0, POLY as i64);
            let fold = |v: __m128i| _mm_xor_si128(_mm_shuffle_epi32::<0x4e>(v), _mm_clmulepi64_si128::<0x00>(v, poly));
            let low = fold(fold(_mm_xor_si128(lo, _mm_slli_si128::<8>(mid))));
            y = _mm_xor_si128(low, _mm_xor_si128(hi, _mm_srli_si128::<8>(mid)));
        }
        unsafe { std::mem::transmute(y) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex<const N: usize>(s: &str) -> [u8; N] {
        assert_eq!(s.len(), 2 * N);
        std::array::from_fn(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
    }

    /// Both ways, as far as the processor has them.
    fn ways(key: &[u8; 16]) -> Vec<Gmac> {
        let g = Gmac::new(key);
        let plain = Gmac { wide: false, ..g.clone() };
        if g.wide { vec![g, plain] } else { vec![plain] }
    }

    #[test]
    fn published_vectors() {
        // FIPS 197, appendix C.1
        let key = std::array::from_fn(|i| i as u8);
        let (block, want) = (hex("00112233445566778899aabbccddeeff"), hex::<16>("69c4e0d86a7b0430d8cdb78070b4c55a"));
        assert_eq!(aes(&expand(&key), block), want);
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("aes") {
            assert_eq!(unsafe { wide::aes(&expand(&key), block) }, want);
        }
        // RFC 8452, appendix A
        let n = |s| u128::from_le_bytes(hex(s));
        let h = n("25629347589242761d31f826ba4b757b");
        let y = dot(dot(n("4f4f95668c83dfb6401762bb2d01a262"), h) ^ n("d1a24ddd2721d006bbe45f20d3c9f362"), h);
        assert_eq!(y, n("f7a3b47b846119fae5b7866cf5e5b77e"));
        // GCM specification, test case 1, and two of NIST's gcmEncryptExtIV128 with nothing to encrypt
        for (key, nonce, text, tag) in [
            ("00000000000000000000000000000000", "000000000000000000000000", "", "58e2fccefa7e3061367f1d57a4e7455a"),
            ("77be63708971c4e240d1cb79e8d77feb", "e0e00f19fed7ba0136a797f3", "7a43ec1d9c0a5a78a0b16533a6213cab", "209fcc8d3675ed938e9c7166709dd946"),
            ("7680c5d3ca6154758e510f4d25b98820", "f8f105f9c3df4965780321f8", "c94c410194c765e3dcc7964379758ed3", "94dca8edfcf90bb74b153c8d48a17930"),
        ] {
            for g in ways(&hex(key)) {
                let mut s = Sum::default();
                if !text.is_empty() {
                    g.add(&mut s, &hex::<16>(text));
                }
                assert_eq!(g.tag_with(&mut s, hex(nonce)), hex::<16>(tag), "wide {}", g.wide);
            }
        }
    }

    #[test]
    fn both_ways_agree_in_any_pieces() {
        let key = std::array::from_fn(|i| (i * 7 + 1) as u8);
        let text: Vec<u8> = (0..5000u32).map(|i| (i * 31 % 251) as u8).collect();
        let all = ways(&key);
        // by OpenSSL 3.5.6: openssl mac -cipher AES-128-GCM -macopt hexkey:.. -macopt hexiv:00000000000000000000004d GMAC
        for (n, tag) in [(24, "09acacc62d463cd6a2d6cb388c68f8e6"), (1000, "cb1b826d7ed7b7dbca45ba2b9f7e14f8"), (5000, "2a6ccebe754f7a7b802a16f5c20ab668")] {
            let mut s = Sum::default();
            all[0].add(&mut s, &text[..n]);
            assert_eq!(all[0].tag(s, 77), hex::<16>(tag));
        }
        for n in (0..70).chain([127, 128, 129, 255, 256, 257, 511, 512, 513, 1000, 4096, 5000]) {
            let whole = |g: &Gmac| {
                let mut s = Sum::default();
                g.add(&mut s, &text[..n]);
                g.tag(s, 77)
            };
            let want = whole(&all[0]);
            for g in &all {
                assert_eq!(whole(g), want, "{n} bytes");
                for piece in [1usize, 3, 15, 16, 17, 24, 100, 300] {
                    let mut s = Sum::default();
                    text[..n].chunks(piece).for_each(|p| g.add(&mut s, p));
                    assert_eq!(g.tag(s, 77), want, "{n} bytes in pieces of {piece}");
                }
            }
        }
    }
}
