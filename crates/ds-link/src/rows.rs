//! Rows of values on the wire: f32 (exact), or fp16 with a scale per row.

const _: () = assert!(cfg!(target_endian = "little"), "values travel as they lie in memory");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowFmt {
    F32 = 0,
    /// Every row: its scale (f32; 1 unless a value is too large for fp16, else a power of two), then its values divided by it.
    F16 = 1,
}

impl RowFmt {
    pub fn from_u8(v: u8) -> Option<RowFmt> {
        match v {
            0 => Some(RowFmt::F32),
            1 => Some(RowFmt::F16),
            _ => None,
        }
    }

    /// Bytes of a row of `n` values.
    pub fn row_bytes(self, n: usize) -> usize {
        match self {
            RowFmt::F32 => 4 * n,
            RowFmt::F16 => 4 + 2 * n,
        }
    }
}

/// Nearest fp16, ties to even; too large becomes infinite, and NaN stays one.
pub fn f32_to_f16(v: f32) -> u16 {
    let sign = (v.to_bits() >> 16) as u16 & 0x8000;
    let a = v.abs();
    if a.is_nan() {
        return sign | 0x7e00 | (a.to_bits() >> 13) as u16 & 0x3ff;
    }
    if a >= 65520.0 {
        return sign | 0x7c00;
    }
    if a < 6.103515625e-5 {
        return sign | (a * 16777216.0).round_ties_even() as u16; // units of 2^-24; the first normal value follows by itself
    }
    let b = a.to_bits() - (112 << 23);
    let (q, rest) = (b >> 13, b & 0x1fff);
    sign | (q + (rest > 0x1000 || rest == 0x1000 && q & 1 == 1) as u32) as u16
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = (h as u32 & 0x8000) << 16;
    let a = h as u32 & 0x7fff;
    let v = match a {
        0x7c00.. => f32::from_bits(0x7f80_0000 | (a & 0x3ff) << 13 | (if a > 0x7c00 { 1 << 22 } else { 0 })),
        0x400.. => f32::from_bits((a << 13) + (112 << 23)),
        _ => a as f32 / 16777216.0,
    };
    f32::from_bits(v.to_bits() | sign)
}

/// What a row is divided by: 1, or the power of two that brings its largest value below 60,000.
fn scale(most: f32) -> f32 {
    let r = most / 60000.0;
    if r <= 1.0 || !r.is_finite() {
        return 1.0;
    }
    f32::from_bits((r.to_bits() + 0x7f_ffff) & 0xff80_0000)
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use std::arch::x86_64::*;

    pub fn here() -> bool {
        is_x86_feature_detected!("avx") && is_x86_feature_detected!("f16c")
    }

    /// Largest magnitude of the values that are numbers.
    #[target_feature(enable = "avx,f16c")]
    pub fn most(v: &[f32]) -> f32 {
        let (sign, mut m) = (_mm256_set1_ps(-0.0), _mm256_setzero_ps());
        let c = v.chunks_exact(8);
        let rest = c.remainder().iter().fold(0f32, |m, x| m.max(x.abs()));
        for x in c {
            // SAFETY: eight values.
            m = _mm256_max_ps(_mm256_andnot_ps(sign, unsafe { _mm256_loadu_ps(x.as_ptr()) }), m);
        }
        let mut e = [0f32; 8];
        // SAFETY: room for eight.
        unsafe { _mm256_storeu_ps(e.as_mut_ptr(), m) };
        e.iter().fold(rest, |m, x| m.max(*x))
    }

    /// `to` gets two bytes for each value of `v`.
    #[target_feature(enable = "avx,f16c")]
    pub fn narrow(v: &[f32], s: f32, to: &mut [u8]) {
        let r = _mm256_set1_ps(1.0 / s);
        let (c, t) = (v.chunks_exact(8), to.chunks_exact_mut(16));
        for (x, y) in c.zip(t) {
            // SAFETY: eight values, sixteen bytes.
            unsafe { _mm_storeu_si128(y.as_mut_ptr().cast(), _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_mul_ps(_mm256_loadu_ps(x.as_ptr()), r))) }
        }
    }

    #[target_feature(enable = "avx,f16c")]
    pub fn widen(b: &[u8], s: f32, to: &mut [f32]) {
        let s = _mm256_set1_ps(s);
        for (x, y) in b.chunks_exact(16).zip(to.chunks_exact_mut(8)) {
            // SAFETY: sixteen bytes, eight values.
            unsafe { _mm256_storeu_ps(y.as_mut_ptr(), _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().cast())), s)) }
        }
    }
}

fn row_to_f16(v: &[f32], to: &mut [u8]) -> f32 {
    let mut done = 0;
    let s;
    #[cfg(target_arch = "x86_64")]
    if wide::here() {
        // SAFETY: the processor has both.
        unsafe {
            s = scale(wide::most(v));
            wide::narrow(v, s, to);
        }
        done = v.len() / 8 * 8;
    } else {
        s = scale(v.iter().fold(0f32, |m, x| m.max(x.abs())));
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        s = scale(v.iter().fold(0f32, |m, x| m.max(x.abs())));
    }
    for (x, y) in v[done..].iter().zip(to[2 * done..].chunks_exact_mut(2)) {
        y.copy_from_slice(&f32_to_f16(x / s).to_le_bytes());
    }
    s
}

fn row_to_f32(b: &[u8], s: f32, to: &mut [f32]) {
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if wide::here() {
        // SAFETY: the processor has both.
        unsafe { wide::widen(b, s, to) };
        done = to.len() / 8 * 8;
    }
    for (x, y) in b[2 * done..].chunks_exact(2).zip(&mut to[done..]) {
        *y = f16_to_f32(u16::from_le_bytes([x[0], x[1]])) * s;
    }
}

/// The values of a row as fp16 numbers, and what they were divided by.
pub fn to_halves(v: &[f32], to: &mut [u16]) -> f32 {
    assert_eq!(v.len(), to.len());
    // SAFETY: a u16 is two bytes.
    row_to_f16(v, unsafe { std::slice::from_raw_parts_mut(to.as_mut_ptr().cast::<u8>(), 2 * v.len()) })
}

/// Append rows of `n` values to `out`.
pub fn pack(src: &[f32], n: usize, fmt: RowFmt, out: &mut Vec<u8>) {
    match fmt {
        // SAFETY: any f32 is four bytes.
        RowFmt::F32 => out.extend_from_slice(unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), src.len() * 4) }),
        RowFmt::F16 => {
            for row in src.chunks(n.max(1)) {
                let at = out.len();
                out.resize(at + 4 + 2 * row.len(), 0);
                let s = row_to_f16(row, &mut out[at + 4..]);
                out[at..at + 4].copy_from_slice(&s.to_le_bytes());
            }
        }
    }
}

/// Decode `rows` rows of `n` values from `bytes`, which must hold just them, behind what `out` holds.
pub fn unpack(bytes: &[u8], rows: usize, n: usize, fmt: RowFmt, out: &mut Vec<f32>) -> Result<(), String> {
    if rows.checked_mul(fmt.row_bytes(n)) != Some(bytes.len()) {
        return Err(format!("rows: {} bytes for {rows} rows of {n} values, {fmt:?}", bytes.len()));
    }
    out.reserve(rows * n);
    match fmt {
        // SAFETY: room for that many more values, which any four bytes are.
        RowFmt::F32 => unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.as_mut_ptr().add(out.len()).cast::<u8>(), bytes.len());
            out.set_len(out.len() + rows * n);
        },
        RowFmt::F16 => {
            for row in bytes.chunks_exact(4 + 2 * n) {
                let at = out.len();
                out.resize(at + n, 0.0);
                row_to_f32(&row[4..], f32::from_le_bytes([row[0], row[1], row[2], row[3]]), &mut out[at..]);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    #[test]
    fn f32_pack_is_bit_exact_for_all_patterns() {
        let mut r = Rng(0x1234_5678_9abc_def1);
        let mut v: Vec<f32> = (0..100_000).map(|_| f32::from_bits(r.next() as u32)).collect();
        v.extend([0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MIN_POSITIVE, 1e-45, f32::MAX]);
        let mut b = vec![7u8]; // what follows need not be aligned
        pack(&v, 8, RowFmt::F32, &mut b);
        assert_eq!(b.len(), 1 + v.len() * 4);
        let mut o = Vec::new();
        unpack(&b[1..], v.len() / 8, 8, RowFmt::F32, &mut o).unwrap();
        assert!(v.iter().zip(&o).all(|(x, y)| x.to_bits() == y.to_bits()) && o.len() == v.len());
        assert!(unpack(&b[2..], v.len() / 8, 8, RowFmt::F32, &mut o).is_err());
        assert!(unpack(&[], usize::MAX, 1 << 40, RowFmt::F32, &mut o).is_err());
    }

    #[test]
    fn every_fp16_and_the_middle_between_two() {
        for h in 0..0x7c00u16 {
            let (v, up) = (f16_to_f32(h), if h + 1 < 0x7c00 { f16_to_f32(h + 1) } else { 65536.0 });
            assert_eq!((f32_to_f16(v), f32_to_f16(-v)), (h, h | 0x8000));
            assert_eq!((f32_to_f16((v + up) / 2.0), f32_to_f16(v + (up - v) * 0.25)), (h + (h & 1), h));
        }
        assert_eq!((f16_to_f32(1), f16_to_f32(0x400), f16_to_f32(0x3c00), f16_to_f32(0xfbff)), (2f32.powi(-24), 2f32.powi(-14), 1.0, -65504.0));
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan() && f16_to_f32(f32_to_f16(-1e9)) == f32::NEG_INFINITY);
    }

    /// Both ways of converting give the same bits, for lengths that are no multiple of eight too.
    #[test]
    fn fp16_rows_with_scales() {
        let mut r = Rng(7);
        let n = 5120 + 3;
        for (most, want) in [(4.0f32, 1.0f32), (59000.0, 1.0), (60001.0, 2.0), (1.0e6, 32.0), (3.0e9, 65536.0)] {
            let mut v: Vec<f32> = (0..2 * n).map(|_| ((r.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * most.min(50000.0)).collect();
            v[n + 77] = -most;
            let mut b = Vec::new();
            pack(&v, n, RowFmt::F16, &mut b);
            assert_eq!(b.len(), 2 * RowFmt::F16.row_bytes(n));
            let mut o = Vec::new();
            unpack(&b, 2, n, RowFmt::F16, &mut o).unwrap();
            for (k, s) in [(0, 1.0), (1, want)] {
                assert_eq!(b[k * (4 + 2 * n)..][..4], f32::to_le_bytes(s), "largest value {most}");
                for i in k * n..(k + 1) * n {
                    assert_eq!(o[i], f16_to_f32(f32_to_f16(v[i] / s)) * s, "value {} of row {k}", v[i]);
                    assert!((o[i] - v[i]).abs() <= v[i].abs() * 4.9e-4 + s * 3e-8);
                }
            }
        }
        let mut b = Vec::new();
        pack(&[f32::NAN, f32::INFINITY, 1.0, -2.0, 0.0, 0.5, 3.0, 4.0, f32::NAN], 9, RowFmt::F16, &mut b);
        let mut o = Vec::new();
        unpack(&b, 1, 9, RowFmt::F16, &mut o).unwrap();
        assert!(o[0].is_nan() && o[8].is_nan() && o[1..8] == [f32::INFINITY, 1.0, -2.0, 0.0, 0.5, 3.0, 4.0]);
        assert!(unpack(&b[1..], 1, 9, RowFmt::F16, &mut o).is_err());
    }
}
