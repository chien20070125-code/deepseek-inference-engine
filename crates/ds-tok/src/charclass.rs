//! Unicode character classes used by the pre-tokenizers.
//!
//! The classes `\p{L}`, `\p{M}`, `\p{N}`, `\p{P}`, `\p{S}` and `\s` come from `unicode_tables.rs`, which
//! `tools/gen_unicode.py` generates from the Python `regex` package (the engine the reference tokenizers
//! run on), so no Unicode crate is needed and the classes are the reference's own.

use crate::unicode_tables::{LATIN1, RANGES};

pub(crate) const L: u8 = 1;
pub(crate) const M: u8 = 2;
pub(crate) const N: u8 = 4;
pub(crate) const P: u8 = 8;
pub(crate) const S: u8 = 16;
pub(crate) const WS: u8 = 32;

/// Class bits of a character (0 when it is in none of the classes).
#[inline]
pub(crate) fn cls(c: char) -> u8 {
    let cp = c as u32;
    if cp < 256 {
        return LATIN1[cp as usize];
    }
    // binary search over the sorted disjoint ranges
    let mut lo = 0usize;
    let mut hi = RANGES.len();
    while lo < hi {
        let mid = (lo + hi) / 2;
        let (a, b, f) = RANGES[mid];
        if cp < a {
            hi = mid;
        } else if cp > b {
            lo = mid + 1;
        } else {
            return f;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_classes() {
        assert_eq!(cls('a'), L);
        assert_eq!(cls('7'), N);
        assert_eq!(cls(' '), WS);
        assert_eq!(cls('\n'), WS);
        assert_eq!(cls('!'), P);
        assert_eq!(cls('$'), S);
        assert_eq!(cls('\u{301}'), M);
        assert_eq!(cls('你'), L);
        assert_eq!(cls('\u{3000}'), WS);
        assert_eq!(cls('²'), N);
        assert_eq!(cls('\u{0}'), 0);
        assert_eq!(cls('\u{200D}'), 0);
        assert_eq!(cls('😀'), S);
    }
}

#[cfg(test)]
mod table_tests {
    use super::*;
    use crate::unicode_tables::RANGES;

    #[test]
    fn ranges_are_sorted_disjoint_and_above_latin1() {
        let mut prev_end = 0xFFu32;
        for &(a, b, f) in RANGES.iter() {
            assert!(a <= b, "range {a:X}..{b:X} is reversed");
            assert!(a > prev_end, "range {a:X}..{b:X} overlaps or is out of order");
            assert!(f != 0 && f < 64, "range {a:X} has class bits {f}");
            prev_end = b;
        }
        assert!(prev_end <= 0x10FFFF);
    }

    /// Coarse cross-check against the standard library's Unicode tables, independent of the Python `regex`
    /// source. The std tables are a newer Unicode version than the generated ones: the measured differences are
    /// 323 characters for `\p{N}` and 12,963 for "alphabetic but in none of L / M / N" (new Unicode 17 blocks such
    /// as U+3D000.., Khitan U+18B00.., plus Other_Alphabetic symbols like circled letters U+24B6..). A wrong table
    /// would differ in hundreds of thousands of places. White space must agree exactly.
    #[test]
    fn agrees_with_std_unicode_on_almost_every_character() {
        let (mut num_bad, mut ws_bad, mut alpha_bad, mut total) = (0u32, 0u32, 0u32, 0u32);
        for cp in 0..=0x10FFFFu32 {
            let Some(c) = char::from_u32(cp) else { continue };
            total += 1;
            let k = cls(c);
            if (k & N != 0) != c.is_numeric() {
                num_bad += 1;
            }
            // std White_Space is the \s of the `regex` package; the \x1c-\x1f of Python's `re` are not in it
            if (k & WS != 0) != c.is_whitespace() {
                ws_bad += 1;
            }
            // letters and marks together cover the std "alphabetic" property apart from a few Nl / Other_Alphabetic
            if c.is_alphabetic() && k & (L | M | N) == 0 {
                alpha_bad += 1;
            }
        }
        eprintln!("classes vs std over {total} chars: numeric differs {num_bad}, whitespace differs {ws_bad}, alphabetic not covered {alpha_bad}");
        assert!(num_bad < 400 && ws_bad == 0 && alpha_bad < 14_000);
    }
}
