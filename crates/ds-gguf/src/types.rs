//! ggml tensor element types and their block layouts.

use std::fmt;

/// A ggml tensor type. Type numbers this crate does not know are kept in
/// [`GgmlType::Unknown`] (tensors of such a type can still be listed and read as raw bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[allow(missing_docs)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
    Tq1_0,
    Tq2_0,
    /// 39, used by the DSpark draft model's experts.
    Mxfp4,
    /// 40.
    Nvfp4,
    /// A type number this crate has no layout for.
    Unknown(u32),
}

// (variant, id, name, values per block, bytes per block)
const TABLE: &[(GgmlType, u32, &str, u64, u64)] = &[
    (GgmlType::F32, 0, "F32", 1, 4),
    (GgmlType::F16, 1, "F16", 1, 2),
    (GgmlType::Q4_0, 2, "Q4_0", 32, 18),
    (GgmlType::Q4_1, 3, "Q4_1", 32, 20),
    (GgmlType::Q5_0, 6, "Q5_0", 32, 22),
    (GgmlType::Q5_1, 7, "Q5_1", 32, 24),
    (GgmlType::Q8_0, 8, "Q8_0", 32, 34),
    (GgmlType::Q8_1, 9, "Q8_1", 32, 36),
    (GgmlType::Q2K, 10, "Q2_K", 256, 84),
    (GgmlType::Q3K, 11, "Q3_K", 256, 110),
    (GgmlType::Q4K, 12, "Q4_K", 256, 144),
    (GgmlType::Q5K, 13, "Q5_K", 256, 176),
    (GgmlType::Q6K, 14, "Q6_K", 256, 210),
    (GgmlType::Q8K, 15, "Q8_K", 256, 292),
    (GgmlType::Iq2Xxs, 16, "IQ2_XXS", 256, 66),
    (GgmlType::Iq2Xs, 17, "IQ2_XS", 256, 74),
    (GgmlType::Iq3Xxs, 18, "IQ3_XXS", 256, 98),
    (GgmlType::Iq1S, 19, "IQ1_S", 256, 50),
    (GgmlType::Iq4Nl, 20, "IQ4_NL", 32, 18),
    (GgmlType::Iq3S, 21, "IQ3_S", 256, 110),
    (GgmlType::Iq2S, 22, "IQ2_S", 256, 82),
    (GgmlType::Iq4Xs, 23, "IQ4_XS", 256, 136),
    (GgmlType::I8, 24, "I8", 1, 1),
    (GgmlType::I16, 25, "I16", 1, 2),
    (GgmlType::I32, 26, "I32", 1, 4),
    (GgmlType::I64, 27, "I64", 1, 8),
    (GgmlType::F64, 28, "F64", 1, 8),
    (GgmlType::Iq1M, 29, "IQ1_M", 256, 56),
    (GgmlType::Bf16, 30, "BF16", 1, 2),
    (GgmlType::Tq1_0, 34, "TQ1_0", 256, 54),
    (GgmlType::Tq2_0, 35, "TQ2_0", 256, 66),
    (GgmlType::Mxfp4, 39, "MXFP4", 32, 17),
    (GgmlType::Nvfp4, 40, "NVFP4", 64, 36),
];

impl GgmlType {
    /// Map a GGUF type number to a type; unknown numbers are kept.
    pub fn from_id(id: u32) -> GgmlType {
        TABLE.iter().find(|e| e.1 == id).map(|e| e.0).unwrap_or(GgmlType::Unknown(id))
    }

    /// The GGUF type number.
    pub fn id(self) -> u32 {
        match self {
            GgmlType::Unknown(n) => n,
            t => TABLE.iter().find(|e| e.0 == t).map(|e| e.1).unwrap_or(u32::MAX),
        }
    }

    fn entry(self) -> Option<&'static (GgmlType, u32, &'static str, u64, u64)> {
        TABLE.iter().find(|e| e.0 == self)
    }

    /// ggml's name ("IQ2_XXS", "MXFP4", ...); `T<n>` for unknown numbers.
    pub fn name(self) -> String {
        match self.entry() {
            Some(e) => e.2.to_string(),
            None => format!("T{}", self.id()),
        }
    }

    /// Number of values in one quantisation block (1 for plain float/int types); `None` if unknown.
    pub fn block_values(self) -> Option<u64> {
        self.entry().map(|e| e.3)
    }

    /// Bytes of one block; `None` if the type is unknown.
    pub fn block_bytes(self) -> Option<u64> {
        self.entry().map(|e| e.4)
    }

    /// Bytes of a row of `k` values (`k` must be a multiple of the block size); `None` if the type is
    /// unknown or `k` is not a multiple.
    pub fn row_bytes(self, k: u64) -> Option<u64> {
        let (bv, bb) = (self.block_values()?, self.block_bytes()?);
        if k % bv != 0 {
            return None;
        }
        (k / bv).checked_mul(bb)
    }

    /// True if the block layout is known.
    pub fn is_known(self) -> bool {
        !matches!(self, GgmlType::Unknown(_))
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_round_trip_and_unknown_kept() {
        for e in TABLE {
            assert_eq!(GgmlType::from_id(e.1), e.0);
            assert_eq!(e.0.id(), e.1);
        }
        let u = GgmlType::from_id(77);
        assert_eq!(u, GgmlType::Unknown(77));
        assert_eq!(u.id(), 77);
        assert_eq!(u.name(), "T77");
        assert_eq!(u.row_bytes(256), None);
        assert!(!u.is_known());
    }

    #[test]
    fn mxfp4_is_39() {
        assert_eq!(GgmlType::from_id(39), GgmlType::Mxfp4);
        assert_eq!(GgmlType::Mxfp4.row_bytes(5120), Some(2720)); // 5120/32*17
    }

    #[test]
    fn row_bytes_from_quant_formats_doc() {
        // numbers derived from the byte counts of model files
        assert_eq!(GgmlType::Iq1M.row_bytes(5120), Some(1120));
        assert_eq!(GgmlType::Iq1M.row_bytes(2304), Some(504));
        assert_eq!(GgmlType::Iq2Xxs.row_bytes(5120), Some(1320));
        assert_eq!(GgmlType::Iq2Xxs.row_bytes(2304), Some(594));
        assert_eq!(GgmlType::Iq2Xs.row_bytes(5120), Some(1480));
        assert_eq!(GgmlType::Iq4Nl.row_bytes(256), Some(144));
        assert_eq!(GgmlType::Q8_0.row_bytes(33), None);
    }
}
