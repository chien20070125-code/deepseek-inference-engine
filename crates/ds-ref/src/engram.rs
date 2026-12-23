//! Engram ("PLE") hash of the n-gram ending at a position ( `impl_engram.inc:53-67`).

/// The hash tables of the Engram layers, from the GGUF metadata.
#[derive(Clone, Debug)]
pub struct EngramHash {
    /// Raw token id -> compressed id (`deepseek41.engram.token_map`).
    pub token_map: Vec<i32>,
    /// `[layer][ngram]` multipliers (`deepseek41.ple.layer_multipliers`).
    pub mult: Vec<u64>,
    /// Rows per hash head, `[layer * cols + col]` (`deepseek41.ple.head_vocab_sizes`).
    pub sizes: Vec<u64>,
    /// First absolute table row per hash head (`deepseek41.ple.head_offsets`).
    pub offsets: Vec<u64>,
    /// n-gram size (4).
    pub ngram: usize,
    /// Heads per n-gram size (8).
    pub heads: usize,
    /// Compressed id used for look-back past the sequence start (`token_map[pad_token_id]`).
    pub pad: i64,
    /// Raw id at the positions of a picture, if there can be pictures.
    pub picture: Option<u32>,
}

impl EngramHash {
    /// Columns (hash heads) per layer: `(ngram - 1) * heads` = 24.
    pub fn cols(&self) -> usize {
        (self.ngram - 1) * self.heads
    }

    /// Compressed id of a raw token (ids outside the map -> 0, `impl_engram.inc:7`).
    pub fn compress(&self, tok: u32) -> i64 {
        self.token_map.get(tok as usize).map(|&c| c as i64).unwrap_or(0)
    }

    /// Absolute table rows (`cols()` of them) for Engram layer index `li` (0 = first Engram layer) at position `p` of
    /// `tokens` (raw ids; positions `<= p` are read). The look-back stops at a picture ([`EngramHash::picture`]); a position of a picture itself
    /// has no rows, whatever this says.
    pub fn rows(&self, li: usize, tokens: &[u32], p: usize) -> Vec<u64> {
        self.rows_where(li, tokens, p, |q| self.picture == Some(tokens[q]))
    }

    /// V1: [`EngramHash::rows`] where `picture[q]` marks a position of a picture's span: the look-back stops there
    /// (`impl_engram.inc:5-8, 53-58`). A picture position itself has no rows; do not ask for it.
    pub fn rows_with_pictures(&self, li: usize, tokens: &[u32], p: usize, picture: &[bool]) -> Vec<u64> {
        self.rows_where(li, tokens, p, |q| picture.get(q) == Some(&true))
    }

    fn rows_where(&self, li: usize, tokens: &[u32], p: usize, picture: impl Fn(usize) -> bool) -> Vec<u64> {
        let cols = self.cols();
        let mut prod = vec![0u64; self.ngram];
        let mut blocked = false;
        for s in 0..self.ngram {
            blocked = blocked || p < s;
            // V1: a picture's position counts as -1
            let t = if blocked { self.pad } else if picture(p - s) { -1 } else { self.compress(tokens[p - s]) };
            if t < 0 {
                blocked = true;
            }
            let t = if blocked { self.pad } else { t };
            prod[s] = (t as u64).wrapping_mul(self.mult[li * self.ngram + if crate::ops::mutant() == 18 { self.ngram - 1 - s } else { s }]);
        }
        let mut out = vec![0u64; cols];
        let mut rolling = prod[0];
        for n in 1..self.ngram {
            rolling ^= prod[n];
            for h in 0..self.heads {
                let col = (n - 1) * self.heads + h;
                out[col] = rolling % self.sizes[li * cols + col] + self.offsets[li * cols + col];
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_hand() {
        // ngram 3, 1 head: cols 2. tokens map to themselves, pad 7.
        let h = EngramHash {
            token_map: (0..10).collect(),
            mult: vec![3, 5, 11],
            sizes: vec![13, 17],
            offsets: vec![0, 100],
            ngram: 3,
            heads: 1,
            pad: 7,
            picture: None,
        };
        // p = 0, tokens [2]: t = [2, pad 7, pad 7]; prod = [6, 35, 77]
        // n=1: rolling = 6 ^ 35 = 37 -> 37 % 13 = 11; n=2: 37 ^ 77 = 104 -> 104 % 17 = 2 -> + 100
        assert_eq!(h.rows(0, &[2], 0), vec![11, 102]);
        // p = 2, tokens [1, 4, 2]: t = [2, 4, 1]; prod = [6, 20, 11]; 6^20 = 18 -> 5; 18^11 = 25 -> 8 + 100
        assert_eq!(h.rows(0, &[1, 4, 2], 2), vec![5, 108]);
    }

    /// V1: a picture's position blocks the look-back like the start of the sequence does.
    #[test]
    fn picture_blocks_lookback() {
        let h = EngramHash { token_map: (0..10).collect(), mult: vec![3, 5, 11], sizes: vec![13, 17], offsets: vec![0, 100], ngram: 3, heads: 1, pad: 7, picture: Some(9) };
        // by the id that the positions of a picture have
        assert_eq!(h.rows(0, &[1, 9, 2], 2), h.rows(0, &[2], 0));
        // the token before is a picture's: the same rows as with nothing before
        assert_eq!(h.rows_with_pictures(0, &[1, 4, 2], 2, &[false, true, false]), h.rows(0, &[2], 0));
        // two back is a picture's: only the oldest of the three falls away
        assert_eq!(h.rows_with_pictures(0, &[1, 4, 2], 2, &[true]), h.rows(0, &[4, 2], 1));
        assert_eq!(h.rows_with_pictures(0, &[1, 4, 2], 2, &[]), h.rows(0, &[1, 4, 2], 2));
    }
}
