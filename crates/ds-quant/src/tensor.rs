//! Row / expert access to 2-D and stacked 3-D quantised tensors.

use crate::{decode_and_dot, decode_blocks, QuantError, QuantFormat};

/// A borrowed view of a GGUF tensor's bytes as `experts x rows x k` (row length `k` is the fast
/// axis, GGUF `ne0`). A 2-D matrix is the case `experts == 1`.
///
/// Layout (GGUF / ggml): rows are packed with no padding; expert `e`, row `r` starts at byte
/// `(e * rows + r) * row_bytes` where `row_bytes = k / block_values * block_bytes`.
#[derive(Clone, Copy, Debug)]
pub struct TensorView<'a> {
    format: QuantFormat,
    data: &'a [u8],
    k: usize,
    rows: usize,
    experts: usize,
    row_bytes: usize,
}

impl<'a> TensorView<'a> {
    /// A 3-D expert tensor (GGUF dims `k x rows x experts`). `data` must be exactly the tensor's
    /// bytes; `k` must be a non-zero multiple of the format's block size.
    pub fn new(
        format: QuantFormat,
        data: &'a [u8],
        k: usize,
        rows: usize,
        experts: usize,
    ) -> Result<Self, QuantError> {
        if k == 0 {
            return Err(QuantError::ZeroRowLength);
        }
        let row_bytes = format.row_bytes(k)?;
        let expected = row_bytes
            .checked_mul(rows)
            .and_then(|v| v.checked_mul(experts))
            .ok_or(QuantError::Overflow)?;
        if data.len() != expected {
            return Err(QuantError::DataLength {
                expected,
                got: data.len(),
            });
        }
        Ok(TensorView {
            format,
            data,
            k,
            rows,
            experts,
            row_bytes,
        })
    }

    /// A 2-D matrix (GGUF dims `k x rows`).
    pub fn new_2d(format: QuantFormat, data: &'a [u8], k: usize, rows: usize) -> Result<Self, QuantError> {
        Self::new(format, data, k, rows, 1)
    }

    /// The format.
    pub fn format(&self) -> QuantFormat {
        self.format
    }

    /// Row length in values (GGUF `ne0`).
    pub fn k(&self) -> usize {
        self.k
    }

    /// Rows per expert (GGUF `ne1`).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of experts (GGUF `ne2`; 1 for a matrix).
    pub fn experts(&self) -> usize {
        self.experts
    }

    /// Bytes per row.
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Bytes per expert matrix.
    pub fn expert_bytes(&self) -> usize {
        self.row_bytes * self.rows
    }

    fn check_expert(&self, expert: usize) -> Result<(), QuantError> {
        if expert >= self.experts {
            return Err(QuantError::OutOfRange {
                what: "expert",
                index: expert,
                limit: self.experts,
            });
        }
        Ok(())
    }

    /// The bytes of rows `first .. first + n` of one expert.
    pub fn row_range_bytes(&self, expert: usize, first: usize, n: usize) -> Result<&'a [u8], QuantError> {
        self.check_expert(expert)?;
        let end = first.checked_add(n).ok_or(QuantError::Overflow)?;
        if end > self.rows {
            return Err(QuantError::OutOfRange {
                what: "row",
                index: end,
                limit: self.rows,
            });
        }
        let start = (expert * self.rows + first) * self.row_bytes;
        Ok(&self.data[start..start + n * self.row_bytes])
    }

    /// The bytes of one row.
    pub fn row(&self, expert: usize, row: usize) -> Result<&'a [u8], QuantError> {
        if row >= self.rows {
            return Err(QuantError::OutOfRange {
                what: "row",
                index: row,
                limit: self.rows,
            });
        }
        self.row_range_bytes(expert, row, 1)
    }

    /// The bytes of one expert's whole matrix.
    pub fn expert(&self, expert: usize) -> Result<&'a [u8], QuantError> {
        self.row_range_bytes(expert, 0, self.rows)
    }

    /// Decodes rows `first .. first + out.len() / k` of one expert into `out` (row-major).
    /// `out.len()` must be a multiple of `k`.
    pub fn decode_rows(&self, expert: usize, first: usize, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() % self.k != 0 {
            return Err(QuantError::OutputLength {
                expected: (out.len() / self.k + 1) * self.k,
                got: out.len(),
            });
        }
        let bytes = self.row_range_bytes(expert, first, out.len() / self.k)?;
        decode_blocks(self.format, bytes, out)
    }

    /// Decodes one row into `out` (`out.len() == k`).
    pub fn decode_row(&self, expert: usize, row: usize, out: &mut [f32]) -> Result<(), QuantError> {
        if out.len() != self.k {
            return Err(QuantError::OutputLength {
                expected: self.k,
                got: out.len(),
            });
        }
        decode_blocks(self.format, self.row(expert, row)?, out)
    }

    /// Decodes one expert's whole matrix (`rows * k` values, row-major) into a new vector.
    pub fn decode_expert(&self, expert: usize) -> Result<Vec<f32>, QuantError> {
        let bytes = self.expert(expert)?;
        let n = self.rows.checked_mul(self.k).ok_or(QuantError::Overflow)?;
        let mut out = vec![0.0f32; n];
        decode_blocks(self.format, bytes, &mut out)?;
        Ok(out)
    }

    /// [`decode_and_dot`] of one row with `x` (`x.len() == k`).
    pub fn dot_row(&self, expert: usize, row: usize, x: &[f32]) -> Result<f32, QuantError> {
        decode_and_dot(self.format, self.row(expert, row)?, x)
    }

    /// Reference mat-vec for one expert: `y[r] = dot(row r, x)` for every row
    /// (`y.len() == rows`, `x.len() == k`), each entry as [`decode_and_dot`].
    pub fn matvec(&self, expert: usize, x: &[f32], y: &mut [f32]) -> Result<(), QuantError> {
        if y.len() != self.rows {
            return Err(QuantError::OutputLength {
                expected: self.rows,
                got: y.len(),
            });
        }
        if x.len() != self.k {
            return Err(QuantError::VectorLength {
                expected: self.k,
                got: x.len(),
            });
        }
        self.check_expert(expert)?;
        for (r, v) in y.iter_mut().enumerate() {
            *v = self.dot_row(expert, r, x)?;
        }
        Ok(())
    }
}
