//! The tensor table entry.

use crate::error::{Error, Result};
use crate::types::GgmlType;
use std::ops::Range;

/// One tensor of a set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    /// Tensor name, for example `blk.3.ffn_up_exps.weight`.
    pub name: String,
    /// Element type (unknown numbers are kept).
    pub ty: GgmlType,
    /// Dimensions in GGUF order: `dims[0]` is the fast axis (the row length K).
    /// `5120x2304x384` = K 5120, 2304 rows, 384 experts.
    pub dims: Vec<u64>,
    /// Index into [`GgufSet::shards`](crate::GgufSet::shards).
    pub shard: usize,
    /// Absolute byte offset of the tensor data inside its shard file.
    pub offset: u64,
    /// Length of the data in bytes. For known types this equals the size the type and shape need
    /// (checked at open time); for unknown types it is the distance to the next tensor (or end of file).
    pub len: u64,
    /// Product of `dims`.
    pub n_elements: u64,
}

impl TensorInfo {
    /// Bytes of one row (`dims[0]` values); `None` for unknown types.
    pub fn row_bytes(&self) -> Option<u64> {
        self.ty.row_bytes(*self.dims.first()?)
    }

    /// Number of rows: the product of all dims except the first.
    pub fn n_rows(&self) -> u64 {
        self.dims.iter().skip(1).product()
    }

    /// Number of experts if this is a 3-D tensor (`dims[2]`).
    pub fn n_experts(&self) -> Option<u64> {
        if self.dims.len() == 3 {
            Some(self.dims[2])
        } else {
            None
        }
    }

    /// Bytes of one expert's matrix (`len / n_experts`).
    pub fn expert_len(&self) -> Result<u64> {
        let n = self.n_experts().ok_or_else(|| Error::NotExpertTensor { tensor: self.name.clone(), dims: self.dims.clone() })?;
        if n == 0 || self.len % n != 0 {
            return Err(Error::ExpertSplit { tensor: self.name.clone(), len: self.len, count: n });
        }
        Ok(self.len / n)
    }

    /// Byte range of expert `e` *inside the tensor* (0-based from the tensor start).
    /// Add [`TensorInfo::offset`] for the file position, or pass `e` to
    /// [`GgufSet::read_expert_into`](crate::GgufSet::read_expert_into).
    pub fn expert_range(&self, e: u64) -> Result<Range<u64>> {
        let per = self.expert_len()?;
        let n = self.n_experts().unwrap_or(0);
        if e >= n {
            return Err(Error::ExpertIndex { tensor: self.name.clone(), index: e, count: n });
        }
        Ok(e * per..(e + 1) * per)
    }

    /// Byte range of expert `e` as absolute positions in the shard file.
    pub fn expert_file_range(&self, e: u64) -> Result<Range<u64>> {
        let r = self.expert_range(e)?;
        let over = || Error::OutOfRange { what: format!("file offset of expert {} of '{}' overflows", e, self.name) };
        Ok(self.offset.checked_add(r.start).ok_or_else(over)?..self.offset.checked_add(r.end).ok_or_else(over)?)
    }

    /// Dims as `"5120x2304x384"`.
    pub fn dims_string(&self) -> String {
        self.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x")
    }
}
