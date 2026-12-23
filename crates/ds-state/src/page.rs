//! KV payloads are opaque byte pages behind traits. The engine will implement them over GPU memory;
//! tests and the replay simulator use `fake`.

use std::any::Any;
use std::sync::Arc;

/// An opaque payload (restore-point state: rings, compressor partials, ...).
pub trait Blob: Send + Sync + std::fmt::Debug {
    fn bytes(&self) -> usize;
    /// Serialise (for persistence).
    fn encode(&self, out: &mut Vec<u8>);
    /// For the one who made it, to get it back.
    fn as_any(&self) -> &dyn Any;
}

/// KV rows for a contiguous run of positions. `slice` gives a sub-run (a view or a copy).
pub trait KvPage: Blob {
    fn rows(&self) -> usize;
    /// Rows `[from, to)` of this page, `0 <= from < to <= rows()`.
    fn slice(&self, from: usize, to: usize) -> Arc<dyn KvPage>;
}

/// Rebuilds payloads from persisted bytes.
pub trait PageCodec: Send + Sync {
    fn decode_page(&self, rows: usize, bytes: &[u8]) -> Option<Arc<dyn KvPage>>;
    fn decode_blob(&self, bytes: &[u8]) -> Option<Arc<dyn Blob>>;
}

pub mod fake {
    //! Fake payloads. A page row is `row_bytes` bytes whose first 8 bytes are a hash of the whole unit
    //! prefix up to and including that row, so a test can check that every row the store hands back
    //! belongs to the prefix being resumed (KV is causal).
    use super::*;
    use crate::key::Hasher128;
    use crate::key::Key128;
    use crate::unit::Unit;

    pub const MIN_ROW: usize = 8;

    #[derive(Debug, Clone)]
    pub struct FakePage {
        pub row_bytes: usize,
        pub data: Vec<u8>,
    }
    impl FakePage {
        pub fn row_hash(&self, i: usize) -> u64 {
            let mut x = [0u8; 8];
            x.copy_from_slice(&self.data[i * self.row_bytes..i * self.row_bytes + 8]);
            u64::from_le_bytes(x)
        }
    }
    impl Blob for FakePage {
        fn bytes(&self) -> usize {
            self.data.len()
        }
        fn encode(&self, out: &mut Vec<u8>) {
            out.extend_from_slice(&(self.row_bytes as u32).to_le_bytes());
            out.extend_from_slice(&self.data);
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }
    impl KvPage for FakePage {
        fn rows(&self) -> usize {
            self.data.len() / self.row_bytes
        }
        fn slice(&self, from: usize, to: usize) -> Arc<dyn KvPage> {
            Arc::new(FakePage { row_bytes: self.row_bytes, data: self.data[from * self.row_bytes..to * self.row_bytes].to_vec() })
        }
    }

    #[derive(Debug, Clone)]
    pub struct FakeBlob(pub Vec<u8>);
    impl Blob for FakeBlob {
        fn bytes(&self) -> usize {
            self.0.len()
        }
        fn encode(&self, out: &mut Vec<u8>) {
            out.extend_from_slice(&self.0);
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    pub struct FakeCodec;
    impl PageCodec for FakeCodec {
        fn decode_page(&self, rows: usize, bytes: &[u8]) -> Option<Arc<dyn KvPage>> {
            if bytes.len() < 4 {
                return None;
            }
            let mut x = [0u8; 4];
            x.copy_from_slice(&bytes[..4]);
            let rb = u32::from_le_bytes(x) as usize;
            if rb < MIN_ROW || bytes.len() - 4 != rb * rows {
                return None;
            }
            Some(Arc::new(FakePage { row_bytes: rb, data: bytes[4..].to_vec() }))
        }
        fn decode_blob(&self, bytes: &[u8]) -> Option<Arc<dyn Blob>> {
            Some(Arc::new(FakeBlob(bytes.to_vec())))
        }
    }

    /// Running prefix hashes: `out[i]` = hash of `units[..=i]`.
    pub fn prefix_hashes(units: &[Unit]) -> Vec<u64> {
        let mut h = Hasher128::new(Key128(7, 9));
        units
            .iter()
            .map(|u| {
                u.feed(&mut h);
                h.finish().0
            })
            .collect()
    }

    /// The page the "engine" produces for rows `[from, to)` of `units`.
    pub fn make_page(prefix: &[u64], from: usize, to: usize, row_bytes: usize) -> Arc<dyn KvPage> {
        let rb = row_bytes.max(MIN_ROW);
        let mut data = vec![0u8; (to - from) * rb];
        for (k, r) in (from..to).enumerate() {
            data[k * rb..k * rb + 8].copy_from_slice(&prefix[r].to_le_bytes());
        }
        Arc::new(FakePage { row_bytes: rb, data })
    }

    /// The per-row prefix hashes stored in a fake page (via its encoding).
    pub fn row_hashes(page: &dyn KvPage) -> Vec<u64> {
        let mut v = Vec::new();
        page.encode(&mut v);
        let mut x = [0u8; 4];
        x.copy_from_slice(&v[..4]);
        let rb = u32::from_le_bytes(x) as usize;
        (0..page.rows())
            .map(|i| {
                let mut y = [0u8; 8];
                y.copy_from_slice(&v[4 + i * rb..4 + i * rb + 8]);
                u64::from_le_bytes(y)
            })
            .collect()
    }

    pub fn make_blob(pos: usize, kind_tag: u8, bytes: usize) -> Arc<dyn Blob> {
        let mut v = vec![kind_tag; bytes.max(9)];
        v[..8].copy_from_slice(&(pos as u64).to_le_bytes());
        Arc::new(FakeBlob(v))
    }
}
