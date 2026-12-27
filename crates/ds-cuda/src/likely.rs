//! The final norm and the output matrix for many rows at a time (kernels/likely.cu): of each row the likeliest tokens and what the others add up to. The matrix is in fp16 here, which moves a logit by some 1e-3;
//! [`crate::layer::whole::Head`] takes it as it is in the file.

use crate::dequant::{dequant_raw, DqFmt};
use crate::{check, CudaError, DevBuf};

extern "C" {
    fn dsk_likely(v: *const u16, scale: *const f32, t: i32, norm: *const f32, w: *const u16, n: i32, eps: f32, x: *mut u16, logits: *mut f32, id: *mut u32, val: *mut f32, all: *mut f32) -> i32;
}

const D: usize = 5120;
/// Tokens of a row.
pub const TOP: usize = 64;
/// Rows of one product.
const ROWS: usize = 512;

/// Of each row the [`TOP`] tokens with the largest logits, the best first, these logits, and ln(sum of exp(logit)) over all tokens.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Likely {
    pub id: Vec<u32>,
    pub logit: Vec<f32>,
    pub all: Vec<f32>,
}

pub struct LikelyHead {
    w: DevBuf,
    norm: DevBuf,
    /// Rows as they come, their scales, and as the product takes them; then the logits and what is made of them.
    room: [DevBuf; 7],
    vocab: usize,
    eps: f32,
}

impl LikelyHead {
    /// `matrix`: output.weight on the current device, `vocab` x 5120; `norm`: output_norm.
    pub fn new(matrix: &DevBuf, fmt: DqFmt, vocab: usize, norm: &[f32], eps: f32) -> Result<LikelyHead, CudaError> {
        let (values, bytes) = fmt.block();
        assert!(matrix.len() == vocab * D / values * bytes && norm.len() == D, "output.weight or output_norm of the wrong size");
        let w = DevBuf::new(vocab * D * 2)?;
        // SAFETY: the whole matrix, and room for its values.
        unsafe { dequant_raw(fmt, matrix.ptr(), matrix.len(), std::ptr::null_mut(), w.ptr() as _)? };
        let room = [ROWS * D * 2, ROWS * 4, ROWS * D * 2, ROWS * vocab * 4, ROWS * TOP * 4, ROWS * TOP * 4, ROWS * 4].map(DevBuf::new);
        let [a, b, c, d, e, f, g] = room;
        Ok(LikelyHead { w, norm: DevBuf::from_slice(norm)?, room: [a?, b?, c?, d?, e?, f?, g?], vocab, eps })
    }

    /// `v`: rows that leave the trunk (5120 values each), fp16 with a scale each.
    pub fn run(&mut self, v: &[u16], scale: &[f32]) -> Result<Likely, String> {
        assert_eq!(v.len(), scale.len() * D);
        let n = scale.len();
        let mut o = Likely { id: vec![0; n * TOP], logit: vec![0.0; n * TOP], all: vec![0.0; n] };
        let [rows, scales, x, logits, id, val, all] = &self.room;
        let e = |e: CudaError| e.to_string();
        for (i, (v, s)) in v.chunks(ROWS * D).zip(scale.chunks(ROWS)).enumerate() {
            rows.upload(0, v).and_then(|_| scales.upload(0, s)).map_err(e)?;
            // SAFETY: every buffer has room for ROWS rows.
            check(unsafe {
                dsk_likely(rows.ptr() as _, scales.ptr() as _, s.len() as i32, self.norm.ptr() as _, self.w.ptr() as _, self.vocab as i32, self.eps, x.ptr() as _, logits.ptr() as _, id.ptr() as _, val.ptr() as _, all.ptr() as _)
            })
            .map_err(e)?;
            let (a, t) = (i * ROWS, s.len());
            id.download(0, &mut o.id[a * TOP..(a + t) * TOP]).and_then(|_| val.download(0, &mut o.logit[a * TOP..(a + t) * TOP])).and_then(|_| all.download(0, &mut o.all[a..a + t])).map_err(e)?;
        }
        match o.all.iter().position(|x| !x.is_finite()) {
            Some(r) => Err(format!("row {r}: logits that are no numbers, or nearly all the same")),
            None => Ok(o),
        }
    }
}
