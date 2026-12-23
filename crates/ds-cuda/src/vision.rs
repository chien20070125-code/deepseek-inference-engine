//! DeepSeek V4.1 Flash's picture tower on the GPU (kernels/vision.cu). The CPU reference is `ds-vision`; the tensor names are the same.

use crate::{check, CudaError, DevBuf, HostBuf};
use std::ffi::c_void;
use std::time::{Duration, Instant};

/// An image's span takes at most this many prompt positions.
pub const MAX_TOKENS: usize = 1024;

/// Shape of the tower (the fields of `ds_vision::Config`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VisionCfg {
    pub layers: usize,
    pub dim: usize,
    pub heads: usize,
    pub inter: usize,
    pub patch: usize,
    pub merge: usize,
    pub out: usize,
    pub theta: f32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawBlock {
    qkv: *const u16,
    o: *const u16,
    gate: *const u16,
    up: *const u16,
    down: *const u16,
    ln1: *const f32,
    ln2: *const f32,
    qkv_b: *const f32,
    o_b: *const f32,
}

#[repr(C)]
struct RawModel {
    layers: i32,
    dim: i32,
    heads: i32,
    inter: i32,
    patch: i32,
    merge: i32,
    out: i32,
    eps: f32,
    patch_w: *const u16,
    w1: *const u16,
    w2: *const u16,
    patch_b: *const f32,
    post_ln: *const f32,
    b1: *const f32,
    b2: *const f32,
    marks: *const u16,
    blocks: *const RawBlock,
}

extern "C" {
    fn dsv_work_bytes(m: *const RawModel, gh: i32, gw: i32) -> u64;
    fn dsv_begin(m: *const RawModel, rgb: *const u8, gh: i32, gw: i32, rot: *const f32, work: *mut c_void, stream: *mut c_void) -> i32;
    fn dsv_block(m: *const RawModel, gh: i32, gw: i32, block: i32, work: *mut c_void, stream: *mut c_void) -> i32;
    fn dsv_end(m: *const RawModel, gh: i32, gw: i32, work: *mut c_void, span: *mut u16, stream: *mut c_void) -> i32;
}

/// Offsets into the weight arena.
struct Offsets {
    patch_w: usize,
    patch_b: usize,
    post_ln: usize,
    w1: usize,
    b1: usize,
    w2: usize,
    b2: usize,
    marks: usize,
    /// ln1, ln2, qkv, qkv_b, o, o_b, gate, up, down
    blocks: Vec<[usize; 9]>,
}

/// The weights in page-locked host memory, in the layout they have on the card (matrices fp16, vectors f32, the marker rows BF16).
pub struct VisionWeights {
    cfg: VisionCfg,
    host: HostBuf,
    bytes: usize,
    at: Offsets,
}

// SAFETY: page-locked memory is allocated for all contexts (cudaHostAllocPortable) and may be used and freed by any thread.
unsafe impl Send for VisionWeights {}

/// BF16 bits, ties to even.
fn bf16(x: f32) -> u16 {
    let u = x.to_bits();
    (u.wrapping_add(0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

/// fp16 bits, ties to even; None: too large.
fn fp16(x: f32) -> Option<u16> {
    let (sign, a) = ((x.to_bits() >> 16) as u16 & 0x8000, x.abs());
    let bits = if a < 2f32.powi(-14) {
        (a * 2f32.powi(24)).round_ties_even() as u16
    } else if a < 65520.0 {
        let u = a.to_bits() - (112 << 23);
        ((u + 0xfff + ((u >> 13) & 1)) >> 13) as u16
    } else {
        return None;
    };
    Some(sign | bits)
}

/// How a tensor is kept.
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Matrix,
    Vector,
    Mark,
}

impl VisionWeights {
    /// `read` gives a tensor of the mmproj GGUF by name, values in file order.
    pub fn from_tensors(cfg: VisionCfg, read: &mut dyn FnMut(&str) -> Result<Vec<f32>, String>) -> Result<VisionWeights, String> {
        let (d, i, p, m, out) = (cfg.dim, cfg.inter, cfg.patch, cfg.merge, cfg.out);
        let odd = [d, i, 3 * p * p, d * m * m, out].iter().any(|w| w % 2 != 0);
        if cfg.heads == 0 || d % cfg.heads != 0 || (d / cfg.heads) % 4 != 0 || p == 0 || m == 0 || odd || d > 2048 {
            return Err(format!("tower geometry not covered: {cfg:?}"));
        }
        use Kind::*;
        // every tensor in arena order: (name, values, how it is kept)
        let mut list: Vec<(String, usize, Kind)> = [
            ("v.patch_embd.weight", d * 3 * p * p, Matrix),
            ("v.patch_embd.bias", d, Vector),
            ("v.post_ln.weight", d, Vector),
            ("mm.1.weight", out * d * m * m, Matrix),
            ("mm.1.bias", out, Vector),
            ("mm.2.weight", out * out, Matrix),
            ("mm.2.bias", out, Vector),
            ("v.token_embd.img_start", out, Mark),
            ("v.image_newline", out, Mark),
            ("v.token_embd.img_end", out, Mark),
        ]
        .iter()
        .map(|&(n, len, b)| (n.to_string(), len, b))
        .collect();
        for l in 0..cfg.layers {
            for (s, len, b) in [
                ("ln1.weight", d, Vector),
                ("ln2.weight", d, Vector),
                ("attn_qkv.weight", 3 * d * d, Matrix),
                ("attn_qkv.bias", 3 * d, Vector),
                ("attn_out.weight", d * d, Matrix),
                ("attn_out.bias", d, Vector),
                ("ffn_gate.weight", i * d, Matrix),
                ("ffn_up.weight", i * d, Matrix),
                ("ffn_down.weight", d * i, Matrix),
            ] {
                list.push((format!("v.blk.{l}.{s}"), len, b));
            }
        }
        // the three marker rows must touch: no rounding up between them
        let mut bytes = 0;
        let offs: Vec<usize> = list
            .iter()
            .map(|(name, len, kind)| {
                if *kind != Mark || name.ends_with("img_start") {
                    bytes = (bytes + 255) / 256 * 256;
                }
                let at = bytes;
                bytes += len * if *kind == Vector { 4 } else { 2 };
                at
            })
            .collect();
        let mut host = HostBuf::new(bytes).map_err(|e| e.to_string())?;
        let arena = host.as_mut_slice();
        for ((name, len, kind), &at) in list.iter().zip(&offs) {
            // the model's weights are BF16
            let v: Vec<f32> = read(name)?.into_iter().map(|x| f32::from_bits((bf16(x) as u32) << 16)).collect();
            if v.len() != *len {
                return Err(format!("{name}: {} values, expected {len}", v.len()));
            }
            if *kind == Vector {
                for (o, &x) in arena[at..at + 4 * len].chunks_exact_mut(4).zip(&v) {
                    o.copy_from_slice(&x.to_le_bytes());
                }
            } else {
                for (o, &x) in arena[at..at + 2 * len].chunks_exact_mut(2).zip(&v) {
                    let bits = if *kind == Mark { Some(bf16(x)) } else { fp16(x) };
                    o.copy_from_slice(&bits.ok_or_else(|| format!("{name}: {x} is too large"))?.to_le_bytes());
                }
            }
        }
        let at = Offsets {
            patch_w: offs[0],
            patch_b: offs[1],
            post_ln: offs[2],
            w1: offs[3],
            b1: offs[4],
            w2: offs[5],
            b2: offs[6],
            marks: offs[7],
            blocks: offs[10..].chunks_exact(9).map(|c| c.try_into().unwrap()).collect(),
        };
        Ok(VisionWeights { cfg, host, bytes, at })
    }

    pub fn cfg(&self) -> VisionCfg {
        self.cfg
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Positions of a picture of `w` x `h` pixels in the prompt.
pub fn span_tokens(c: &VisionCfg, w: usize, h: usize) -> Result<usize, String> {
    let p = c.patch;
    if w == 0 || h == 0 || w % p != 0 || h % p != 0 {
        return Err(format!("a picture of {w} x {h}: both sides must be multiples of {p}"));
    }
    let tokens = (h / p).div_ceil(c.merge) * ((w / p).div_ceil(c.merge) + 1) + 2;
    if tokens > MAX_TOKENS {
        return Err(format!("a picture of {w} x {h} is more than {MAX_TOKENS} image tokens"));
    }
    Ok(tokens)
}

/// The encoder. Its weights stay in host memory; it takes them into VRAM, and work memory, with a picture and keeps them until
/// [`VisionGpu::free`].
pub struct VisionGpu {
    w: VisionWeights,
    weights: Option<DevBuf>,
    work: Option<DevBuf>,
    /// The picture that is being encoded: its patches, its positions, and the next block.
    going: Option<(usize, usize, usize, usize)>,
}

fn err(e: CudaError) -> String {
    e.to_string()
}

impl VisionGpu {
    pub fn new(weights: VisionWeights) -> VisionGpu {
        VisionGpu { w: weights, weights: None, work: None, going: None }
    }

    /// Bytes of VRAM held right now (weights and work memory).
    pub fn held_bytes(&self) -> usize {
        self.weights.as_ref().map_or(0, DevBuf::len) + self.work.as_ref().map_or(0, DevBuf::len)
    }

    /// Give the VRAM back; a picture that is being encoded is given up.
    pub fn free(&mut self) {
        (self.weights, self.work, self.going) = (None, None, None);
    }

    /// `rgb` (`h * w * 3` bytes, sides multiples of the patch) -> the rows of its positions, BF16.
    pub fn encode(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<Vec<u16>, String> {
        self.begin(rgb, w, h)?;
        loop {
            if let Some(rows) = self.step(Duration::MAX)? {
                return Ok(rows);
            }
        }
    }

    /// Begin with a picture; [`VisionGpu::step`] goes on with it.
    pub fn begin(&mut self, rgb: &[u8], w: usize, h: usize) -> Result<(), String> {
        self.going = None;
        let c = self.w.cfg;
        let tokens = span_tokens(&c, w, h)?;
        if rgb.len() != w * h * 3 {
            return Err(format!("{} bytes of RGB for {w} x {h}", rgb.len()));
        }
        let (gh, gw) = (h / c.patch, w / c.patch);
        // too little memory now is no fault of the card
        let room = |bytes: usize| DevBuf::new(bytes).map_err(|_| format!("{} MB of graphics memory for a picture are not free", bytes >> 20));
        if self.weights.is_none() {
            let dev = room(self.w.bytes)?;
            dev.upload(0, self.w.host.as_mut_slice()).map_err(err)?;
            self.weights = Some(dev);
        }
        let need = self.with_model(|m| unsafe { dsv_work_bytes(m, gh as i32, gw as i32) }) as usize;
        if self.work.as_ref().map_or(true, |b| b.len() < need) {
            self.work = None; // the old one first: both at once would be the peak
            self.work = Some(room(need)?);
        }
        // the rotary's (sin, cos) per position and frequency, computed as the CPU reference computes them
        let hd = c.dim / c.heads;
        let inv: Vec<f32> = (0..hd / 4).map(|i| 1.0 / c.theta.powf((2 * i) as f32 / (hd / 2) as f32)).collect();
        let rot: Vec<f32> = (0..gh.max(gw))
            .flat_map(|pos| {
                inv.iter().flat_map(move |&f| {
                    let (s, c) = (pos as f32 * f).sin_cos();
                    [s, c]
                })
            })
            .collect();
        let work = self.work.as_ref().unwrap().ptr();
        // SAFETY: rgb holds gh p * gw p * 3 bytes, rot max(gh, gw) * hd / 4 pairs, and work what was asked for.
        check(self.with_model(|m| unsafe { dsv_begin(m, rgb.as_ptr(), gh as i32, gw as i32, rot.as_ptr(), work, std::ptr::null_mut()) })).map_err(err)?;
        self.going = Some((gh, gw, tokens, 0));
        Ok(())
    }

    /// Go on for `time`, but at least by one block; the rows when they are there.
    pub fn step(&mut self, time: Duration) -> Result<Option<Vec<u16>>, String> {
        let t = Instant::now();
        let (gh, gw, tokens, mut next) = self.going.take().ok_or("no picture is being encoded")?;
        let work = self.work.as_ref().unwrap().ptr();
        while next < self.w.cfg.layers {
            check(self.with_model(|m| unsafe { dsv_block(m, gh as i32, gw as i32, next as i32, work, std::ptr::null_mut()) })).map_err(err)?;
            next += 1;
            if next < self.w.cfg.layers && t.elapsed() >= time {
                self.going = Some((gh, gw, tokens, next));
                return Ok(None);
            }
        }
        let mut rows = vec![0u16; tokens * self.w.cfg.out];
        check(self.with_model(|m| unsafe { dsv_end(m, gh as i32, gw as i32, work, rows.as_mut_ptr(), std::ptr::null_mut()) })).map_err(err)?;
        Ok(Some(rows))
    }

    /// `f` with the weights' places in VRAM.
    fn with_model<T>(&self, f: impl FnOnce(&RawModel) -> T) -> T {
        let c = self.w.cfg;
        let base = self.weights.as_ref().expect("the weights are in VRAM").ptr() as *const u8;
        let at = &self.w.at;
        // SAFETY: every offset is inside the arena of `w.bytes` bytes that was uploaded.
        let m16 = |o: usize| unsafe { base.add(o) as *const u16 };
        let m32 = |o: usize| unsafe { base.add(o) as *const f32 };
        let blocks: Vec<RawBlock> = at
            .blocks
            .iter()
            .map(|&[ln1, ln2, qkv, qkv_b, o, o_b, gate, up, down]| RawBlock {
                qkv: m16(qkv),
                o: m16(o),
                gate: m16(gate),
                up: m16(up),
                down: m16(down),
                ln1: m32(ln1),
                ln2: m32(ln2),
                qkv_b: m32(qkv_b),
                o_b: m32(o_b),
            })
            .collect();
        f(&RawModel {
            layers: c.layers as i32,
            dim: c.dim as i32,
            heads: c.heads as i32,
            inter: c.inter as i32,
            patch: c.patch as i32,
            merge: c.merge as i32,
            out: c.out as i32,
            eps: c.eps,
            patch_w: m16(at.patch_w),
            w1: m16(at.w1),
            w2: m16(at.w2),
            patch_b: m32(at.patch_b),
            post_ln: m32(at.post_ln),
            b1: m32(at.b1),
            b2: m32(at.b2),
            marks: m16(at.marks),
            blocks: blocks.as_ptr(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Of every fp16 value and between every two of them.
    #[test]
    fn fp16_rounds_to_the_nearest() {
        let value = |b: u16| {
            let (e, m) = ((b >> 10) as i32, (b & 1023) as f32);
            if e == 0 { m * 2f32.powi(-24) } else { (1024.0 + m) * 2f32.powi(e - 25) }
        };
        for b in 0..0x7bffu16 {
            let (x, y) = (value(b), value(b + 1));
            let mid = (x + y) / 2.0;
            assert_eq!((fp16(x), fp16(-x)), (Some(b), Some(b | 0x8000)), "{x}");
            assert_eq!(fp16(mid), Some(b + (b & 1)), "between {x} and {y}");
            assert_eq!(fp16(f32::from_bits(mid.to_bits() - 1)), Some(b), "below the middle of {x} and {y}");
            assert_eq!(fp16(f32::from_bits(mid.to_bits() + 1)), Some(b + 1), "above the middle of {x} and {y}");
        }
        assert_eq!((fp16(65504.0), fp16(65519.0), fp16(65520.0), fp16(f32::NAN)), (Some(0x7bff), Some(0x7bff), None, None));
    }
}
