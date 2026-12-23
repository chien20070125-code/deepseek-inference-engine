//! `ds-vision`: DeepSeek V4.1 Flash's picture tower on the CPU, from the `deepseek41v` mmproj GGUF. It is the reference
//! the GPU version is checked against. What it follows is the Strata engine's `ds4_vision.cu`:
//!
//! ```text
//! patches 14 x 14, channel-major, (v/255 - 0.5)/0.5   -> Linear(588 -> 1024) + bias
//! 32 blocks: x += Wo attn(rope2d(Wqkv rms1(x) + b)) + bo   (16 heads of 64, every patch sees every patch)
//!            x += Wdown (silu(Wgate n) * Wup n),  n = rms2(x)
//! rms, each 3 x 3 patch cell as one 9216 row (zeros past the grid) -> Linear -> GELU (erf) -> Linear(5120 -> 5120)
//! span: img_start, (n_w rows, image_newline) x n_h, img_end
//! ```
//!
//! The engine rounds to BF16 at fixed places (weights, inputs of every product, attention weights, outputs); the same
//! places are rounded here. Sums are f32.

pub mod kernel;

use ds_gguf::GgufSet;
use ds_quant::{decode_to_vec, QuantFormat};
use ds_ref::ops::bf16_round as bf;
use kernel::gemm;

pub type Result<T> = std::result::Result<T, String>;

/// An image's span takes at most this many prompt positions (`vision.max_image_tokens`).
pub const MAX_TOKENS: usize = 1024;

/// Shape of the tower.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub layers: usize,
    pub dim: usize,
    pub heads: usize,
    pub inter: usize,
    pub patch: usize,
    /// Patches per side of one output row.
    pub merge: usize,
    /// Width of an output row (the trunk's embedding width).
    pub out: usize,
    pub theta: f32,
    pub eps: f32,
}

/// Deliberate faults, to show that the check on real pictures notices them, and `fine`. All false = the model as the engine has it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Variant {
    /// The first half of the rotary frequencies takes the column and the second the row.
    pub swap_axes: bool,
    /// The span without its newline rows.
    pub no_newline: bool,
    /// SiLU where the aligner has GELU.
    pub silu_aligner: bool,
    /// The tanh approximation of GELU instead of erf.
    pub tanh_gelu: bool,
    /// No fault: only the weights and the rows that come out are rounded to BF16. How far the rows are from these is what rounding costs.
    pub fine: bool,
}

/// A weight matrix kept as BF16 bits, `rows` rows of `k`.
struct Mat {
    k: usize,
    data: Vec<u16>,
}

impl Mat {
    fn f32(&self) -> Vec<f32> {
        unbf16(&self.data)
    }
}

struct Block {
    ln1: Vec<f32>,
    ln2: Vec<f32>,
    qkv: Mat,
    qkv_b: Vec<f32>,
    o: Mat,
    o_b: Vec<f32>,
    gate: Mat,
    up: Mat,
    down: Mat,
}

/// The loaded tower.
pub struct Tower {
    pub cfg: Config,
    patch_w: Mat,
    patch_b: Vec<f32>,
    blocks: Vec<Block>,
    post_ln: Vec<f32>,
    w1: Mat,
    b1: Vec<f32>,
    w2: Mat,
    b2: Vec<f32>,
    /// `img_start`, `image_newline`, `img_end` rows.
    marks: [Vec<f32>; 3],
}

/// BF16 bits of values (rounded to nearest even).
pub fn to_bf16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| (bf(x).to_bits() >> 16) as u16).collect()
}

/// Values of BF16 bits.
pub fn unbf16(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
}

/// The value itself (`fine`), or rounded to BF16.
#[inline(always)]
fn put(x: f32, fine: bool) -> f32 {
    if fine { x } else { bf(x) }
}

/// Patch grid and output grid of a `w` x `h` picture: `(gh, gw, n_h, n_w)`.
pub fn grid(cfg: &Config, w: usize, h: usize) -> Result<(usize, usize, usize, usize)> {
    let p = cfg.patch;
    if w == 0 || h == 0 || w % p != 0 || h % p != 0 {
        return Err(format!("a picture of {w} x {h}: both sides must be multiples of {p}"));
    }
    let (gh, gw) = (h / p, w / p);
    let (n_h, n_w) = ((gh + cfg.merge - 1) / cfg.merge, (gw + cfg.merge - 1) / cfg.merge);
    if n_h * (n_w + 1) + 2 > MAX_TOKENS {
        return Err(format!("a picture of {w} x {h} is more than {MAX_TOKENS} image tokens"));
    }
    Ok((gh, gw, n_h, n_w))
}

impl Tower {
    /// Build from tensors by name; `read` gives a tensor's values in file order (row-major).
    pub fn from_tensors(cfg: Config, read: &mut dyn FnMut(&str) -> Result<Vec<f32>>) -> Result<Tower> {
        let (d, i, p, m, out) = (cfg.dim, cfg.inter, cfg.patch, cfg.merge, cfg.out);
        if cfg.heads == 0 || d % cfg.heads != 0 || (d / cfg.heads) % 4 != 0 || p == 0 || m == 0 {
            return Err(format!("tower geometry not covered: {cfg:?}"));
        }
        let mut vec = |name: &str, n: usize| -> Result<Vec<f32>> {
            let v = read(name)?;
            if v.len() != n {
                return Err(format!("{name}: {} values, expected {n}", v.len()));
            }
            Ok(v.into_iter().map(bf).collect())
        };
        macro_rules! mat {
            ($name:expr, $rows:expr, $k:expr) => {
                Mat { k: $k, data: to_bf16(&vec($name, $rows * $k)?) }
            };
        }
        let mut blocks = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let n = |s: &str| format!("v.blk.{l}.{s}");
            blocks.push(Block {
                ln1: vec(&n("ln1.weight"), d)?,
                ln2: vec(&n("ln2.weight"), d)?,
                qkv: mat!(&n("attn_qkv.weight"), 3 * d, d),
                qkv_b: vec(&n("attn_qkv.bias"), 3 * d)?,
                o: mat!(&n("attn_out.weight"), d, d),
                o_b: vec(&n("attn_out.bias"), d)?,
                gate: mat!(&n("ffn_gate.weight"), i, d),
                up: mat!(&n("ffn_up.weight"), i, d),
                down: mat!(&n("ffn_down.weight"), d, i),
            });
        }
        Ok(Tower {
            patch_w: mat!("v.patch_embd.weight", d, 3 * p * p),
            patch_b: vec("v.patch_embd.bias", d)?,
            post_ln: vec("v.post_ln.weight", d)?,
            w1: mat!("mm.1.weight", out, d * m * m),
            b1: vec("mm.1.bias", out)?,
            w2: mat!("mm.2.weight", out, out),
            b2: vec("mm.2.bias", out)?,
            marks: [vec("v.token_embd.img_start", out)?, vec("v.image_newline", out)?, vec("v.token_embd.img_end", out)?],
            blocks,
            cfg,
        })
    }

    /// Load the mmproj GGUF.
    pub fn load(path: &std::path::Path) -> Result<Tower> {
        let set = GgufSet::open_paths(&[path]).map_err(|e| e.to_string())?;
        let md = set.metadata();
        let projector = md.get_str("clip.projector_type").map_err(|e| e.to_string())?;
        if projector != "deepseek41v" {
            return Err(format!("{}: projector {projector}, not deepseek41v", path.display()));
        }
        let u = |k: &str| md.get_uint(k).map(|v| v as usize).map_err(|e| e.to_string());
        let cfg = Config {
            layers: u("clip.vision.block_count")?,
            dim: u("clip.vision.embedding_length")?,
            heads: u("clip.vision.attention.head_count")?,
            inter: u("clip.vision.feed_forward_length")?,
            patch: u("clip.vision.patch_size")?,
            merge: u("clip.vision.projector.scale_factor")?,
            out: u("clip.vision.projection_dim")?,
            theta: 10000.0, // not in the file; config.json's rope_theta
            eps: md.get_float("clip.vision.attention.layer_norm_epsilon").map_err(|e| e.to_string())? as f32,
        };
        Tower::from_tensors(cfg, &mut |name| {
            let t = set.require_tensor(name).map_err(|e| e.to_string())?;
            let fmt = QuantFormat::from_ggml_type(t.ty.id()).map_err(|e| format!("{name}: {e}"))?;
            let bytes = set.read_tensor(t).map_err(|e| e.to_string())?;
            decode_to_vec(fmt, &bytes).map_err(|e| format!("{name}: {e}"))
        })
    }

    /// Bytes of the weights held (BF16 matrices, f32 vectors).
    pub fn weight_bytes(&self) -> usize {
        let mats = |v: &[&Mat]| v.iter().map(|m| m.data.len() * 2).sum::<usize>();
        let vecs = |v: &[&Vec<f32>]| v.iter().map(|x| x.len() * 4).sum::<usize>();
        let mut n = mats(&[&self.patch_w, &self.w1, &self.w2]) + vecs(&[&self.patch_b, &self.post_ln, &self.b1, &self.b2]);
        n += self.marks.iter().map(|m| m.len() * 4).sum::<usize>();
        for b in &self.blocks {
            n += mats(&[&b.qkv, &b.o, &b.gate, &b.up, &b.down]) + vecs(&[&b.ln1, &b.ln2, &b.qkv_b, &b.o_b]);
        }
        n
    }

    /// `rgb` (`h * w * 3` bytes, sides multiples of the patch) -> the span's rows, `(n_h * (n_w + 1) + 2) * out`
    /// values, each a BF16 value.
    pub fn encode(&self, rgb: &[u8], w: usize, h: usize, threads: usize, v: Variant) -> Result<Vec<f32>> {
        let (gh, gw, n_h, n_w) = grid(&self.cfg, w, h)?;
        if rgb.len() != w * h * 3 {
            return Err(format!("{} bytes of RGB for {w} x {h}", rgb.len()));
        }
        let x = self.encode_patches(rgb, w, gh, gw, threads, v);
        let rows = self.align(&x, gh, gw, n_h, n_w, threads, v);
        Ok(self.span(&rows, n_h, n_w, v))
    }

    /// Patch embedding and the blocks: `gh * gw` rows of `dim` (f32, not yet normed).
    fn encode_patches(&self, rgb: &[u8], w: usize, gh: usize, gw: usize, threads: usize, v: Variant) -> Vec<f32> {
        let c = &self.cfg;
        let (d, n) = (c.dim, gh * gw);
        let mut x = gemm(&patchify(rgb, w, gw, n, c.patch, v.fine), &self.patch_w.f32(), self.patch_w.k, threads);
        add_bias(&mut x, &self.patch_b);
        let inv = inv_freq(d / c.heads, c.theta);
        for b in &self.blocks {
            // attention
            let xn = rms_rows(&x, &b.ln1, c.eps, v.fine);
            let mut qkv = gemm(&xn, &b.qkv.f32(), d, threads);
            for (r, row) in qkv.chunks_exact_mut(3 * d).enumerate() {
                add_round(row, &b.qkv_b, v.fine);
                for head in row[..2 * d].chunks_exact_mut(d / c.heads) {
                    rope2d(head, r / gw, r % gw, &inv, v.swap_axes, v.fine);
                }
            }
            let o = attention(&qkv, n, d, c.heads, threads, v.fine);
            let y = gemm(&o, &b.o.f32(), d, threads);
            for (x, y) in x.chunks_exact_mut(d).zip(y.chunks_exact(d)) {
                for e in 0..d {
                    x[e] = x[e] + y[e] + b.o_b[e];
                }
            }
            // gated feed-forward
            let xn = rms_rows(&x, &b.ln2, c.eps, v.fine);
            let gate = gemm(&xn, &b.gate.f32(), d, threads);
            let up = gemm(&xn, &b.up.f32(), d, threads);
            let mid: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| put(put(silu(put(g, v.fine)), v.fine) * put(u, v.fine), v.fine)).collect();
            let y = gemm(&mid, &b.down.f32(), c.inter, threads);
            for (x, &y) in x.iter_mut().zip(&y) {
                *x += y;
            }
        }
        x
    }

    /// The final norm and the aligner: `n_h * n_w` rows of `out`.
    #[allow(clippy::too_many_arguments)]
    fn align(&self, x: &[f32], gh: usize, gw: usize, n_h: usize, n_w: usize, threads: usize, v: Variant) -> Vec<f32> {
        let c = &self.cfg;
        let xn = rms_rows(x, &self.post_ln, c.eps, v.fine);
        let un = unfold(&xn, gh, gw, c.merge, c.dim, n_h, n_w);
        let mut a = gemm(&un, &self.w1.f32(), self.w1.k, threads);
        add_round(&mut a, &self.b1, v.fine);
        for a in &mut a {
            let y = if v.silu_aligner {
                silu(*a)
            } else if v.tanh_gelu {
                gelu_tanh(*a)
            } else {
                gelu_erf(*a)
            };
            *a = put(y, v.fine);
        }
        let mut y = gemm(&a, &self.w2.f32(), self.w2.k, threads);
        add_round(&mut y, &self.b2, false);
        y
    }

    /// The prompt positions of the picture: the markers around and between the rows.
    fn span(&self, rows: &[f32], n_h: usize, n_w: usize, v: Variant) -> Vec<f32> {
        let mut s = self.marks[0].clone();
        for line in rows.chunks_exact(n_w * self.cfg.out).take(n_h) {
            s.extend_from_slice(line);
            if !v.no_newline {
                s.extend_from_slice(&self.marks[1]);
            }
        }
        s.extend_from_slice(&self.marks[2]);
        s
    }
}

/// Patch i of the grid as `3 * p * p` values, channel first, scaled to [-1, 1].
fn patchify(rgb: &[u8], width: usize, gw: usize, n: usize, p: usize, fine: bool) -> Vec<f32> {
    let mut out = Vec::with_capacity(n * 3 * p * p);
    for i in 0..n {
        for c in 0..3 {
            for r in 0..p * p {
                let (y, x) = ((i / gw) * p + r / p, (i % gw) * p + r % p);
                let u = rgb[(y * width + x) * 3 + c] as f32;
                out.push(put((u / 255.0 - 0.5) / 0.5, fine));
            }
        }
    }
    out
}

fn add_bias(x: &mut [f32], b: &[f32]) {
    for row in x.chunks_exact_mut(b.len()) {
        for (v, &b) in row.iter_mut().zip(b) {
            *v += b;
        }
    }
}

/// [`add_bias`], then BF16.
fn add_round(x: &mut [f32], b: &[f32], fine: bool) {
    for row in x.chunks_exact_mut(b.len()) {
        for (v, &b) in row.iter_mut().zip(b) {
            *v = put(*v + b, fine);
        }
    }
}

/// RMS norm of every row, weighted, in BF16.
fn rms_rows(x: &[f32], w: &[f32], eps: f32, fine: bool) -> Vec<f32> {
    let d = w.len();
    let mut out = vec![0.0f32; x.len()];
    for (o, r) in out.chunks_exact_mut(d).zip(x.chunks_exact(d)) {
        let ss: f32 = r.iter().map(|v| v * v).sum();
        let rs = 1.0 / (ss / d as f32 + eps).sqrt();
        for e in 0..d {
            o[e] = put(w[e] * (r[e] * rs), fine);
        }
    }
    out
}

/// `theta ^ -(2i / (hd / 2))`, `hd / 4` of them.
pub fn inv_freq(hd: usize, theta: f32) -> Vec<f32> {
    (0..hd / 4).map(|i| 1.0 / theta.powf((2 * i) as f32 / (hd / 2) as f32)).collect()
}

/// The 2-D rotary on one head (`hd` values): value `d` pairs with `d + hd/2`; for `d < hd/4` the angle is
/// `row * inv[d]`, for the rest `col * inv[d - hd/4]`.
pub fn rope2d(head: &mut [f32], row: usize, col: usize, inv: &[f32], swap: bool, fine: bool) {
    let (half, nf) = (head.len() / 2, head.len() / 4);
    let (a, b) = head.split_at_mut(half);
    for d in 0..half {
        let pos = if (d < nf) != swap { row } else { col };
        let (s, c) = (pos as f32 * inv[d % nf]).sin_cos();
        let (x1, x2) = (a[d], b[d]);
        a[d] = put(x1 * c - x2 * s, fine);
        b[d] = put(x2 * c + x1 * s, fine);
    }
}

/// Full attention over the `n` patches; `qkv` is `n` rows of `3 * d` (q and k already rotated) -> `n` rows of `d`.
fn attention(qkv: &[f32], n: usize, d: usize, heads: usize, threads: usize, fine: bool) -> Vec<f32> {
    let hd = d / heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let part = |first: usize| -> Vec<f32> { qkv.chunks_exact(3 * d).flat_map(|r| r[first..first + hd].iter().copied()).collect() };
    let mut o = vec![0.0f32; n * d];
    for h in 0..heads {
        let (q, k, v) = (part(h * hd), part(d + h * hd), part(2 * d + h * hd));
        let mut p = gemm(&q, &k, hd, threads);
        for row in p.chunks_exact_mut(n) {
            softmax(row, scale, fine);
        }
        // O = P V, written as P (V transposed)^T for the one product there is
        let vt: Vec<f32> = (0..hd).flat_map(|e| v.chunks_exact(hd).map(move |r| r[e])).collect();
        let oh = gemm(&p, &vt, n, threads);
        for (o, oh) in o.chunks_exact_mut(d).zip(oh.chunks_exact(hd)) {
            for e in 0..hd {
                o[h * hd + e] = put(oh[e], fine);
            }
        }
    }
    o
}

fn softmax(row: &mut [f32], scale: f32, fine: bool) {
    let mut m = f32::NEG_INFINITY;
    for v in row.iter_mut() {
        *v *= scale;
        m = m.max(*v);
    }
    let mut sum = 0.0f32;
    for v in row.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in row.iter_mut() {
        *v = put(*v * inv, fine);
    }
}

/// Cell (bi, bj) of `m x m` patches as one row: value `c * m * m + kh * m + kw` is channel c of patch
/// (bi*m + kh, bj*m + kw), zero past the grid (torch's `unfold` order).
fn unfold(x: &[f32], gh: usize, gw: usize, m: usize, d: usize, n_h: usize, n_w: usize) -> Vec<f32> {
    let k = d * m * m;
    let mut out = vec![0.0f32; n_h * n_w * k];
    for (l, row) in out.chunks_exact_mut(k).enumerate() {
        for (f, o) in row.iter_mut().enumerate() {
            let (c, at) = (f / (m * m), f % (m * m));
            let (y, xx) = ((l / n_w) * m + at / m, (l % n_w) * m + at % m);
            if y < gh && xx < gw {
                *o = x[(y * gw + xx) * d + c];
            }
        }
    }
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `x * Phi(x)`.
pub fn gelu_erf(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

/// erf to f32 accuracy: the Taylor series below 2.5, the continued fraction of erfc above (std has no erf).
fn erf(x: f32) -> f32 {
    let a = (x as f64).abs();
    let r = if a < 2.5 {
        let (mut term, mut sum, mut n) = (a, a, 0.0f64);
        while term.abs() > 1e-12 {
            n += 1.0;
            term *= -a * a / n;
            sum += term / (2.0 * n + 1.0);
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    } else {
        let mut f = a;
        for n in (1..=40).rev() {
            f = a + (n as f64 * 0.5) / f;
        }
        1.0 - (-a * a).exp() / (std::f64::consts::PI.sqrt() * f)
    };
    (r as f32).copysign(x)
}

#[cfg(test)]
mod tests;
