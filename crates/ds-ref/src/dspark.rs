//! The DSpark drafter on the CPU (ported from the Strata engine, `src/dsv41/model/impl_draft.inc`,
//! `impl_attn.inc`, Strata's `dspark_ref.py`, MIT, see `NOTICE.md`). Three blocks of the trunk's shape (no
//! compressor / indexer / Engram, 128 experts top-3) whose window rows come from the trunk's taps.

use crate::mat::{self, matvec, matvec_many, matvec_many_x, Mat};
use crate::model::{Model, Result};
use crate::ops::*;
use ds_gguf::{GgufSet, TensorInfo};
use ds_quant::QuantFormat;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// Token id of the noise (mask) positions of a draft block (`dspark_noise_token_id`; not in the drafter's GGUF).
pub const NOISE_TOKEN: u32 = 128799;

struct DBlock {
    attn_norm: Vec<f32>,
    q_a: Mat,
    q_a_norm: Vec<f32>,
    q_b: Mat,
    kv: Mat,
    kv_norm: Vec<f32>,
    sinks: Vec<f32>,
    out_a: Mat,
    out_b: Mat,
    hc_attn_fn: Mat,
    hc_attn_scale: Vec<f32>,
    hc_attn_base: Vec<f32>,
    hc_ffn_fn: Mat,
    hc_ffn_scale: Vec<f32>,
    hc_ffn_base: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate_inp: Mat,
    probs_b: Vec<f32>,
    sh_gate: Mat,
    sh_up: Mat,
    sh_down: Mat,
    exp_gate: TensorInfo,
    exp_up: TensorInfo,
    exp_down: TensorInfo,
}

/// The loaded drafter.
pub struct Drafter {
    set: GgufSet,
    blocks: Vec<DBlock>,
    main_proj: Mat,
    main_norm: Vec<f32>,
    norm: Vec<f32>,
    /// Markov embedding (token -> rank), rows of `rank`.
    mk_embed: Mat,
    /// Markov head, `vocab x rank`, decoded.
    mk_head: Vec<f32>,
    conf_w: Vec<f32>,
    rank: usize,
    /// Trunk layers whose entering streams are tapped.
    pub target_layers: Vec<usize>,
    /// Rows of a draft block (y + noise).
    pub block_size: usize,
    top_k: usize,
    n_experts: usize,
    ff: usize,
    route_scale: f32,
    lim: f32,
}

/// The window rows of every block, by position (all kept).
#[derive(Default, Clone)]
pub struct Ring {
    /// `rows[b][p]`: block b's FP8-rounded KV row of position p.
    pub rows: Vec<Vec<Vec<f32>>>,
}

/// What one draft round produced.
pub struct Draft {
    /// `tok[0..block_size]`: the drafts (`tok_1..tok_5`).
    pub tokens: Vec<u32>,
    /// Confidence of each draft.
    pub conf: Vec<f32>,
    /// Per draft position the five largest logits after the markov bias: (id, logit).
    pub top5: Vec<Vec<(u32, f32)>>,
    /// The collapsed rows before the final norm, `[T][dim]`.
    pub x: Vec<f32>,
    /// Per block the streams after it, `[T][hc][dim]`.
    pub streams: Vec<Vec<f32>>,
    /// Per block and row the experts picked.
    pub picks: Vec<Vec<Vec<usize>>>,
}

impl Drafter {
    /// Load the dense tensors of the drafter GGUF (experts are read when used).
    pub fn load(path: &Path, model: &Model) -> Result<Drafter> {
        let set = GgufSet::open_paths(&[path.to_path_buf()]).map_err(|e| e.to_string())?;
        let md = set.metadata();
        let u = |k: &str| md.get_uint(&format!("dflash.{k}")).map(|v| v as usize).map_err(|e| e.to_string());
        let mat = |n: &str| -> Result<Mat> {
            let t = set.require_tensor(n).map_err(|e| e.to_string())?;
            let fmt = QuantFormat::from_ggml_type(t.ty.id()).map_err(|e| format!("{n}: {e}"))?;
            let data = set.read_tensor(t).map_err(|e| e.to_string())?;
            Ok(Mat { fmt, k: t.dims[0] as usize, rows: t.n_rows() as usize, data: Arc::new(data), off: 0 })
        };
        let v = |n: &str| mat(n).map(|m| m.to_f32());
        let c = &model.cfg;
        let n_blocks = u("block_count")?;
        let mut blocks = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let n = |s: &str| format!("blk.{b}.{s}");
            let exp = |s: &str| set.require_tensor(&n(s)).map(|t| t.clone()).map_err(|e| e.to_string());
            blocks.push(DBlock {
                attn_norm: v(&n("attn_norm.weight"))?,
                q_a: mat(&n("attn_q_a.weight"))?,
                q_a_norm: v(&n("attn_q_a_norm.weight"))?,
                q_b: mat(&n("attn_q_b.weight"))?,
                kv: mat(&n("attn_kv.weight"))?,
                kv_norm: v(&n("attn_kv_a_norm.weight"))?,
                sinks: v(&n("attn_sinks.weight"))?,
                out_a: mat(&n("attn_output_a.weight"))?,
                out_b: mat(&n("attn_output_b.weight"))?,
                hc_attn_fn: mat(&n("hc_attn_fn.weight"))?,
                hc_attn_scale: v(&n("hc_attn_scale.weight"))?,
                hc_attn_base: v(&n("hc_attn_base.weight"))?,
                hc_ffn_fn: mat(&n("hc_ffn_fn.weight"))?,
                hc_ffn_scale: v(&n("hc_ffn_scale.weight"))?,
                hc_ffn_base: v(&n("hc_ffn_base.weight"))?,
                ffn_norm: v(&n("ffn_norm.weight"))?,
                gate_inp: mat(&n("ffn_gate_inp.weight"))?,
                probs_b: v(&n("exp_probs_b.bias"))?,
                sh_gate: mat(&n("ffn_gate_shexp.weight"))?,
                sh_up: mat(&n("ffn_up_shexp.weight"))?,
                sh_down: mat(&n("ffn_down_shexp.weight"))?,
                exp_gate: exp("ffn_gate_exps.weight")?,
                exp_up: exp("ffn_up_exps.weight")?,
                exp_down: exp("ffn_down_exps.weight")?,
            });
        }
        let target_layers: Vec<usize> = set
            .read_array("dflash.target_layers")
            .map_err(|e| e.to_string())?
            .into_i32()
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(|x| x as usize)
            .collect();
        let lim = set.read_array("dflash.swiglu_clamp_exp").map_err(|e| e.to_string())?.into_f32().map_err(|e| e.to_string())?[0];
        let main_proj = mat("fc.weight")?;
        let mk_embed = mat("markov_w1.weight")?;
        let head = mat("markov_w2.weight")?;
        let rank = mk_embed.k;
        if main_proj.k != target_layers.len() * c.dim || head.k != rank || head.rows != c.vocab {
            return Err("drafter tensors do not fit the trunk".into());
        }
        let route_scale = md.get_float("dflash.expert_weights_scale").map_err(|e| e.to_string())? as f32;
        let (block_size, top_k, n_experts, ff) =
            (u("block_size")?, u("expert_used_count")?, u("expert_count")?, u("expert_feed_forward_length")?);
        let main_norm = v("enc.output_norm.weight")?;
        let norm = v("output_norm.weight")?;
        let conf_w = v("conf_proj.weight")?;
        let mk_head = head.to_f32();
        Ok(Drafter { set, blocks, main_proj, main_norm, norm, mk_embed, mk_head, conf_w, rank, target_layers, block_size, top_k, n_experts, ff, route_scale, lim })
    }

    /// Seed position `ring.rows[b].len()` from its taps (`[3 * dim]`, the target layers in order). Returns `u`.
    pub fn seed(&self, model: &Model, ring: &mut Ring, taps: &[f32]) -> Vec<f32> {
        let c = &model.cfg;
        ring.rows.resize(self.blocks.len(), Vec::new());
        let u = rms(&matvec(&self.main_proj, taps), &self.main_norm, c.eps);
        for (b, rows) in self.blocks.iter().zip(&mut ring.rows) {
            let p = rows.len();
            let mut kv = rms(&matvec(&b.kv, &u), &b.kv_norm, c.eps);
            rope_tail(&mut kv, &model.freqs_win, p, false);
            fp8_round(&mut kv);
            rows.push(kv);
        }
        u
    }

    fn expert(&self, t: &TensorInfo, e: usize, k: usize, rows: usize) -> Result<Mat> {
        let fmt = QuantFormat::from_ggml_type(t.ty.id()).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; t.expert_len().map_err(|e| e.to_string())? as usize];
        self.set.read_expert_into(t, e as u64, &mut buf).map_err(|e| e.to_string())?;
        Ok(Mat { fmt, k, rows, data: Arc::new(buf), off: 0 })
    }

    /// MoE of one block for the rows `x`.
    fn moe(&self, model: &Model, b: &DBlock, x: &[Vec<f32>], picks: &mut Vec<Vec<usize>>) -> Result<Vec<Vec<f32>>> {
        let d = model.cfg.dim;
        let routes: Vec<(Vec<usize>, Vec<f32>)> = x
            .iter()
            .map(|x| {
                let score: Vec<f32> = matvec(&b.gate_inp, x).iter().map(|&v| route_score(v)).collect();
                assert_eq!(score.len(), self.n_experts);
                let pick = route_pick(&score, &b.probs_b, self.top_k);
                let w = route_weights(&score, &pick, self.route_scale);
                (pick, w)
            })
            .collect();
        let mut mats: HashMap<usize, (Mat, Mat, Mat)> = HashMap::new();
        for &e in routes.iter().flat_map(|r| &r.0) {
            if !mats.contains_key(&e) {
                let m = (
                    self.expert(&b.exp_gate, e, d, self.ff)?,
                    self.expert(&b.exp_up, e, d, self.ff)?,
                    self.expert(&b.exp_down, e, self.ff, d)?,
                );
                mats.insert(e, m);
            }
        }
        let mut jobs: Vec<(&Mat, &[f32])> = Vec::new();
        for (x, (pick, _)) in x.iter().zip(&routes) {
            jobs.push((&b.sh_gate, x));
            jobs.push((&b.sh_up, x));
            for e in pick {
                jobs.push((&mats[e].0, x));
                jobs.push((&mats[e].1, x));
            }
        }
        let gu = matvec_many_x(&jobs, true);
        let act: Vec<Vec<f32>> = gu
            .chunks(2)
            .map(|p| p[0].iter().zip(&p[1]).map(|(&g, &u)| swiglu(g, u, self.lim)).collect())
            .collect();
        let per = 1 + self.top_k;
        let mut jobs2: Vec<(&Mat, &[f32])> = Vec::new();
        for (t, (pick, _)) in routes.iter().enumerate() {
            jobs2.push((&b.sh_down, &act[t * per]));
            for (i, e) in pick.iter().enumerate() {
                jobs2.push((&mats[e].2, &act[t * per + 1 + i]));
            }
        }
        let down = matvec_many_x(&jobs2, true);
        let out = routes
            .iter()
            .enumerate()
            .map(|(t, (_, w))| {
                let mut y = vec![0.0f64; d];
                for (r, &wr) in w.iter().enumerate() {
                    for i in 0..d {
                        y[i] += wr as f64 * down[t * per + 1 + r][i] as f64;
                    }
                }
                (0..d).map(|i| (y[i] + down[t * per][i] as f64) as f32).collect()
            })
            .collect();
        picks.extend(routes.into_iter().map(|r| r.0));
        Ok(out)
    }

    /// Attention of one block: every row attends to the ring's last `window` positions and to the whole block.
    fn attention(&self, model: &Model, b: &DBlock, x: &[Vec<f32>], ring: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let c = &model.cfg;
        let (hd, nh) = (c.head_dim, c.n_heads);
        let freqs = &model.freqs_win;
        let p0 = ring.len();
        let mut jobs: Vec<(&Mat, &[f32])> = Vec::new();
        for x in x {
            jobs.push((&b.q_a, x));
            jobs.push((&b.kv, x));
        }
        let down = matvec_many(&jobs);
        let mut qr = Vec::new();
        let mut kvs = Vec::new();
        for (t, p) in down.chunks(2).enumerate() {
            qr.push(rms(&p[0], &b.q_a_norm, c.eps));
            let mut kv = rms(&p[1], &b.kv_norm, c.eps);
            rope_tail(&mut kv, freqs, p0 + t, false);
            fp8_round(&mut kv);
            kvs.push(kv);
        }
        let jobs: Vec<(&Mat, &[f32])> = qr.iter().map(|q| (&b.q_b, q.as_slice())).collect();
        let qs = matvec_many(&jobs);
        let rows: Vec<&[f32]> = ring[p0.saturating_sub(c.window)..].iter().chain(&kvs).map(|v| v.as_slice()).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let gin = hd * nh / c.o_groups;
        let slices: Vec<Mat> = (0..c.o_groups).map(|g| b.out_a.slice_rows(g * c.o_lora, c.o_lora)).collect();
        qs.into_iter()
            .enumerate()
            .map(|(t, mut q)| {
                for h in 0..nh {
                    rope_tail(&mut q[h * hd..(h + 1) * hd], freqs, p0 + t, false);
                }
                let mut heads: Vec<Vec<f32>> = vec![Vec::new(); nh];
                mat::par_chunks(&mut heads, 4, |first, ch| {
                    for (i, slot) in ch.iter_mut().enumerate() {
                        let h = first + i;
                        *slot = attend(&q[h * hd..(h + 1) * hd], &rows, b.sinks[h], scale).0;
                    }
                });
                let mut o: Vec<f32> = heads.concat();
                for h in 0..nh {
                    rope_tail(&mut o[h * hd..(h + 1) * hd], freqs, p0 + t, true);
                }
                fp8_round(&mut o);
                let jobs: Vec<(&Mat, &[f32])> = (0..c.o_groups).map(|g| (&slices[g], &o[g * gin..(g + 1) * gin])).collect();
                let oa: Vec<f32> = matvec_many(&jobs).into_iter().flatten().collect();
                matvec(&b.out_b, &oa)
            })
            .collect()
    }

    /// The trunk head over several rows at once (each output row decoded once).
    fn head(&self, model: &Model, x: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let w = &model.output;
        let mut out: Vec<[f32; 16]> = vec![[0.0; 16]; w.rows];
        assert!(x.len() <= 16);
        mat::par_chunks(&mut out, 64, |first, ch| {
            let mut buf = vec![0.0f32; w.k];
            for (i, o) in ch.iter_mut().enumerate() {
                w.decode_row(first + i, &mut buf);
                for (t, x) in x.iter().enumerate() {
                    o[t] = mat::dot(&buf, x) as f32;
                }
            }
        });
        (0..x.len()).map(|t| out.iter().map(|o| o[t]).collect()).collect()
    }

    /// Draft after the ring's positions: `y` is the token at position `p0` (not fed to the trunk yet), the other rows
    /// are `noise`. Greedy markov chain.
    pub fn draft(&self, model: &Model, ring: &Ring, y: u32, noise: u32) -> Result<Draft> {
        let c = &model.cfg;
        let d = c.dim;
        let tn = self.block_size;
        let ids: Vec<u32> = std::iter::once(y).chain(std::iter::repeat(noise)).take(tn).collect();
        let mut h: Vec<Vec<f32>> = Vec::with_capacity(tn);
        for &id in &ids {
            let e = model.embed(id)?;
            h.push((0..c.hc).flat_map(|_| e.iter().copied()).collect());
        }
        let mut pre: Vec<Vec<f32>> = vec![{ let mut p = vec![0.0; c.hc]; p[0] = 1.0; p }; tn];
        let mut streams = Vec::new();
        let mut picks = Vec::new();
        for (bi, b) in self.blocks.iter().enumerate() {
            let am: Vec<HcMix> = h.iter().map(|h| model.hc_mix(h, &b.hc_attn_fn, &b.hc_attn_scale, &b.hc_attn_base)).collect();
            let x: Vec<Vec<f32>> = (0..tn).map(|t| rms(&hc_pre(&h[t], &pre[t], d), &b.attn_norm, c.eps)).collect();
            let ao = self.attention(model, b, &x, &ring.rows[bi]);
            for t in 0..tn {
                h[t] = hc_post(&ao[t], &h[t], &am[t], d);
            }
            let fm: Vec<HcMix> = h.iter().map(|h| model.hc_mix(h, &b.hc_ffn_fn, &b.hc_ffn_scale, &b.hc_ffn_base)).collect();
            let x: Vec<Vec<f32>> = (0..tn).map(|t| rms(&hc_pre(&h[t], &am[t].pre, d), &b.ffn_norm, c.eps)).collect();
            let mut pk = Vec::new();
            let m = self.moe(model, b, &x, &mut pk)?;
            picks.push(pk);
            for t in 0..tn {
                h[t] = hc_post(&m[t], &h[t], &fm[t], d);
                pre[t] = fm[t].pre.clone();
            }
            streams.push(h.concat());
        }
        let x: Vec<Vec<f32>> = (0..tn).map(|t| hc_pre(&h[t], &pre[t], d)).collect();
        let xn: Vec<Vec<f32>> = x.iter().map(|x| rms(x, &self.norm, c.eps)).collect();
        let logits = self.head(model, &xn);
        let mut prev = y;
        let (mut tokens, mut conf, mut top5) = (Vec::new(), Vec::new(), Vec::new());
        let mut erow = vec![0.0f32; self.rank];
        for (t, mut lg) in logits.into_iter().enumerate() {
            self.mk_embed.decode_row(prev as usize, &mut erow);
            mat::par_chunks(&mut lg, 4096, |first, ch| {
                for (i, v) in ch.iter_mut().enumerate() {
                    let r = (first + i) * self.rank;
                    *v += mat::dot(&self.mk_head[r..r + self.rank], &erow) as f32;
                }
            });
            // confidence of this draft: the collapsed row and the markov embedding of the token before it
            let a = mat::dot(&self.conf_w[..d], &x[t]) + mat::dot(&self.conf_w[d..], &erow);
            conf.push((1.0 / (1.0 + (-a).exp())) as f32);
            let order = |a: &usize, b: &usize| lg[*b].partial_cmp(&lg[*a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(b));
            let mut idx: Vec<usize> = (0..lg.len()).collect();
            idx.select_nth_unstable_by(5, order);
            idx.truncate(5);
            idx.sort_by(order);
            prev = idx[0] as u32;
            tokens.push(prev);
            top5.push(idx.iter().map(|&i| (i as u32, lg[i])).collect());
        }
        Ok(Draft { tokens, conf, top5, x: x.concat(), streams, picks })
    }

    /// The taps of one trunk position: the streams' mean entering each target layer (= after the layer before it),
    /// taken from the trace of a `forward(.., keep_hidden = true)`. `shift`: move the layers (0 = as specified).
    pub fn taps(&self, model: &Model, hidden: &[Vec<f32>], shift: isize) -> Vec<f32> {
        let (d, hc) = (model.cfg.dim, model.cfg.hc);
        let mut out = Vec::with_capacity(self.target_layers.len() * d);
        for &l in &self.target_layers {
            let h = &hidden[(l as isize - 1 + shift) as usize];
            let w = vec![1.0 / hc as f32; hc];
            out.extend(hc_pre(h, &w, d));
        }
        out
    }
}
