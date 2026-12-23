//! Qwen4-35B-A3B: how each tensor of the Q8_0 GGUF is built from the NVFP4 safetensors folder.
//!
//! [`source`] names the parts, [`shape`] gives the size and [`load`] decodes any rows of the
//! result to f32. Shapes here are `rows x cols` with `cols` the fast axis (GGUF `dims[0]`,
//! the last safetensors axis); a linear weight needs no transpose, only the two notations differ.
//! The rules (renames, merges, +1 on norm weights, value-head order) are those of the GGUF
//! converter and were checked against the numbers by `st_check`.

use crate::{err, Dtype, Error, Result, StSet};
use ds_quant::{nvfp4, QuantFormat};

pub const LAYERS: u32 = 40;
/// GGUF block 40 is the MTP draft layer (`mtp.*` in safetensors).
pub const MTP_BLOCK: u32 = 40;
pub const EXPERTS: u64 = 256;
pub const PLE_SHARDS: usize = 128;

const K_HEADS: usize = 16;
const V_HEADS: usize = 32;

/// GGUF order of the value heads is `[j * 16 + k]`, the checkpoint's is `[k * 2 + j]`. The 32
/// blocks of `unit` rows (or columns) starting at `start` are moved; the rest stays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VHeads {
    pub start: usize,
    pub unit: usize,
}

impl VHeads {
    /// Whether `len` indices hold all the blocks that move.
    fn fits(self, len: u64) -> bool {
        len >= self.start.saturating_add(self.unit.saturating_mul(V_HEADS)) as u64
    }

    /// The checkpoint index that goes to GGUF index `i`.
    pub fn source_index(self, i: usize) -> usize {
        match i.checked_sub(self.start) {
            Some(k) if k < V_HEADS * self.unit => {
                let (head, off) = (k / self.unit, k % self.unit);
                self.start + (head % K_HEADS * (V_HEADS / K_HEADS) + head / K_HEADS) * self.unit + off
            }
            _ => i,
        }
    }
}

/// A run of rows of one checkpoint tensor.
#[derive(Clone, Debug)]
pub struct Part {
    pub name: String,
    /// First row taken.
    pub first_row: u64,
    /// Rows taken; `None` for all from `first_row` on.
    pub rows: Option<u64>,
    /// Row order within the part.
    pub row_order: Option<VHeads>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Join {
    /// The parts follow each other as rows.
    Rows,
    /// Each row is the parts' rows side by side.
    Cols,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Same,
    /// RMSNorm weights: the GGUF holds `1 + stored`.
    PlusOne,
    /// `-exp(A_log)`.
    NegExp,
}

/// The recipe of one GGUF matrix (for an expert tensor: of one expert).
#[derive(Clone, Debug)]
pub struct Source {
    pub parts: Vec<Part>,
    pub join: Join,
    pub op: Op,
    /// Column order within a row.
    pub col_order: Option<VHeads>,
}

fn part(name: impl Into<String>) -> Part {
    Part { name: name.into(), first_row: 0, rows: None, row_order: None }
}

fn one(p: Part) -> Source {
    Source { parts: vec![p], join: Join::Rows, op: Op::Same, col_order: None }
}

fn rows_of(parts: Vec<Part>) -> Source {
    Source { parts, join: Join::Rows, op: Op::Same, col_order: None }
}

/// The recipe for GGUF tensor `gguf`; `expert` matters for the `*_exps` tensors only.
/// `None` for a name this model does not have a rule for.
pub fn source(gguf: &str, expert: u64) -> Option<Source> {
    const LM: &str = "model.language_model.";
    let copy = |n: String| Some(one(part(n)));
    let plus_one = |n: String| Some(Source { op: Op::PlusOne, ..one(part(n)) });
    let vrows = |n: String, start, unit| Part { row_order: Some(VHeads { start, unit }), ..part(n) };
    match gguf {
        "token_embd.weight" => return copy(format!("{LM}embed_tokens.weight")),
        "output.weight" => return copy("lm_head.weight".into()),
        "per_layer_token_embd.weight" => {
            let shard = |i| part(format!("{LM}layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"));
            return Some(rows_of((0..PLE_SHARDS).map(shard).collect()));
        }
        "output_hc_down.weight" => return copy(format!("{LM}hyper_connection_mixer.input_mix_weight_down.weight")),
        "output_hc_up.weight" => return copy(format!("{LM}hyper_connection_mixer.input_mix_weight_up.weight")),
        "output_hc_norm.weight" => return plus_one(format!("{LM}hyper_connection_mixer.hc_norm.weight")),
        _ => {}
    }
    let (block, rest) = gguf.strip_prefix("blk.")?.split_once('.')?;
    let block: u32 = block.parse().ok().filter(|&b| b <= MTP_BLOCK)?;
    let mtp = block == MTP_BLOCK;
    let l = if mtp { "mtp.layers.0.".to_string() } else { format!("{LM}layers.{block}.") };
    if let Some(n) = rest.strip_prefix("nextn.").filter(|_| mtp) {
        return match n {
            "eh_proj.weight" => Some(Source {
                join: Join::Cols,
                ..rows_of(vec![part("mtp.fc_embedding.weight"), part("mtp.fc_hidden.weight")])
            }),
            "enorm.weight" => plus_one("mtp.pre_fc_norm_embedding.weight".into()),
            "hnorm.weight" => plus_one("mtp.pre_fc_norm_hidden.weight".into()),
            "hc_head_down.weight" => copy("mtp.hyper_connection_mixer.input_mix_weight_down.weight".into()),
            "hc_head_up.weight" => copy("mtp.hyper_connection_mixer.input_mix_weight_up.weight".into()),
            "hc_head_norm.weight" => plus_one("mtp.hyper_connection_mixer.hc_norm.weight".into()),
            _ => None,
        };
    }
    for (prefix, hc) in [("hc_attn_", "attn_hyper_connection."), ("hc_ffn_", "mlp_hyper_connection.")] {
        if let Some(n) = rest.strip_prefix(prefix) {
            let hc = format!("{l}{hc}");
            return match n {
                "norm.weight" => plus_one(format!("{hc}hc_norm.weight")),
                "up.weight" => copy(format!("{hc}input_mix_weight_up.weight")),
                "down_inject.weight" => Some(rows_of(vec![
                    part(format!("{hc}input_mix_weight_down.weight")),
                    part(format!("{hc}block_inject_weight.weight")),
                ])),
                _ => None,
            };
        }
    }
    if let Some(p) = rest.strip_prefix("ffn_").and_then(|r| r.strip_suffix("_exps.weight")) {
        if expert >= EXPERTS || !["gate", "up", "down"].contains(&p) {
            return None;
        }
        if !mtp {
            return copy(format!("{l}mlp.experts.{expert}.{p}_proj.weight"));
        }
        // The draft layer's experts are two stacked BF16 tensors; gate and up share one.
        let (name, first_row, rows) = match p {
            "gate" => ("gate_up_proj", expert * 1024, 512),
            "up" => ("gate_up_proj", expert * 1024 + 512, 512),
            _ => ("down_proj", expert * 2048, 2048),
        };
        return Some(one(Part { first_row, rows: Some(rows), ..part(format!("{l}mlp.experts.{name}")) }));
    }
    let la = format!("{l}linear_attn.");
    let sa = format!("{l}self_attn.");
    let ple = format!("{l}ple.");
    match rest {
        "attn_qkv_gate.weight" => Some(rows_of(vec![
            vrows(format!("{la}in_proj_qkv.weight"), 4096, 128),
            vrows(format!("{la}in_proj_z.weight"), 0, 128),
        ])),
        // beta is in_proj_b, alpha is in_proj_a
        "ssm_beta_alpha.weight" => Some(rows_of(vec![
            vrows(format!("{la}in_proj_b.weight"), 0, 1),
            vrows(format!("{la}in_proj_a.weight"), 0, 1),
        ])),
        "ssm_conv1d.weight" => Some(one(vrows(format!("{la}conv1d.weight"), 4096, 128))),
        "ssm_a" | "ssm_dt.bias" => {
            let (n, op) = if rest == "ssm_a" { ("A_log", Op::NegExp) } else { ("dt_bias", Op::Same) };
            Some(Source { op, col_order: Some(VHeads { start: 0, unit: 1 }), ..one(part(format!("{la}{n}"))) })
        }
        "ssm_norm.weight" => copy(format!("{la}norm.weight")),
        "ssm_out.weight" => Some(Source {
            col_order: Some(VHeads { start: 0, unit: 128 }),
            ..one(part(format!("{la}out_proj.weight")))
        }),
        "attn_q.weight" => copy(format!("{sa}q_proj.weight")),
        "attn_k.weight" => copy(format!("{sa}k_proj.weight")),
        "attn_v.weight" => copy(format!("{sa}v_proj.weight")),
        "attn_output.weight" => copy(format!("{sa}o_proj.weight")),
        "attn_q_norm.weight" => plus_one(format!("{sa}q_norm.weight")),
        "attn_k_norm.weight" => plus_one(format!("{sa}k_norm.weight")),
        "indexer.q_proj.weight" | "indexer.k_proj.weight" => {
            let (first_row, rows) = if rest == "indexer.q_proj.weight" { (0, 512) } else { (512, 128) };
            Some(one(Part { first_row, rows: Some(rows), ..part(format!("{sa}indexer.index_qk_proj.weight")) }))
        }
        "indexer.q_norm.weight" => plus_one(format!("{sa}indexer.q_layernorm.weight")),
        "indexer.k_norm.weight" => plus_one(format!("{sa}indexer.k_layernorm.weight")),
        "ffn_gate_inp.weight" => copy(format!("{l}mlp.gate.weight")),
        "ffn_gate_inp_shexp.weight" => copy(format!("{l}mlp.shared_expert_gate.weight")),
        "ffn_gate_shexp.weight" => copy(format!("{l}mlp.shared_expert.gate_proj.weight")),
        "ffn_up_shexp.weight" => copy(format!("{l}mlp.shared_expert.up_proj.weight")),
        "ffn_down_shexp.weight" => copy(format!("{l}mlp.shared_expert.down_proj.weight")),
        "ple_key.weight" => copy(format!("{ple}key_proj.weight")),
        "ple_value.weight" => copy(format!("{ple}value_proj.weight")),
        "ple_conv1d.weight" => copy(format!("{ple}conv1d.weight")),
        "ple_norm_key.weight" => plus_one(format!("{ple}norm_key.weight")),
        "ple_norm_query.weight" => plus_one(format!("{ple}norm_query.weight")),
        "ple_norm_conv.weight" => plus_one(format!("{ple}norm_conv.weight")),
        _ => None,
    }
}

/// The names of the scale tensors that go with `name` when its dtype needs them: NVFP4
/// (`weight_scale`, `weight_scale_2`) or FP8 (`weight_scale`, one per table).
pub fn scale_names(st: &StSet, name: &str) -> Result<Vec<String>> {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    Ok(match st.require(name)?.dtype {
        Dtype::U8 => vec![format!("{stem}.weight_scale"), format!("{stem}.weight_scale_2")],
        // The 128 PLE shards share one scale.
        Dtype::F8E4M3 => vec![format!("{}.weight_scale", stem.rsplit_once(".shard_").map_or(stem, |s| s.0))],
        _ => Vec::new(),
    })
}

/// `rows x cols` of a whole checkpoint tensor in values (NVFP4 bytes hold two).
fn matrix(st: &StSet, name: &str) -> Result<(u64, u64)> {
    let t = st.require(name)?;
    let Some((&last, lead)) = t.shape.split_last() else {
        return Ok((1, 1));
    };
    // conv1d is stored as [channels, 1, taps]; rows is the product of everything but the last.
    let rows = lead.iter().product();
    Ok((rows, if t.dtype == Dtype::U8 { last.saturating_mul(2) } else { last }))
}

/// The scale tensors of `name` are there and have the dtype and shape its own dtype asks for.
fn check_scales(st: &StSet, name: &str) -> Result<()> {
    let names = scale_names(st, name)?;
    let one_f32 = |n: &str| match st.require(n)? {
        t if t.dtype == Dtype::F32 && t.len == 4 => Ok(()),
        _ => err(format!("{n}: not one F32")),
    };
    match st.require(name)?.dtype {
        Dtype::U8 => {
            let ((rows, cols), g) = (matrix(st, name)?, nvfp4::GROUP as u64);
            if cols % g != 0 || st.require(&names[0])?.dtype != Dtype::F8E4M3 || matrix(st, &names[0])? != (rows, cols / g) {
                return err(format!("{name}: weight_scale does not fit"));
            }
            one_f32(&names[1])
        }
        Dtype::F8E4M3 => one_f32(&names[0]),
        _ => Ok(()),
    }
}

/// `(rows, cols)` of one part.
fn part_shape(st: &StSet, p: &Part) -> Result<(u64, u64)> {
    let (rows, cols) = matrix(st, &p.name)?;
    let take = p.rows.unwrap_or(rows.saturating_sub(p.first_row));
    if p.first_row.checked_add(take).map_or(true, |e| e > rows) {
        return err(format!("{}: rows {}+{take} of {rows}", p.name, p.first_row));
    }
    if p.row_order.is_some_and(|o| !o.fits(take)) {
        return err(format!("{}: {take} rows are too few for the value heads", p.name));
    }
    check_scales(st, &p.name)?;
    Ok((take, cols))
}

/// `(rows, cols)` of the GGUF matrix the recipe makes.
pub fn shape(st: &StSet, src: &Source) -> Result<(u64, u64)> {
    let mut total: Option<(u64, u64)> = None;
    for p in &src.parts {
        let (r, c) = part_shape(st, p)?;
        total = Some(match (total, src.join) {
            // A vector (1-D) next to matrices of the same width counts as one row each.
            (None, _) => (r, c),
            // Zero-size tensors may claim any other dimension, so the sums can overflow.
            (Some((tr, tc)), Join::Rows) if tc == c && tr.checked_add(r).is_some() => (tr + r, tc),
            (Some((tr, tc)), Join::Cols) if tr == r && tc.checked_add(c).is_some() => (tr, tc + c),
            _ => return err(format!("{}: does not fit the parts before it", p.name)),
        });
    }
    let total = total.ok_or_else(|| Error("a recipe without parts".into()))?;
    if src.col_order.is_some_and(|o| !o.fits(total.1)) {
        return err(format!("{}: {} columns are too few for the value heads", src.parts[0].name, total.1));
    }
    Ok(total)
}

fn read_bytes(st: &StSet, name: &str, start: u64, len: usize) -> Result<Vec<u8>> {
    let mut b = vec![0u8; len];
    st.read_range(st.require(name)?, start, &mut b)?;
    Ok(b)
}

fn scalar_f32(st: &StSet, name: &str) -> Result<f32> {
    let t = st.require(name)?;
    if t.dtype != Dtype::F32 || t.len != 4 {
        return err(format!("{name}: not one F32"));
    }
    let b = read_bytes(st, name, 0, 4)?;
    let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    if !v.is_finite() {
        return err(format!("{name}: scale {v}"));
    }
    Ok(v)
}

/// Decodes whole rows `first .. first + out.len() / cols` of one checkpoint tensor.
pub fn decode_rows(st: &StSet, name: &str, first: u64, out: &mut [f32]) -> Result<()> {
    let (rows, cols) = matrix(st, name)?;
    let n = out.len() as u64;
    if cols == 0 || n % cols != 0 || first.checked_add(n / cols).map_or(true, |e| e > rows) {
        return err(format!("{name}: {n} values from row {first} of {rows} x {cols}"));
    }
    check_scales(st, name)?;
    let at = first * cols;
    let dtype = st.require(name)?.dtype;
    let scales = scale_names(st, name)?;
    let bad = |e: ds_quant::QuantError| Error(format!("{name}: {e}"));
    match dtype {
        Dtype::U8 => {
            let g = nvfp4::GROUP as u64;
            let weight = read_bytes(st, name, at / 2, out.len() / 2)?;
            let scale = read_bytes(st, &scales[0], at / g, out.len() / nvfp4::GROUP)?;
            // Scales are positive numbers: 0x7f and every code with the sign bit are not.
            if let Some(c) = scale.iter().find(|&&c| c >= 0x7f) {
                return err(format!("{}: scale code {c:#04x}", scales[0]));
            }
            nvfp4::decode(&weight, &scale, scalar_f32(st, &scales[1])?, out).map_err(bad)
        }
        Dtype::F8E4M3 => {
            let factor = scalar_f32(st, &scales[0])?;
            nvfp4::decode_e4m3(&read_bytes(st, name, at, out.len())?, factor, out).map_err(bad)
        }
        Dtype::BF16 | Dtype::F32 => {
            let f = if dtype == Dtype::BF16 { QuantFormat::BF16 } else { QuantFormat::F32 };
            let size = f.block_bytes();
            let bytes = read_bytes(st, name, at * size as u64, out.len() * size)?;
            ds_quant::decode_blocks(f, &bytes, out).map_err(bad)
        }
        d => err(format!("{name}: no decoder for {}", d.name())),
    }
}

/// Decodes rows `first .. first + out.len() / cols` of the GGUF matrix described by `src`.
pub fn load(st: &StSet, src: &Source, first: u64, out: &mut [f32]) -> Result<()> {
    let (rows, cols) = shape(st, src)?;
    let (cols, n) = (cols as usize, out.len());
    if cols == 0 || n % cols != 0 || first.checked_add((n / cols) as u64).map_or(true, |e| e > rows) {
        return err(format!("{n} values from row {first} of {rows} x {cols}"));
    }
    let end = first + (n / cols) as u64;
    let (mut base_row, mut base_col) = (0u64, 0usize);
    for p in &src.parts {
        let (prows, pcols) = part_shape(st, p)?;
        let pcols = pcols as usize;
        // The rows of this part that were asked for.
        let lo = first.saturating_sub(base_row).min(prows);
        let hi = end.saturating_sub(base_row).min(prows);
        let source_row = |r: u64| p.first_row + p.row_order.map_or(r, |o| o.source_index(r as usize) as u64);
        let mut r = lo;
        while r < hi {
            // One read for a run of rows that are neighbours in the file.
            let mut run = 1;
            while r + run < hi && source_row(r + run) == source_row(r) + run {
                run += 1;
            }
            let row = (base_row + r - first) as usize;
            if pcols == cols {
                decode_rows(st, &p.name, source_row(r), &mut out[row * cols..(row + run as usize) * cols])?;
            } else {
                let mut tmp = vec![0.0f32; run as usize * pcols];
                decode_rows(st, &p.name, source_row(r), &mut tmp)?;
                for (i, t) in tmp.chunks_exact(pcols).enumerate() {
                    let at = (row + i) * cols + base_col;
                    out[at..at + pcols].copy_from_slice(t);
                }
            }
            r += run;
        }
        match src.join {
            Join::Rows => base_row += prows,
            Join::Cols => base_col += pcols,
        }
    }
    if let Some(o) = src.col_order {
        let mut tmp = vec![0.0f32; cols];
        for row in out.chunks_exact_mut(cols) {
            tmp.copy_from_slice(row);
            for (i, v) in row.iter_mut().enumerate() {
                *v = tmp[o.source_index(i)];
            }
        }
    }
    match src.op {
        Op::Same => {}
        Op::PlusOne => out.iter_mut().for_each(|v| *v += 1.0),
        Op::NegExp => out.iter_mut().for_each(|v| *v = -v.exp()),
    }
    Ok(())
}

/// Why a checkpoint tensor has no place in the Q8_0 GGUF tensors; `None` if it should have one.
pub fn not_in_gguf(name: &str) -> Option<&'static str> {
    if name.starts_with("model.visual.") {
        Some("vision tower (the Q8_0 folder has no mmproj file)")
    } else if name.ends_with(".input_scale") {
        Some("static activation scale of W4A4 (no GGUF slot)")
    } else if [".layer_multipliers", ".ngram_heads_offsets", ".ngram_heads_vocab_sizes"].iter().any(|s| name.ends_with(s)) {
        Some("GGUF metadata qwen4exp.ple.*, not a tensor")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn value_heads_move_from_grouped_to_tiled() {
        let o = VHeads { start: 0, unit: 1 };
        assert_eq!([0, 1, 15, 16, 17, 31, 32].map(|i| o.source_index(i)), [0, 2, 30, 1, 3, 31, 32]);
        let o = VHeads { start: 4096, unit: 128 };
        assert_eq!([0, 4095, 4096 + 128 + 5, 4096 + 16 * 128, 8191].map(|i| o.source_index(i)), [0, 4095, 4096 + 256 + 5, 4096 + 128, 8191]);
        let mut all: Vec<usize> = (0..8192).map(|i| o.source_index(i)).collect();
        all.sort_unstable();
        assert!(all.iter().enumerate().all(|(i, &v)| i == v));
    }

    #[test]
    fn unknown_names_have_no_recipe() {
        for n in ["blk.41.attn_q.weight", "blk.x.attn_q.weight", "blk.0.nextn.enorm.weight", "blk.0.ffn_left_exps.weight", "v.post_ln.weight", "blk.0", ""] {
            assert!(source(n, 0).is_none(), "{n}");
        }
        assert!(source("blk.0.ffn_up_exps.weight", 256).is_none());
    }
}
