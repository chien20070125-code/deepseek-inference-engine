//! The model: configuration from the GGUF metadata, weights held as their GGUF bytes in RAM (experts and Engram rows
//! read from the files when used), the per-sequence state, and the forward pass of one token.

use crate::engram::EngramHash;
use crate::mat::{matvec, matvec_many, matvec_many_x, Mat};
use crate::ops::*;
use ds_gguf::{GgufSet, TensorInfo};
use ds_quant::QuantFormat;
use std::collections::HashMap;
use std::sync::Arc;

/// Errors of loading / running.
pub type Result<T> = std::result::Result<T, String>;

/// Hyper-parameters.
#[derive(Clone, Debug)]
pub struct Config {
    pub n_layers: usize,
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub q_lora: usize,
    pub o_lora: usize,
    pub o_groups: usize,
    pub window: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub ff: usize,
    pub route_scale: f32,
    pub swiglu_limit: f32,
    pub hc: usize,
    pub hc_iters: usize,
    pub hc_eps: f32,
    pub eps: f32,
    pub ratios: Vec<usize>,
    pub kv_src: Vec<usize>,
    pub ix_src: Vec<usize>,
    pub ix_heads: usize,
    pub ix_dim: usize,
    pub ix_topk: usize,
    pub cand_src: usize,
    pub cand_blocks: usize,
    pub cand_block: usize,
    pub engram_layers: Vec<usize>,
    pub engram_dim: usize,
    pub vocab: usize,
    pub rope_base: f64,
    pub comp_rope_base: f64,
    pub yarn_factor: f64,
    pub yarn_orig: u64,
    pub yarn_beta_fast: f64,
    pub yarn_beta_slow: f64,
}

fn arr_u64(set: &GgufSet, key: &str) -> Result<Vec<u64>> {
    let a = set.read_array(key).map_err(|e| e.to_string())?;
    let v: Vec<u64> = match a {
        ds_gguf::MetaArray::U32(v) => v.into_iter().map(|x| x as u64).collect(),
        ds_gguf::MetaArray::I32(v) => v.into_iter().map(|x| x as u64).collect(),
        ds_gguf::MetaArray::U64(v) => v,
        ds_gguf::MetaArray::I64(v) => v.into_iter().map(|x| x as u64).collect(),
        other => return Err(format!("{key}: unexpected array type {}", other.elem_name())),
    };
    Ok(v)
}

impl Config {
    /// Read from the GGUF metadata (`deepseek41.*`).
    pub fn from_gguf(set: &GgufSet) -> Result<Config> {
        let m = set.metadata();
        let u = |k: &str| m.get_uint(&format!("deepseek41.{k}")).map(|v| v as usize).map_err(|e| e.to_string());
        let f = |k: &str| m.get_float(&format!("deepseek41.{k}")).map_err(|e| e.to_string());
        let lim = set.read_array("deepseek41.swiglu_clamp_exp").map_err(|e| e.to_string())?.into_f32().map_err(|e| e.to_string())?;
        if lim.iter().any(|&v| v != lim[0]) {
            return Err("swiglu_clamp_exp differs between layers (the reference takes one value)".into());
        }
        let ratios = arr_u64(set, "deepseek41.attention.compress_ratios")?.into_iter().map(|v| v as usize).collect();
        let tokens = m.get_array_ref("tokenizer.ggml.token_type").map_err(|e| e.to_string())?.len as usize;
        Ok(Config {
            n_layers: u("block_count")?,
            dim: u("embedding_length")?,
            n_heads: u("attention.head_count")?,
            head_dim: u("attention.key_length")?,
            rope_dim: u("rope.dimension_count")?,
            q_lora: u("attention.q_lora_rank")?,
            o_lora: u("attention.output_lora_rank")?,
            o_groups: u("attention.output_group_count")?,
            window: u("attention.sliding_window")?,
            n_experts: u("expert_count")?,
            top_k: u("expert_used_count")?,
            ff: u("expert_feed_forward_length")?,
            route_scale: f("expert_weights_scale")? as f32,
            swiglu_limit: lim[0],
            hc: u("hyper_connection.count")?,
            hc_iters: u("hyper_connection.sinkhorn_iterations")?,
            hc_eps: f("hyper_connection.epsilon")? as f32,
            eps: f("attention.layer_norm_rms_epsilon")? as f32,
            ratios,
            kv_src: arr_u64(set, "deepseek41.attention.kv_source_layers")?.into_iter().map(|v| v as usize).collect(),
            ix_src: arr_u64(set, "deepseek41.attention.indexer.source_layers")?.into_iter().map(|v| v as usize).collect(),
            ix_heads: u("attention.indexer.head_count")?,
            ix_dim: u("attention.indexer.key_length")?,
            ix_topk: u("attention.indexer.top_k")?,
            cand_src: u("attention.indexer.candidate_source_layer")?,
            cand_blocks: u("attention.indexer.candidate_top_k_blocks")?,
            cand_block: u("attention.indexer.candidate_block_size")?,
            engram_layers: arr_u64(set, "deepseek41.ple.layers")?.into_iter().map(|v| v as usize).collect(),
            engram_dim: u("embedding_length_per_layer_input")?,
            vocab: tokens,
            rope_base: f("rope.freq_base")?,
            comp_rope_base: f("attention.compress_rope_freq_base")?,
            yarn_factor: f("rope.scaling.factor")?,
            yarn_orig: u("rope.scaling.original_context_length")? as u64,
            yarn_beta_fast: f("rope.scaling.yarn_beta_fast")?,
            yarn_beta_slow: f("rope.scaling.yarn_beta_slow")?,
        })
    }

    /// The KV source a ratio > 0 layer reads: the latest source `<= l` (`impl_load.inc:1401-1447`).
    pub fn kv_source_of(&self, l: usize) -> Option<usize> {
        self.kv_src.iter().copied().filter(|&s| s <= l).max()
    }
}

/// Weights of one trunk block (dense parts in RAM; the three expert tensors addressed in the file).
pub struct Block {
    pub attn_norm: Vec<f32>,
    pub q_a: Mat,
    pub q_a_norm: Vec<f32>,
    pub q_b: Mat,
    pub kv: Mat,
    pub kv_norm: Vec<f32>,
    pub sinks: Vec<f32>,
    pub out_a: Mat,
    pub out_b: Mat,
    pub comp_kv: Option<Mat>,
    pub comp_gate: Option<Mat>,
    pub comp_norm: Option<Vec<f32>>,
    pub ix_k: Option<Mat>,
    pub ix_k_norm: Option<Vec<f32>>,
    pub ix_q_b: Option<Mat>,
    pub ix_proj: Option<Mat>,
    pub hc_attn_fn: Mat,
    pub hc_attn_scale: Vec<f32>,
    pub hc_attn_base: Vec<f32>,
    pub hc_ffn_fn: Mat,
    pub hc_ffn_scale: Vec<f32>,
    pub hc_ffn_base: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub gate_inp: Mat,
    pub probs_b: Vec<f32>,
    /// V1: routing bias of picture positions (`exp_probs_b_vl`), when the set has it.
    pub probs_b_vl: Option<Vec<f32>>,
    pub sh_gate: Mat,
    pub sh_up: Mat,
    pub sh_down: Mat,
    pub exp_gate: TensorInfo,
    pub exp_up: TensorInfo,
    pub exp_down: TensorInfo,
    pub engram_kv: Option<Mat>,
    pub engram_gate: Option<Vec<f32>>,
}

/// The loaded model.
pub struct Model {
    pub cfg: Config,
    pub set: GgufSet,
    pub blocks: Vec<Block>,
    pub tok_embd: TensorInfo,
    pub output: Mat,
    pub output_norm: Vec<f32>,
    pub engram_table: TensorInfo,
    pub hash: EngramHash,
    pub freqs_win: Vec<f32>,
    pub freqs_comp: Vec<f32>,
    /// Bytes of dense weights held in RAM.
    pub ram_bytes: u64,
    /// Switches for experiments (all false = the model as specified).
    pub opts: Options,
}

/// Switches for localising a fault (all off by default).
#[derive(Clone, Debug, Default)]
pub struct Options {
    /// Skip the Engram layers.
    pub no_engram: bool,
    /// Do not attend to compressed rows (window only).
    pub no_compressed: bool,
    /// Test only: replace the indexer top-k (512) by a smaller number, so the scoring path runs on short prompts.
    pub ix_topk: Option<usize>,
    /// Test only (P4c): replace the number of candidate blocks (2048) by a smaller one, so the candidate path of layer 20 and
    /// the restriction of the later index sources run on short prompts.
    pub cand_blocks: Option<usize>,
    /// Test only (P4c): run the blocks `0 ..= stop_after` and skip the rest; `forward` then returns no logits.
    pub stop_after: Option<usize>,
}

pub(crate) fn load_mat(set: &GgufSet, name: &str, ram: &mut u64) -> Result<Mat> {
    let t = set.require_tensor(name).map_err(|e| e.to_string())?;
    let fmt = QuantFormat::from_ggml_type(t.ty.id()).map_err(|e| format!("{name}: {e}"))?;
    let data = set.read_tensor(t).map_err(|e| e.to_string())?;
    *ram += data.len() as u64;
    Ok(Mat { fmt, k: t.dims[0] as usize, rows: t.n_rows() as usize, data: Arc::new(data), off: 0 })
}

fn load_vec(set: &GgufSet, name: &str, ram: &mut u64) -> Result<Vec<f32>> {
    Ok(load_mat(set, name, ram)?.to_f32())
}

/// The Engram hash tables from the GGUF metadata (split out of [`Model::load`]: the GPU engine needs only these).
pub fn engram_hash(set: &GgufSet) -> Result<EngramHash> {
    let md = set.metadata();
    let token_map = set.read_array("deepseek41.engram.token_map").map_err(|e| e.to_string())?.into_i32().map_err(|e| e.to_string())?;
    let pad_id = md.get_uint("deepseek41.engram.pad_token_id").map_err(|e| e.to_string())? as usize;
    Ok(EngramHash {
        picture: None,
        pad: token_map[pad_id] as i64,
        token_map,
        mult: arr_u64(set, "deepseek41.ple.layer_multipliers")?,
        sizes: arr_u64(set, "deepseek41.ple.head_vocab_sizes")?,
        offsets: arr_u64(set, "deepseek41.ple.head_offsets")?,
        ngram: md.get_uint("deepseek41.ple.ngram_size").map_err(|e| e.to_string())? as usize,
        heads: md.get_uint("deepseek41.ple.heads_per_ngram").map_err(|e| e.to_string())? as usize,
    })
}

impl Model {
    /// Open the 7 shard files (`paths`) and load every dense weight into RAM.
    pub fn load(paths: &[std::path::PathBuf], opts: Options, progress: &mut dyn FnMut(&str)) -> Result<Model> {
        Self::load_filtered(paths, opts, &|_| true, progress)
    }

    /// [`Model::load`] with a filter: tensors whose name `keep` refuses are not read and stay empty (a [`Mat`] of 0 rows, an
    /// empty vector), so the engine can hold only what its CPU steps use (compressor, indexer, embedding, Engram hash).
    /// `forward` needs every tensor.
    pub fn load_filtered(paths: &[std::path::PathBuf], opts: Options, keep: &dyn Fn(&str) -> bool, progress: &mut dyn FnMut(&str)) -> Result<Model> {
        let set = GgufSet::open_paths(paths).map_err(|e| e.to_string())?;
        let cfg = Config::from_gguf(&set)?;
        let mut ram = 0u64;
        let mut blocks = Vec::with_capacity(cfg.n_layers);
        // (shadow the free loaders: skip what `keep` refuses)
        let load_mat = |set: &GgufSet, name: &str, ram: &mut u64| -> Result<Mat> {
            if keep(name) {
                load_mat(set, name, ram)
            } else {
                Ok(Mat { fmt: QuantFormat::F32, k: 0, rows: 0, data: Arc::new(Vec::new()), off: 0 })
            }
        };
        let load_vec = |set: &GgufSet, name: &str, ram: &mut u64| -> Result<Vec<f32>> {
            if keep(name) {
                load_vec(set, name, ram)
            } else {
                Ok(Vec::new())
            }
        };
        for l in 0..cfg.n_layers {
            progress(&format!("loading block {l}"));
            let n = |s: &str| format!("blk.{l}.{s}");
            let has = |s: &str| set.tensor(&n(s)).is_some() && keep(&n(s));
            let opt_mat = |s: &str, ram: &mut u64| -> Result<Option<Mat>> {
                if has(s) {
                    Ok(Some(load_mat(&set, &n(s), ram)?))
                } else {
                    Ok(None)
                }
            };
            let opt_vec = |s: &str, ram: &mut u64| -> Result<Option<Vec<f32>>> {
                if has(s) {
                    Ok(Some(load_vec(&set, &n(s), ram)?))
                } else {
                    Ok(None)
                }
            };
            let exp = |s: &str| set.require_tensor(&n(s)).map(|t| t.clone()).map_err(|e| e.to_string());
            let b = Block {
                attn_norm: load_vec(&set, &n("attn_norm.weight"), &mut ram)?,
                q_a: load_mat(&set, &n("attn_q_a.weight"), &mut ram)?,
                q_a_norm: load_vec(&set, &n("attn_q_a_norm.weight"), &mut ram)?,
                q_b: load_mat(&set, &n("attn_q_b.weight"), &mut ram)?,
                kv: load_mat(&set, &n("attn_kv.weight"), &mut ram)?,
                kv_norm: load_vec(&set, &n("attn_kv_a_norm.weight"), &mut ram)?,
                sinks: load_vec(&set, &n("attn_sinks.weight"), &mut ram)?,
                out_a: load_mat(&set, &n("attn_output_a.weight"), &mut ram)?,
                out_b: load_mat(&set, &n("attn_output_b.weight"), &mut ram)?,
                comp_kv: opt_mat("attn_compressor_kv.weight", &mut ram)?,
                comp_gate: opt_mat("attn_compressor_gate.weight", &mut ram)?,
                comp_norm: opt_vec("attn_compressor_norm.weight", &mut ram)?,
                ix_k: opt_mat("indexer.attn_k.weight", &mut ram)?,
                ix_k_norm: opt_vec("indexer.k_norm.weight", &mut ram)?,
                ix_q_b: opt_mat("indexer.attn_q_b.weight", &mut ram)?,
                ix_proj: opt_mat("indexer.proj.weight", &mut ram)?,
                hc_attn_fn: load_mat(&set, &n("hc_attn_fn.weight"), &mut ram)?,
                hc_attn_scale: load_vec(&set, &n("hc_attn_scale.weight"), &mut ram)?,
                hc_attn_base: load_vec(&set, &n("hc_attn_base.weight"), &mut ram)?,
                hc_ffn_fn: load_mat(&set, &n("hc_ffn_fn.weight"), &mut ram)?,
                hc_ffn_scale: load_vec(&set, &n("hc_ffn_scale.weight"), &mut ram)?,
                hc_ffn_base: load_vec(&set, &n("hc_ffn_base.weight"), &mut ram)?,
                ffn_norm: load_vec(&set, &n("ffn_norm.weight"), &mut ram)?,
                gate_inp: load_mat(&set, &n("ffn_gate_inp.weight"), &mut ram)?,
                probs_b: load_vec(&set, &n("exp_probs_b.bias"), &mut ram)?,
                probs_b_vl: opt_vec("exp_probs_b_vl.bias", &mut ram)?, // V1:
                sh_gate: load_mat(&set, &n("ffn_gate_shexp.weight"), &mut ram)?,
                sh_up: load_mat(&set, &n("ffn_up_shexp.weight"), &mut ram)?,
                sh_down: load_mat(&set, &n("ffn_down_shexp.weight"), &mut ram)?,
                exp_gate: exp("ffn_gate_exps.weight")?,
                exp_up: exp("ffn_up_exps.weight")?,
                exp_down: exp("ffn_down_exps.weight")?,
                engram_kv: opt_mat("engram_kv.weight", &mut ram)?,
                engram_gate: opt_vec("engram_gate.weight", &mut ram)?,
            };
            // shape checks against the spec
            let c = &cfg;
            let all = |m: &Mat| m.rows > 0; // (a tensor left out by the filter is not checked)
            let chk = |ok: bool, what: &str| if ok { Ok(()) } else { Err(format!("block {l}: unexpected shape of {what}")) };
            chk(!all(&b.q_a) || (b.q_a.k == c.dim && b.q_a.rows == c.q_lora), "attn_q_a")?;
            chk(!all(&b.q_b) || (b.q_b.k == c.q_lora && b.q_b.rows == c.n_heads * c.head_dim), "attn_q_b")?;
            chk(!all(&b.kv) || b.kv.rows == c.head_dim, "attn_kv")?;
            chk(!all(&b.out_a) || (b.out_a.k == c.head_dim * c.n_heads / c.o_groups && b.out_a.rows == c.o_groups * c.o_lora), "attn_output_a")?;
            chk(!all(&b.out_b) || (b.out_b.k == c.o_groups * c.o_lora && b.out_b.rows == c.dim), "attn_output_b")?;
            chk(!all(&b.hc_attn_fn) || (b.hc_attn_fn.k == c.hc * c.dim && b.hc_attn_fn.rows == (2 + c.hc) * c.hc), "hc_attn_fn")?;
            chk(!all(&b.gate_inp) || b.gate_inp.rows == c.n_experts, "ffn_gate_inp")?;
            chk(b.exp_gate.dims == vec![c.dim as u64, c.ff as u64, c.n_experts as u64], "ffn_gate_exps")?;
            chk(b.exp_down.dims == vec![c.ff as u64, c.dim as u64, c.n_experts as u64], "ffn_down_exps")?;
            if let Some(e) = &b.engram_kv {
                chk(e.rows == (c.hc + 1) * c.dim, "engram_kv")?;
            }
            blocks.push(b);
        }
        progress("loading head");
        let output = load_mat(&set, "output.weight", &mut ram)?;
        let output_norm = load_vec(&set, "output_norm.weight", &mut ram)?;
        let tok_embd = set.require_tensor("token_embd.weight").map_err(|e| e.to_string())?.clone();
        let engram_table = set.require_tensor("per_layer_token_embd.weight").map_err(|e| e.to_string())?.clone();
        let hash = engram_hash(&set)?;
        let freqs_win = rope_freqs(cfg.rope_dim, 0, cfg.rope_base, cfg.yarn_factor, cfg.yarn_beta_fast, cfg.yarn_beta_slow);
        let freqs_comp = rope_freqs(cfg.rope_dim, cfg.yarn_orig, cfg.comp_rope_base, cfg.yarn_factor, cfg.yarn_beta_fast, cfg.yarn_beta_slow);
        Ok(Model { cfg, set, blocks, tok_embd, output, output_norm, engram_table, hash, freqs_win, freqs_comp, ram_bytes: ram, opts })
    }
}

/// Per-sequence state: every layer's window rows (all positions kept; a reference, not the engine's ring), and per KV
/// source the compressor inputs, the compressed rows and the index keys.
#[derive(Default)]
pub struct State {
    /// Raw token ids fed so far.
    pub tokens: Vec<u32>,
    /// V1: true at the positions of a picture's span (shorter than `tokens`, or empty: the rest are text).
    pub picture: Vec<bool>,
    /// `win[l][p]`: layer l's FP8-rounded KV row of position p (512).
    pub win: Vec<Vec<Vec<f32>>>,
    /// Per KV source layer: compressor kv / gate inputs of every position (for R = 2 groups).
    pub comp_in: HashMap<usize, Vec<(Vec<f32>, Vec<f32>)>>,
    /// Per KV source layer: compressed rows (FP4-rounded, roped at g*R).
    pub ckv: HashMap<usize, Vec<Vec<f32>>>,
    /// Per KV source layer: index keys (fp4p, 128).
    pub ik: HashMap<usize, Vec<Vec<f32>>>,
}

/// What one token's forward pass reports besides the logits.
#[derive(Default, Clone)]
pub struct Trace {
    /// `hidden[l]` = the 4 streams after block l (`hc * dim` f32), when asked for.
    pub hidden: Vec<Vec<f32>>,
    /// `route[l]` = (picked experts, their weights).
    pub route: Vec<(Vec<usize>, Vec<f32>)>,
    /// Per layer: L2 norm of the streams after the block.
    pub norms: Vec<f32>,
    /// Per layer: number of rows attended (window + compressed) and the max attention weight averaged over heads.
    pub attn: Vec<(usize, f32)>,
    /// Per layer: Engram gates (4) where applied.
    pub engram_gates: Vec<Option<Vec<f32>>>,
    /// Per layer: compressed rows chosen (empty for ratio 0).
    pub topk_len: Vec<usize>,
    /// Per layer, when `keep_hidden`: the inner values a kernel author needs (review addition).
    pub detail: Vec<LayerDetail>,
    /// Per layer (P4c): the inner values of the compressor and the indexer (all empty for window-only layers).
    pub sparse: Vec<SparseDetail>,
}

/// Inner values of the compressor and the indexer of one block for one token (P4c, for the GPU check).
#[derive(Default, Clone)]
pub struct SparseDetail {
    /// KV source layers, when this token completed a group: the group number `g` and its latent (after the compressor norm,
    /// before the rope).
    pub latent: Option<(usize, Vec<f32>)>,
    /// Index sources, only when the scores were needed (otherwise empty): the query after rope and FP4 (32 heads x 128),
    pub iq: Vec<f32>,
    /// the head weights after scaling (32),
    pub iw: Vec<f64>,
    /// and the score of every compressed row (`-inf` outside the candidate blocks).
    pub score: Vec<f32>,
    /// Index sources: the candidate rows in force after this layer (None = no restriction).
    pub cand: Option<Vec<bool>>,
}

/// Inner values of one block for one token (kept only when the hidden states are kept).
#[derive(Default, Clone)]
pub struct LayerDetail {
    /// Attention HC mix: `pre[4]`, `post[4]`, `comb[4][4]` (source j, destination k) = 24 values.
    pub a_mix: Vec<f32>,
    /// FFN HC mix, same layout.
    pub f_mix: Vec<f32>,
    /// The `pre` vector the attention input of this block was mixed with (the previous block's f_pre; `[1,0,0,0]` for block 0).
    pub pre_in: Vec<f32>,
    /// Attention output `ao` (5120) before the HC post.
    pub attn_out: Vec<f32>,
    /// The streams after the attention HC post (4 x 5120), i.e. the input of the FFN half.
    pub mid: Vec<f32>,
    /// MoE output `routed + shared` (5120) before the HC post.
    pub moe_out: Vec<f32>,
    /// Compressed row numbers attended (empty for ratio 0 layers).
    pub comp_rows: Vec<usize>,
    /// Engram layers only: the 4 streams after the Engram apply (4 x 5120) and the 4 gates; empty otherwise.
    pub engram_in: Vec<f32>,
    pub engram_gates: Vec<f32>,
}

impl Model {
    /// Embedding row of a token as BF16-rounded f32 (`impl_load.inc:1956-1984`).
    pub fn embed(&self, tok: u32) -> Result<Vec<f32>> {
        let t = &self.tok_embd;
        let fmt = QuantFormat::from_ggml_type(t.ty.id()).map_err(|e| e.to_string())?;
        let rb = fmt.row_bytes(self.cfg.dim).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; rb];
        self.set.read_range_into(t, tok as u64 * rb as u64, &mut buf).map_err(|e| e.to_string())?;
        let mut v = vec![0.0f32; self.cfg.dim];
        crate::mat::decode_row_into(fmt, &buf, &mut v);
        Ok(if mutant() == 19 { v } else { v.into_iter().map(bf16_round).collect() })
    }

    pub(crate) fn hc_mix(&self, h: &[f32], fn_: &Mat, scale: &[f32], base: &[f32]) -> HcMix {
        let r = rstd(h, self.cfg.eps);
        let raw = matvec(fn_, h);
        let mix: Vec<f32> = raw.iter().map(|&v| (v as f64 * r) as f32).collect();
        hc_split(&mix, scale, base, self.cfg.hc, if mutant() == 11 { 1 } else { self.cfg.hc_iters }, self.cfg.hc_eps)
    }

    /// Engram (ARCH 4.3): adds `gate_k * value` to each stream.
    fn engram(&self, l: usize, li: usize, h: &mut [f32], st: &State, p: usize) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let b = &self.blocks[l];
        let rows = self.hash.rows_with_pictures(li, &st.tokens, p, &st.picture); // V1:
        let ed = c.engram_dim;
        let fmt = QuantFormat::from_ggml_type(self.engram_table.ty.id()).map_err(|e| e.to_string())?;
        let rb = fmt.row_bytes(ed).map_err(|e| e.to_string())?;
        let mut e = vec![0.0f32; rows.len() * ed];
        let mut buf = vec![0u8; rb];
        for (i, &r) in rows.iter().enumerate() {
            if r >= self.engram_table.n_rows() {
                return Err(format!("engram row {r} outside the table"));
            }
            self.set.read_range_into(&self.engram_table, r * rb as u64, &mut buf).map_err(|e| e.to_string())?;
            crate::mat::decode_row_into(fmt, &buf, &mut e[i * ed..(i + 1) * ed]);
        }
        let kv = matvec(b.engram_kv.as_ref().ok_or("engram_kv missing")?, &e);
        let w = b.engram_gate.as_ref().ok_or("engram_gate missing")?;
        let d = c.dim;
        let value = &kv[c.hc * d..];
        let mut gates = Vec::with_capacity(c.hc);
        for k in 0..c.hc {
            let hk = &h[k * d..(k + 1) * d];
            let key = &kv[k * d..(k + 1) * d];
            let wk = &w[k * d..(k + 1) * d];
            let mut sd = 0.0f64;
            for i in 0..d {
                sd += hk[i] as f64 * wk[i] as f64 * key[i] as f64;
            }
            let dot = sd * rstd(hk, c.eps) * rstd(key, c.eps) / (d as f64).sqrt();
            let sq = if mutant() == 14 { dot } else { dot.abs().max(1e-6).sqrt().copysign(dot) };
            let gate = (1.0 / (1.0 + (-sq).exp())) as f32;
            gates.push(gate);
            for i in 0..d {
                h[k * d + i] += gate * value[i];
            }
        }
        Ok(gates)
    }

    /// Attention of block l for the token at position p (`x` = normed input). Updates the state.
    fn attention(&self, l: usize, x: &[f32], p: usize, st: &mut State, topk: &mut Vec<usize>, cand: &mut Option<Vec<bool>>, tr: &mut Trace) -> Vec<f32> {
        let c = &self.cfg;
        let b = &self.blocks[l];
        let ratio = c.ratios[l];
        let freqs = if ratio > 0 { &self.freqs_comp } else { &self.freqs_win };
        let (hd, nh) = (c.head_dim, c.n_heads);
        // q down, kv row, compressor inputs: one parallel pass
        let mut jobs: Vec<(&Mat, &[f32])> = vec![(&b.q_a, x), (&b.kv, x)];
        let is_src = c.kv_src.contains(&l) && ratio > 0;
        if is_src {
            jobs.push((b.comp_kv.as_ref().expect("compressor kv"), x));
            if ratio > 1 {
                jobs.push((b.comp_gate.as_ref().expect("compressor gate"), x));
            }
        }
        let is_ix = c.ix_src.contains(&l) && ratio > 0;
        if is_ix {
            jobs.push((b.ix_proj.as_ref().expect("indexer proj"), x));
        }
        let mut r = matvec_many(&jobs).into_iter();
        let qa = r.next().unwrap();
        let kvr = r.next().unwrap();
        let (ckr, cgr) = if is_src {
            let k = r.next().unwrap();
            let g = if ratio > 1 { r.next().unwrap() } else { Vec::new() };
            (k, g)
        } else {
            (Vec::new(), Vec::new())
        };
        let iw = if is_ix { r.next().unwrap() } else { Vec::new() };
        let qr = rms(&qa, &b.q_a_norm, c.eps);
        let mut jobs2: Vec<(&Mat, &[f32])> = vec![(&b.q_b, &qr)];
        if is_ix {
            jobs2.push((b.ix_q_b.as_ref().expect("indexer q_b"), &qr));
        }
        let mut r2 = matvec_many(&jobs2).into_iter();
        let mut q = r2.next().unwrap();
        let iq_raw = if is_ix { r2.next().unwrap() } else { Vec::new() };
        for h in 0..nh {
            if mutant() == 24 {
                rope_tail(&mut q[h * hd..h * hd + 64], freqs, p, false);
            } else {
                rope_tail(&mut q[h * hd..(h + 1) * hd], freqs, p, false);
            }
        }
        // window KV row
        let mut kv = rms(&kvr, &b.kv_norm, c.eps);
        rope_tail(&mut kv, freqs, p, false);
        if mutant() != 12 {
            fp8_round(&mut kv);
        }
        if st.win.len() <= l {
            st.win.resize(l + 1, Vec::new());
        }
        st.win[l].push(kv);
        debug_assert_eq!(st.win[l].len(), p + 1);

        let mut comp_rows: Vec<usize> = Vec::new();
        let mut src_layer = None;
        let mut sp = SparseDetail::default();
        if ratio > 0 {
            self.compress_index(l, p, ckr, cgr, &iq_raw, &iw, st, topk, cand, &mut sp);
            src_layer = c.kv_source_of(l);
            if !self.opts.no_compressed {
                comp_rows = topk.clone();
            }
        }
        tr.topk_len.push(comp_rows.len());
        tr.sparse.push(sp);
        // rows: window (positions max(0, p-127) ..= p) then the chosen compressed rows
        let lo = (p + 1).saturating_sub(if mutant() == 10 { 64 } else { c.window });
        let mut rows: Vec<&[f32]> = (lo..=p).map(|i| st.win[l][i].as_slice()).collect();
        if let Some(s) = src_layer {
            if let Some(ck) = st.ckv.get(&s) {
                for &g in &comp_rows {
                    rows.push(ck[g].as_slice());
                }
            }
        }
        let scale = if mutant() == 8 { 1.0 / 448f32.sqrt() } else { 1.0 / (hd as f32).sqrt() };
        let mut o = vec![0.0f32; nh * hd];
        let mut maxw = 0.0f64;
        {
            let rows_ref = &rows;
            let q_ref = &q;
            let mut outs: Vec<(Vec<f32>, f32)> = vec![(Vec::new(), 0.0); nh];
            crate::mat::par_chunks(&mut outs, 4, |first, ch| {
                for (i, slot) in ch.iter_mut().enumerate() {
                    let h = first + i;
                    let (oh, pw) = attend(&q_ref[h * hd..(h + 1) * hd], rows_ref, if mutant() == 9 { f32::NEG_INFINITY } else { b.sinks[h] }, scale);
                    let mw = pw.iter().cloned().fold(0.0f32, f32::max);
                    *slot = (oh, mw);
                }
            });
            for (h, (oh, mw)) in outs.into_iter().enumerate() {
                o[h * hd..(h + 1) * hd].copy_from_slice(&oh);
                maxw += mw as f64;
            }
        }
        tr.attn.push((rows.len(), (maxw / nh as f64) as f32));
        for h in 0..nh {
            rope_tail(&mut o[h * hd..(h + 1) * hd], freqs, p, mutant() != 16);
        }
        fp8_round(&mut o);
        // grouped output LoRA
        let gin = hd * nh / c.o_groups;
        let slices: Vec<Mat> = (0..c.o_groups).map(|g| b.out_a.slice_rows(g * c.o_lora, c.o_lora)).collect();
        let jobs3: Vec<(&Mat, &[f32])> = (0..c.o_groups).map(|g| (&slices[g], &o[g * gin..(g + 1) * gin])).collect();
        let oa: Vec<f32> = matvec_many(&jobs3).into_iter().flatten().collect();
        matvec(&b.out_b, &oa)
    }

    /// Compressor and indexer of block `l` (ratio > 0) for the token at position p (ARCH 3.4, 3.5), given the raw products:
    /// `ckr` / `cgr` = compressor kv / gate x (KV source layers; gate only when ratio > 1), `iq_raw` = indexer q_b qr and
    /// `iw_raw` = indexer proj x (index sources; read only when the scores are needed). Pushes the finished compressed row and
    /// index key into the state; an index source replaces `topk` (and layer `cand_src` replaces `cand`).
    /// Split out of `attention()` unchanged, so the GPU engine can run these steps on the CPU.
    #[allow(clippy::too_many_arguments)]
    pub fn compress_index(&self, l: usize, p: usize, ckr: Vec<f32>, cgr: Vec<f32>, iq_raw: &[f32], iw_raw: &[f32], st: &mut State, topk: &mut Vec<usize>, cand: &mut Option<Vec<bool>>, sp: &mut SparseDetail) {
        let c = &self.cfg;
        let b = &self.blocks[l];
        let ratio = c.ratios[l];
        let freqs = &self.freqs_comp;
        let hd = c.head_dim;
        let is_src = c.kv_src.contains(&l) && ratio > 0;
        let is_ix = c.ix_src.contains(&l) && ratio > 0;
        // compressor at the KV source
        let mut latent: Option<(usize, Vec<f32>)> = None;
        if is_src {
            let cn = b.comp_norm.as_ref().expect("compressor norm");
            let ins = st.comp_in.entry(l).or_default();
            ins.push((ckr, cgr));
            if ratio == 1 {
                latent = Some((p, rms(&ins[p].0, cn, c.eps)));
            } else if (p + 1) % ratio == 0 {
                let g = p / ratio;
                let grp = &ins[g * ratio..(g + 1) * ratio];
                let mut lat = vec![0.0f32; hd];
                for e in 0..hd {
                    let m = grp.iter().map(|s| s.1[e]).fold(f32::NEG_INFINITY, f32::max);
                    let ws: Vec<f64> = grp.iter().map(|s| if mutant() == 15 { 1.0 } else { ((s.1[e] - m) as f64).exp() }).collect();
                    let den: f64 = ws.iter().sum();
                    let mut acc = 0.0f64;
                    for (s, w) in grp.iter().zip(&ws) {
                        acc += s.0[e] as f64 * (w / den);
                    }
                    lat[e] = acc as f32;
                }
                latent = Some((g, rms(&lat, cn, c.eps)));
            }
        }
        sp.latent = latent.clone();
        // indexer (index sources), keys from the un-roped latent
        if is_ix {
            if let (true, Some((g, lat))) = (is_src, &latent) {
                let kk = matvec(b.ix_k.as_ref().expect("indexer k"), lat);
                let mut k = rms(&kk, b.ix_k_norm.as_ref().expect("indexer k_norm"), c.eps);
                rope_tail(&mut k, freqs, g * ratio, false);
                fp4_round_pow2(&mut k);
                st.ik.entry(l).or_default().push(k);
            }
            *topk = self.indexer(l, ratio, p, iq_raw, iw_raw, st, cand, sp);
            sp.cand = cand.clone();
        }
        if let Some((g, lat)) = latent {
            let mut row = lat;
            rope_tail(&mut row, freqs, g * ratio + if mutant() == 26 { ratio - 1 } else { 0 }, false);
            if mutant() != 20 {
                fp4_round_e4m3(&mut row);
            }
            st.ckv.entry(l).or_default().push(row);
            debug_assert_eq!(st.ckv[&l].len(), g + 1);
        }
    }

    /// Indexer (ARCH 3.5): which compressed rows the token at p attends to.
    #[allow(clippy::too_many_arguments)]
    fn indexer(&self, l: usize, ratio: usize, p: usize, iq_raw: &[f32], iw_raw: &[f32], st: &State, cand: &mut Option<Vec<bool>>, sp: &mut SparseDetail) -> Vec<usize> {
        let c = &self.cfg;
        let cand_blocks = self.opts.cand_blocks.unwrap_or(c.cand_blocks);
        let n = (p + 1) / ratio;
        if n == 0 {
            return Vec::new();
        }
        let restrict = l != c.cand_src && c.cand_src < l && cand.is_some();
        let need_cand = l == c.cand_src && (n + c.cand_block - 1) / c.cand_block > cand_blocks;
        let kmax = self.opts.ix_topk.unwrap_or(c.ix_topk);
        if n <= kmax && !restrict && !need_cand {
            return (0..n).collect(); // engine shortcut, same result as scoring (impl_attn.inc:118-126)
        }
        let src = c.kv_source_of(l).expect("kv source");
        let keys = &st.ik[&src];
        let (nh, d) = (c.ix_heads, c.ix_dim);
        let freqs = &self.freqs_comp;
        let mut iq = iq_raw.to_vec();
        for h in 0..nh {
            rope_tail(&mut iq[h * d..(h + 1) * d], freqs, p, false);
        }
        fp4_round_pow2(&mut iq);
        let wscale = 1.0 / ((d as f64).sqrt() * (nh as f64).sqrt());
        let iw: Vec<f64> = iw_raw.iter().map(|&v| v as f64 * wscale).collect();
        let mut score = vec![0.0f32; n];
        crate::mat::par_chunks(&mut score, 256, |first, ch| {
            for (i, s) in ch.iter_mut().enumerate() {
                let k = &keys[first + i];
                let mut acc = 0.0f64;
                for h in 0..nh {
                    let mut dt = 0.0f64;
                    for e in 0..d {
                        dt += iq[h * d + e] as f64 * k[e] as f64;
                    }
                    acc += if mutant() == 22 { dt } else { dt.max(0.0) } * iw[h];
                }
                *s = acc as f32;
            }
        });
        if l == c.cand_src {
            let nb = (n + c.cand_block - 1) / c.cand_block;
            *cand = if nb > cand_blocks { Some(candidate_rows(&score, n, cand_blocks, c.cand_block)) } else { None };
        } else if restrict {
            if let Some(cr) = cand.as_ref() {
                for (s, &keep) in score.iter_mut().zip(cr.iter()) {
                    if !keep {
                        *s = f32::NEG_INFINITY;
                    }
                }
            }
        }
        let picked = topk_sorted(&score, kmax.min(n));
        *sp = SparseDetail { latent: sp.latent.take(), iq, iw, score, cand: None };
        picked
    }

    /// Experts' matrices of block l for expert e, read from the file: (gate, up, down).
    fn read_expert(&self, l: usize, e: usize) -> Result<(Mat, Mat, Mat)> {
        let b = &self.blocks[l];
        let rd = |t: &TensorInfo, k: usize, rows: usize| -> Result<Mat> {
            let fmt = QuantFormat::from_ggml_type(t.ty.id()).map_err(|e| e.to_string())?;
            let mut buf = vec![0u8; t.expert_len().map_err(|e| e.to_string())? as usize];
            self.set.read_expert_into(t, e as u64, &mut buf).map_err(|e| e.to_string())?;
            Ok(Mat { fmt, k, rows, data: Arc::new(buf), off: 0 })
        };
        let c = &self.cfg;
        Ok((rd(&b.exp_gate, c.dim, c.ff)?, rd(&b.exp_up, c.dim, c.ff)?, rd(&b.exp_down, c.ff, c.dim)?))
    }

    /// MoE of block l (ARCH 2.3).
    fn moe(&self, l: usize, x: &[f32], picture: bool, tr: &mut Trace) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let b = &self.blocks[l];
        let logits = matvec(&b.gate_inp, x);
        let score: Vec<f32> = logits.iter().map(|&v| route_score(v)).collect();
        let zero_bias = vec![0.0f32; b.probs_b.len()];
        // V1: a picture position routes with its own bias (`ds4_kernels.cu` route_kernel)
        let bias = if picture { b.probs_b_vl.as_ref().unwrap_or(&b.probs_b) } else { &b.probs_b };
        let pick = route_pick(&score, if mutant() == 21 { &zero_bias } else { bias }, if mutant() == 4 { 5 } else { c.top_k });
        let w = route_weights(&score, &pick, c.route_scale);
        // read the six experts in parallel
        let mut mats: Vec<Option<Result<(Mat, Mat, Mat)>>> = (0..pick.len()).map(|_| None).collect();
        std::thread::scope(|s| {
            let hs: Vec<_> = pick.iter().map(|&e| s.spawn(move || self.read_expert(l, e))).collect();
            for (slot, h) in mats.iter_mut().zip(hs) {
                *slot = Some(h.join().unwrap_or_else(|_| Err("expert read panicked".into())));
            }
        });
        let mats: Vec<(Mat, Mat, Mat)> = mats.into_iter().map(|m| m.unwrap()).collect::<Result<_>>()?;
        // gate / up of the routed experts and the shared expert in one pass
        let mut jobs: Vec<(&Mat, &[f32])> = vec![(&b.sh_gate, x), (&b.sh_up, x)];
        for m in &mats {
            jobs.push((&m.0, x));
            jobs.push((&m.1, x));
        }
        let gu = matvec_many_x(&jobs, true);
        let lim = c.swiglu_limit;
        let act: Vec<Vec<f32>> = (0..=mats.len())
            .map(|i| gu[2 * i].iter().zip(&gu[2 * i + 1]).map(|(&g, &u)| swiglu(g, u, lim)).collect())
            .collect();
        let mut jobs2: Vec<(&Mat, &[f32])> = vec![(&b.sh_down, &act[0])];
        for (i, m) in mats.iter().enumerate() {
            jobs2.push((&m.2, &act[i + 1]));
        }
        let downs = matvec_many_x(&jobs2, true);
        let mut y = vec![0.0f64; c.dim];
        for (r, dn) in downs.iter().enumerate().skip(1) {
            let wr = w[r - 1] as f64;
            for i in 0..c.dim {
                y[i] += wr * dn[i] as f64;
            }
        }
        for i in 0..c.dim {
            y[i] += if mutant() == 28 { 0.0 } else { downs[0][i] as f64 };
        }
        tr.route.push((pick, w));
        Ok(y.into_iter().map(|v| v as f32).collect())
    }

    /// Feed token `tok` at the next position; returns the logits of the next token. `keep_hidden`: store every
    /// block's streams in the trace.
    pub fn forward(&self, st: &mut State, tok: u32, keep_hidden: bool) -> Result<(Vec<f32>, Trace)> {
        self.forward_at(st, tok, None, keep_hidden)
    }

    /// V1: [`Model::forward`] for a position of a picture's span: `row` (the vision tower's, `dim` BF16 values) takes the
    /// place of the token's embedding row; the position routes with `exp_probs_b_vl`, has no Engram rows, and the
    /// n-gram look-back of later positions stops at it (`impl_vision.inc`, `impl_engram.inc`). `tok` is the image token.
    pub fn forward_picture(&self, st: &mut State, tok: u32, row: &[f32], keep_hidden: bool) -> Result<(Vec<f32>, Trace)> {
        if row.len() != self.cfg.dim {
            return Err(format!("picture row of {} values, the model takes {}", row.len(), self.cfg.dim));
        }
        self.forward_at(st, tok, Some(row), keep_hidden)
    }

    fn forward_at(&self, st: &mut State, tok: u32, row: Option<&[f32]>, keep_hidden: bool) -> Result<(Vec<f32>, Trace)> {
        let c = &self.cfg;
        let d = c.dim;
        let p = st.tokens.len();
        st.tokens.push(tok);
        let picture = row.is_some(); // V1:
        st.picture.resize(p, false);
        st.picture.push(picture);
        let mut tr = Trace::default();
        let e = match row {
            Some(r) => r.to_vec(),
            None => self.embed(tok)?,
        };
        let mut h: Vec<f32> = (0..c.hc).flat_map(|_| e.iter().copied()).collect();
        let mut pre = vec![0.0f32; c.hc];
        pre[0] = 1.0;
        let mut topk: Vec<usize> = Vec::new();
        let mut cand: Option<Vec<bool>> = None;
        let n_run = self.opts.stop_after.map_or(c.n_layers, |s| (s + 1).min(c.n_layers));
        for l in 0..n_run {
            let b = &self.blocks[l];
            let mut gates = None;
            if let Some(li) = c.engram_layers.iter().position(|&x| x == l) {
                if !self.opts.no_engram && !picture {
                    // V1: a picture position has no Engram rows (its gates would add nothing)
                    gates = Some(self.engram(l, li, &mut h, st, p)?);
                }
            }
            let eng = if keep_hidden && gates.is_some() { h.clone() } else { Vec::new() };
            let eng_gates = gates.clone().unwrap_or_default();
            tr.engram_gates.push(gates);
            let res = h.clone();
            let am = self.hc_mix(&h, &b.hc_attn_fn, &b.hc_attn_scale, &b.hc_attn_base);
            let x = rms(&hc_pre(&h, if mutant() == 3 { &am.pre } else { &pre }, d), &b.attn_norm, c.eps);
            let ao = self.attention(l, &x, p, st, &mut topk, &mut cand, &mut tr);
            h = hc_post(&ao, &res, &am, d);
            let mid = if keep_hidden { h.clone() } else { Vec::new() };
            let res = h.clone();
            let fm = self.hc_mix(&h, &b.hc_ffn_fn, &b.hc_ffn_scale, &b.hc_ffn_base);
            let x = rms(&hc_pre(&h, &am.pre, d), &b.ffn_norm, c.eps);
            let m = self.moe(l, &x, picture, &mut tr)?; // V1:
            h = hc_post(&m, &res, &fm, d);
            if keep_hidden {
                let flat = |x: &HcMix| x.pre.iter().chain(&x.post).chain(&x.comb).copied().collect::<Vec<f32>>();
                tr.detail.push(LayerDetail {
                    a_mix: flat(&am),
                    f_mix: flat(&fm),
                    pre_in: pre.clone(),
                    attn_out: ao,
                    mid,
                    moe_out: m,
                    comp_rows: if c.ratios[l] > 0 && !self.opts.no_compressed { topk.clone() } else { Vec::new() },
                    engram_in: eng,
                    engram_gates: eng_gates,
                });
            }
            pre = fm.pre;
            tr.norms.push((h.iter().map(|&v| v as f64 * v as f64).sum::<f64>()).sqrt() as f32);
            if keep_hidden {
                tr.hidden.push(h.clone());
            }
        }
        if n_run < c.n_layers {
            return Ok((Vec::new(), tr)); // test only: the streams of an inner block have no logits
        }
        let x = rms(&hc_pre(&h, &pre, d), &self.output_norm, c.eps);
        let logits = matvec(&self.output, &x);
        Ok((logits, tr))
    }
}
