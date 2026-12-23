//! One real trunk layer on the GPU, checked against the CPU reference (ds-ref).
//!
//! `dsrs layer-dump`  runs the CPU reference over a prompt and writes, for the chosen layers, every input a single layer
//!                    needs (streams entering the layer, the lagged pre vector, the window KV rows, the compressed rows of
//!                    the KV source, Engram rows) and the reference values after every step (see `layer_support`).
//! `dsrs layer-check` runs that layer on the GPU (crates/ds-cuda/src/layer.rs) position by position and prints the error of
//!                    every step, the router picks, and the time of the layer in a CUDA graph.

use ds_ref::mat::{self, matvec};
use ds_ref::ops::*;
use ds_ref::{Model, Options, State, Trace};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[path = "../../ds-cuda/tests/layer_support/mod.rs"]
mod layer_support;

const DUMP_USAGE: &str = "dsrs layer-dump --gguf <model dir> --out <dir> [--layers 0,1,3] [--prompt <text> | --prompt-file <file>] [--threads 12]
                [--max-pos N] [--detail-last M] [--stop-early] [--count] [--ix-topk K] [--cand-blocks B] [--picture ROWS]
  Runs the CPU reference (ds-ref) over the prompt (chat template) and writes for every layer in --layers the inputs and
  the per-step reference values of every prompt position (layout in <out>/L<n>/meta.txt).
  --max-pos N      use only the first N tokens of the prompt
  --detail-last M  per-step values only for the last M positions (the inputs of every position are always written)
  --stop-early     skip the blocks after the deepest dumped layer (their values are not needed)
  --count          only print the number of prompt tokens
  --picture ROWS   the rows of an encoded picture (BF16, `ds-see --save-rows`); they stand where the prompt has <｜deepseek_image｜>
  --ix-topk K, --cand-blocks B   TEST ONLY: a smaller top-k (real: 512) / fewer candidate blocks (real: 2048), so that the
                   selection and the candidate path run on a short prompt; written into meta.txt, layer-check uses the same";

const CHECK_USAGE: &str = "dsrs layer-check --gguf <model dir> --dump <dir> --layer L [--t 1|2] [--repeats 200] [--runs 3] [--no-time]
  Runs layer L on the GPU at every dumped position (T = 1: one row per call; T = 2: rows p, p+1 in one call) and prints
  per-step errors against the dump, the router picks, and the layer time (CUDA graph, --repeats replays, median of --runs).
  Layers with compressed rows also run the compressor / indexer on the GPU, from position 0 on and without the rows of the dump:
  the source layers they need run first, so their dumps must be in the same folder (3 needs 2; 24, 28, 32, 36 need 20; 39 needs
  20 and 36). T = 2 then checks pairs with even and with odd first positions. A \"verdict\" line follows. Dumps made before this
  (no topk line in meta.txt), and layers 3, 39 .. without their source dumps, use the rows and lists of the dump as before.";

/// Generic test prompt.
const DEFAULT_PROMPT: &str = "A small river runs past the old mill, and every spring the water rises over the stone steps near the bridge.";

fn arg<'a>(args: &'a [String], key: &str) -> Option<&'a str> {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1)).map(|s| s.as_str())
}

fn tokenizer(set: &ds_gguf::GgufSet) -> Result<ds_tok::Tokenizer, String> {
    let m = set.metadata();
    let tokens = set.read_string_array("tokenizer.ggml.tokens").map_err(|e| e.to_string())?;
    let types = set.read_array("tokenizer.ggml.token_type").map_err(|e| e.to_string())?.into_i32().map_err(|e| e.to_string())?;
    let merges = set.read_string_array("tokenizer.ggml.merges").map_err(|e| e.to_string())?;
    let mut cfg = ds_tok::TokenizerConfig::new(m.get_str("tokenizer.ggml.pre").map_err(|e| e.to_string())?);
    cfg.bos_id = m.get_uint("tokenizer.ggml.bos_token_id").ok().map(|v| v as u32);
    cfg.eos_id = m.get_uint("tokenizer.ggml.eos_token_id").ok().map(|v| v as u32);
    ds_tok::Tokenizer::new(&tokens, &types, &merges, &cfg).map_err(|e| e.to_string())
}

struct Writer {
    dir: PathBuf,
    files: std::collections::HashMap<String, std::io::BufWriter<std::fs::File>>,
}

impl Writer {
    fn put(&mut self, name: &str, v: &[f32]) -> Result<(), String> {
        if !self.files.contains_key(name) {
            let f = std::fs::File::create(self.dir.join(format!("{name}.f32"))).map_err(|e| e.to_string())?;
            self.files.insert(name.to_string(), std::io::BufWriter::new(f));
        }
        let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.files.get_mut(name).unwrap().write_all(&b).map_err(|e| e.to_string())
    }
    fn finish(mut self) -> Result<(), String> {
        self.files.values_mut().try_for_each(|f| f.flush().map_err(|e| e.to_string()))
    }
}

/// One dumped layer while the prompt runs (positions are written as they are computed, a long prompt does not fit in RAM).
struct LayerOut {
    l: usize,
    w: Writer,
    comp_lists: Vec<Vec<usize>>,
    eng_rows: Vec<Vec<u64>>,
    /// `(position, rows scored)` where the indexer needed the scores, and `(position, kept candidate blocks)`.
    scored: Vec<(usize, usize)>,
    cand: Vec<(usize, Vec<usize>)>,
}

pub fn dump(args: &[String]) {
    if args.iter().any(|a| a == "--help" || a == "-h") || arg(args, "--gguf").is_none() || arg(args, "--out").is_none() {
        eprintln!("{DUMP_USAGE}");
        std::process::exit(2);
    }
    if let Err(e) = dump_inner(args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn dump_inner(args: &[String]) -> Result<(), String> {
    let gguf = PathBuf::from(arg(args, "--gguf").unwrap());
    let out = PathBuf::from(arg(args, "--out").unwrap());
    let layers: Vec<usize> = arg(args, "--layers").unwrap_or("0,1,3").split(',').map(|s| s.trim().parse().map_err(|_| "--layers")).collect::<Result<_, _>>()?;
    let prompt = match arg(args, "--prompt-file") {
        Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?.replace("\r\n", "\n").trim_end().to_string(),
        None => arg(args, "--prompt").unwrap_or(DEFAULT_PROMPT).to_string(),
    };
    let num = |k: &str| -> Result<Option<usize>, String> { arg(args, k).map(|v| v.parse::<usize>().map_err(|_| format!("{k} needs a number"))).transpose() };
    let threads: usize = num("--threads")?.unwrap_or(12).min(12);
    mat::set_threads(threads);
    let paths = layer_support::shards(&gguf)?;
    let text = format!("<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜></think>");
    if args.iter().any(|a| a == "--count") {
        let set = ds_gguf::GgufSet::open_paths(&paths).map_err(|e| e.to_string())?;
        println!("prompt tokens: {}", tokenizer(&set)?.encode(&text, true).len());
        return Ok(());
    }
    let deepest = *layers.iter().max().ok_or("--layers is empty")?;
    let opts = Options {
        ix_topk: num("--ix-topk")?,
        cand_blocks: num("--cand-blocks")?,
        stop_after: args.iter().any(|a| a == "--stop-early").then_some(deepest),
        ..Options::default()
    };
    let t0 = Instant::now();
    let model = Model::load(&paths, opts, &mut |_| {})?;
    println!("loaded in {:.1} s ({:.2} GB dense), threads {threads}", t0.elapsed().as_secs_f64(), model.ram_bytes as f64 / 1e9);
    let tok = tokenizer(&model.set)?;
    let mut ids = tok.encode(&text, true);
    // the picture's rows, and which of them a position has
    let mut picture = (Vec::new(), vec![None; ids.len()]);
    if let Some(f) = arg(args, "--picture") {
        let b = std::fs::read(f).map_err(|e| format!("{f}: {e}"))?;
        picture.0 = b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect();
        let (n, mark) = (picture.0.len() / model.cfg.dim, tok.token_id("<｜deepseek_image｜>"));
        let all = ids.iter().flat_map(|&t| if Some(t) == mark { (0..n).map(|k| (t, Some(k))).collect() } else { vec![(t, None)] });
        (ids, picture.1) = all.unzip();
    }
    ids.truncate(num("--max-pos")?.unwrap_or(usize::MAX));
    println!("prompt tokens ({}): {:?}", ids.len(), ids);
    let np = ids.len();
    let detail_from = np.saturating_sub(num("--detail-last")?.unwrap_or(np));
    let c = &model.cfg;
    let d = c.dim;
    let mut st = State::default();
    let mut outs = Vec::new();
    for &l in &layers {
        let dir = out.join(format!("L{l}"));
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        outs.push(LayerOut { l, w: Writer { dir, files: Default::default() }, comp_lists: Vec::new(), eng_rows: Vec::new(), scored: Vec::new(), cand: Vec::new() });
    }
    for (p, &id) in ids.iter().enumerate() {
        let ts = Instant::now();
        // embedding (layer 0 input), as Model::embed: BF16-rounded row of token_embd
        let t = &model.tok_embd;
        let fmt = ds_quant::QuantFormat::from_ggml_type(t.ty.id()).map_err(|e| e.to_string())?;
        let rb = fmt.row_bytes(d).map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; rb];
        model.set.read_range_into(t, id as u64 * rb as u64, &mut buf).map_err(|e| e.to_string())?;
        let mut e = vec![0.0f32; d];
        mat::decode_row_into(fmt, &buf, &mut e);
        let mut embed: Vec<f32> = e.into_iter().map(bf16_round).collect();
        let (_, tr) = match picture.1[p] {
            Some(k) => {
                embed = picture.0[k * d..(k + 1) * d].to_vec();
                model.forward_picture(&mut st, id, &embed, true)?
            }
            None => model.forward(&mut st, id, true)?,
        };
        let fw = ts.elapsed().as_secs_f64();
        for o in outs.iter_mut() {
            dump_position(&model, &st, &tr, &embed, p, p >= detail_from, o)?;
        }
        eprintln!("position {p}: {fw:.2} s + {:.2} s writing", ts.elapsed().as_secs_f64() - fw);
    }
    for o in outs {
        let l = o.l;
        dump_finish(&model, &st, &ids, detail_from, o)?;
        println!("layer {l}: {np} positions written to {}", out.join(format!("L{l}")).display());
    }
    Ok(())
}

/// Write one position of one layer: the inputs always, the values after every step when `detail`.
fn dump_position(model: &Model, st: &State, tr: &Trace, embed: &[f32], p: usize, detail: bool, lo: &mut LayerOut) -> Result<(), String> {
    let c = &model.cfg;
    let d = c.dim;
    let l = lo.l;
    let w = &mut lo.w;
    let b = &model.blocks[l];
    let ratio = c.ratios[l];
    let freqs = if ratio > 0 { &model.freqs_comp } else { &model.freqs_win };
    let src = if ratio > 0 { c.kv_source_of(l) } else { None };
    let eng_li = c.engram_layers.iter().position(|&x| x == l);
    let det = &tr.detail[l];
    let h_in: Vec<f32> = if l == 0 { (0..c.hc).flat_map(|_| embed.iter().copied()).collect() } else { tr.hidden[l - 1].clone() };
    w.put("h_in", &h_in)?;
    w.put("pre_in", &det.pre_in)?;
    // a position of a picture has no Engram: some rows, which must not matter
    let picture = st.picture.get(p) == Some(&true);
    if let Some(li) = eng_li {
        lo.eng_rows.push(if picture { vec![1; model.hash.cols()] } else { model.hash.rows_with_pictures(li, &st.tokens, p, &st.picture) });
    }
    lo.comp_lists.push(det.comp_rows.clone());
    // the indexer, at every position whose top-k needed the scores
    let sp = &tr.sparse[l];
    if !sp.score.is_empty() {
        lo.scored.push((p, sp.score.len()));
        w.put("iq", &sp.iq)?;
        w.put("iw", &sp.iw.iter().map(|&v| v as f32).collect::<Vec<f32>>())?;
        w.put("score", &sp.score)?;
    }
    if let Some(keep) = &sp.cand {
        lo.cand.push((p, (0..keep.len().div_ceil(c.cand_block)).filter(|&k| keep[k * c.cand_block]).collect()));
    }
    if let Some((_, lat)) = &sp.latent {
        w.put("lat", lat)?;
    }
    if !detail {
        return Ok(());
    }
    let h_att = if eng_li.is_some() && !picture { det.engram_in.clone() } else { h_in };
    if eng_li.is_some() {
        w.put("engram_in", &h_att)?;
        w.put("engram_gates", if picture { &[0.0; 4] } else { &det.engram_gates[..] })?;
    }
    w.put("a_mix", &det.a_mix)?;
    let x = rms(&hc_pre(&h_att, &det.pre_in, d), &b.attn_norm, c.eps);
    w.put("x_attn", &x)?;
    let qa = matvec(&b.q_a, &x);
    let qr = rms(&qa, &b.q_a_norm, c.eps);
    w.put("qr", &qr)?;
    let mut q = matvec(&b.q_b, &qr);
    for h in 0..c.n_heads {
        rope_tail(&mut q[h * c.head_dim..(h + 1) * c.head_dim], freqs, p, false);
    }
    w.put("q", &q)?;
    w.put("kv", &st.win[l][p])?;
    // attention output o (input of the output LoRA), recomputed from the reference's own rows
    let first = (p + 1).saturating_sub(c.window);
    let mut rows: Vec<&[f32]> = (first..=p).map(|i| st.win[l][i].as_slice()).collect();
    if let Some(s) = src {
        for &g in &det.comp_rows {
            rows.push(st.ckv[&s][g].as_slice());
        }
    }
    let scale = 1.0 / (c.head_dim as f32).sqrt();
    let mut o = vec![0.0f32; c.n_heads * c.head_dim];
    for h in 0..c.n_heads {
        let (oh, _) = attend(&q[h * c.head_dim..(h + 1) * c.head_dim], &rows, b.sinks[h], scale);
        o[h * c.head_dim..(h + 1) * c.head_dim].copy_from_slice(&oh);
        rope_tail(&mut o[h * c.head_dim..(h + 1) * c.head_dim], freqs, p, true);
    }
    fp8_round(&mut o);
    w.put("o", &o)?;
    w.put("attn_out", &det.attn_out)?;
    w.put("mid", &det.mid)?;
    w.put("f_mix", &det.f_mix)?;
    let xf = rms(&hc_pre(&det.mid, &det.a_mix[..c.hc], d), &b.ffn_norm, c.eps);
    w.put("x_ffn", &xf)?;
    let logits = matvec(&b.gate_inp, &xf);
    let score: Vec<f32> = logits.iter().map(|&v| route_score(v)).collect();
    w.put("rscore", &score)?;
    let (pick, rw) = &tr.route[l];
    w.put("picks", &pick.iter().map(|&e| e as f32).collect::<Vec<f32>>())?;
    w.put("rw", rw)?;
    w.put("moe_out", &det.moe_out)?;
    w.put("h_out", &tr.hidden[l])
}

/// Write what a layer keeps over the whole prompt (KV memory, compressed rows, keys) and its meta.txt.
fn dump_finish(model: &Model, st: &State, ids: &[u32], detail_from: usize, mut lo: LayerOut) -> Result<(), String> {
    let c = &model.cfg;
    let l = lo.l;
    let np = ids.len();
    let ratio = c.ratios[l];
    let src = if ratio > 0 { c.kv_source_of(l) } else { None };
    let eng_li = c.engram_layers.iter().position(|&x| x == l);
    let ix_layer = c.ix_src.iter().copied().filter(|&s| ratio > 0 && s <= l).max();
    let w = &mut lo.w;
    let flat = |v: &Vec<Vec<f32>>| -> Vec<f32> { v.iter().flatten().copied().collect() };
    // KV memory of this layer (every position; FP8-rounded values) and the compressed rows of its source
    w.put("win", &flat(&st.win[l]))?;
    let ncomp = src.and_then(|s| st.ckv.get(&s)).map_or(0, |v| v.len());
    if let Some(ck) = src.and_then(|s| st.ckv.get(&s)) {
        w.put("comp", &flat(ck))?;
    }
    // the index keys an index source scores, and the compressor inputs of a KV source
    if ix_layer == Some(l) {
        if let Some(ik) = src.and_then(|s| st.ik.get(&s)) {
            w.put("ik", &flat(ik))?;
        }
    }
    if src == Some(l) {
        let ins = &st.comp_in[&l];
        w.put("ckr", &ins.iter().flat_map(|v| v.0.iter().copied()).collect::<Vec<f32>>())?;
        if ratio > 1 {
            w.put("cgr", &ins.iter().flat_map(|v| v.1.iter().copied()).collect::<Vec<f32>>())?;
        }
    }
    // meta.txt: simple key = value lines (read by layer_support::Dump)
    let list = |v: Vec<String>| v.join(",");
    let mut m = String::new();
    m += &format!("layer = {l}\npositions = {np}\nratio = {ratio}\nkv_source = {}\nengram = {}\nn_comp = {ncomp}\n", src.map_or(-1, |s| s as i64), eng_li.map_or(-1, |v| v as i64));
    m += &format!("detail_from = {detail_from}\nix_source = {}\ntopk = {}\ncand_blocks = {}\n", ix_layer.map_or(-1, |s| s as i64), model.opts.ix_topk.unwrap_or(c.ix_topk), model.opts.cand_blocks.unwrap_or(c.cand_blocks));
    m += &format!("tokens = {}\n", list(ids.iter().map(|v| v.to_string()).collect()));
    if st.picture.contains(&true) {
        m += &format!("picture = {}\n", list((0..np).map(|p| (st.picture.get(p) == Some(&true)).to_string()).map(|s| (s == "true") as u8).map(|v| v.to_string()).collect()));
    }
    for (p, cl) in lo.comp_lists.iter().enumerate() {
        m += &format!("comp_rows.{p} = {}\n", list(cl.iter().map(|v| v.to_string()).collect()));
    }
    for (p, r) in lo.eng_rows.iter().enumerate() {
        m += &format!("engram_rows.{p} = {}\n", list(r.iter().map(|v| v.to_string()).collect()));
    }
    for (p, n) in &lo.scored {
        m += &format!("score_n.{p} = {n}\n");
    }
    for (p, k) in &lo.cand {
        m += &format!("cand.{p} = {}\n", list(k.iter().map(|v| v.to_string()).collect()));
    }
    m += "files = f32 LE, one record per position in order (from position detail_from on; h_in, pre_in from 0): h_in 20480, pre_in 4, [engram_in 20480, engram_gates 4], a_mix 24, x_attn 5120, qr 1280, q 32768 (roped), kv 512 (the position's FP8 window row), o 32768 (attention output after inverse rope + FP8), attn_out 5120, mid 20480, f_mix 24, x_ffn 5120, rscore 384 (sqrt-softplus, no bias), picks 6 (as f32), rw 6, moe_out 5120, h_out 20480; win = positions x 512; comp = n_comp x 512 (source layer's compressed rows at the end of the prompt)\n";
    m += "files_sparse = index sources: iq 4096 (query after rope + FP4), iw 32 (scaled head weights), score score_n.P (row scores, -inf outside the candidate blocks): one record per position P that has a score_n.P line, in order; ik = n_comp x 128 (index keys of the KV source); cand.P = candidate blocks in force after this layer (no line = no restriction). KV sources: ckr, cgr = positions x 512 (compressor kv / gate products; cgr only for ratio > 1), lat = n_comp x 512 (latent after the compressor norm, before the rope)\n";
    std::fs::write(lo.w.dir.join("meta.txt"), m).map_err(|e| e.to_string())?;
    lo.w.finish()
}

pub fn check(args: &[String]) {
    if args.iter().any(|a| a == "--help" || a == "-h") || arg(args, "--gguf").is_none() || arg(args, "--dump").is_none() || arg(args, "--layer").is_none() {
        eprintln!("{CHECK_USAGE}");
        std::process::exit(2);
    }
    let gguf = PathBuf::from(arg(args, "--gguf").unwrap());
    let dump = PathBuf::from(arg(args, "--dump").unwrap());
    let layer: usize = arg(args, "--layer").unwrap().parse().expect("--layer");
    let t: usize = arg(args, "--t").map(|s| s.parse().expect("--t")).unwrap_or(1);
    let repeats: usize = arg(args, "--repeats").map(|s| s.parse().expect("--repeats")).unwrap_or(200);
    let runs: usize = arg(args, "--runs").map(|s| s.parse().expect("--runs")).unwrap_or(3);
    let time = !args.iter().any(|a| a == "--no-time");
    match check_inner(&gguf, &dump, layer, t, repeats, runs, time) {
        Ok(()) => {}
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}

fn check_inner(gguf: &Path, dump: &Path, layer: usize, t: usize, repeats: usize, runs: usize, time: bool) -> Result<(), String> {
    let t0 = Instant::now();
    let rep = layer_support::run_check(gguf, dump, layer, t, false)?;
    println!("layer {layer}, T = {t}: {} positions checked in {:.1} s", rep.positions, t0.elapsed().as_secs_f64());
    print!("{}", rep.text());
    if let Some(c) = &rep.comp {
        // one line with the pass rule of tests/comp_layer.rs
        let h = rep.step("h_out").map_or(f64::NAN, |s| s.max_rel());
        let ok = rep.pick_diffs.is_empty() && c.wrong_choices().is_empty() && c.mask_diffs.is_empty() && h <= 1e-3;
        println!(
            "verdict: {} (router picks differ at {}, compressed rows at {} positions of which {} near-ties, candidate masks at {}; h_out max rel L2 {h:.3e}, limit 1e-3)",
            if ok { "PASS" } else { "FAIL" },
            rep.pick_diffs.len(),
            c.diffs.len(),
            c.diffs.len() - c.wrong_choices().len(),
            c.mask_diffs.len()
        );
    }
    if time {
        let ms = layer_support::time_layer(gguf, dump, layer, t, repeats, runs, false)?;
        println!(
            "GPU time of layer {layer}, T = {t} (CUDA graph of the whole layer, {repeats} replays per run, position {}): runs {} -> median {:.4} ms",
            ms.position,
            ms.runs.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>().join(" "),
            ms.median
        );
    }
    Ok(())
}
