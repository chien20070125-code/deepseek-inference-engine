//! Bulk reader, dense half, against the CPU reference.
//!
//! Without the model: the product kernel. With it (`-- --ignored --test-threads 1`): teacher-forced runs of single blocks over
//! dumps of `dsrs layer-dump`: every row gets the dump's block input, the routed experts' sum is the dump's (MoE output minus the
//! shared expert computed on the CPU), everything else comes from the GPU, also the compressed rows, keys and choices of the
//! source blocks (these run first, on their own dumped inputs). Then the same rows in other slices must give the same bits.
//!
//! Dumps (folders with L<n> inside; a missing one fails the test): DSRS_DUMP_SHORT (all steps of every position; made with
//! --ix-topk 24 --cand-blocks 6), DSRS_DUMP_LONG (1,152 positions, real parameters, steps of the last 24), DSRS_DUMP_L1 (block 1),
//! DSRS_DUMP_PICTURE (as the short one, a prompt with a picture in it twice).

use ds_cuda::comp::GRP_SLOTS;
use ds_cuda::layer::{Share, Tensor};
use ds_cuda::pack::{pack_row, unpack_row, Fmt};
use ds_cuda::read::*;
use ds_cuda::{DevBuf, HostBuf};
use ds_gguf::GgufSet;
use ds_ref::ops;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

const D: usize = 5120;
const H: usize = 4 * D;
/// Limits for the streams leaving the block (relative L2 per row): of the worst row and of the mean. The large products are made in fp16, which
/// moves the shared expert's and the attention's output by 2e-3 to 4e-3 of themselves, a small part of what 2-bit experts do to it. Measured on
/// all blocks of the dumps: rows at most 5.7e-3, means at most 1.8e-3. (In fp32 the limit was 1e-3.)
const TOL_H: f64 = 8e-3;
const TOL_MEAN: f64 = 2.5e-3;
/// A router pick may differ from the reference only when the scores (with bias) of the swapped experts are this close; measured: 4.5e-3.
const PICK_MARGIN: f32 = 8e-3;
/// Values that are made in fp32 by kernels of our own: their bits depend on the row alone, however the rows are cut into slices.
/// (Not in an Engram block, whose streams are changed by a large product before all this.)
const EXACT: [&str; 10] = ["x_attn", "win", "ckr", "cgr", "lat", "comp", "ik", "iq", "iw", "score"];

type Res<T> = Result<T, String>;
fn es<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

fn dir(env: &str, default: &str) -> PathBuf {
    std::env::var_os(env).map(PathBuf::from).unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs").join(default))
}

fn open_model() -> Res<GgufSet> {
    let d = std::env::var("DSRS_GGUF").unwrap_or_else(|_| panic!("set DSRS_GGUF to the model's folder"));
    let mut v: Vec<PathBuf> = std::fs::read_dir(&d).map_err(es)?.filter_map(|e| Some(e.ok()?.path())).filter(|p| p.to_string_lossy().contains("-of-") && p.extension().is_some_and(|e| e == "gguf")).collect();
    v.sort_by_key(|p| p.to_string_lossy().rsplit("-of-").nth(1).and_then(|s| s.rsplit('-').next().and_then(|n| n.parse::<u32>().ok())));
    GgufSet::open_paths(&v).map_err(es)
}

struct Dump {
    dir: PathBuf,
    meta: HashMap<String, String>,
    n: usize,
    from: usize,
}
impl Dump {
    fn open(root: &Path, l: usize) -> Res<Dump> {
        let dir = root.join(format!("L{l}"));
        let text = std::fs::read_to_string(dir.join("meta.txt")).map_err(|e| format!("{}: {e}", dir.display()))?;
        let meta: HashMap<String, String> = text.lines().filter_map(|x| x.split_once(" = ")).map(|(k, v)| (k.trim().into(), v.trim().into())).collect();
        let num = |k: &str| meta.get(k).and_then(|v| v.parse::<usize>().ok());
        Ok(Dump { n: num("positions").ok_or("positions")?, from: num("detail_from").unwrap_or(0), dir, meta })
    }
    fn num(&self, k: &str) -> Option<usize> {
        self.meta.get(k)?.parse().ok()
    }
    fn list(&self, k: &str) -> Vec<u64> {
        self.meta.get(k).map_or(Vec::new(), |v| v.split(',').filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect())
    }
    fn file(&self, name: &str) -> Res<Vec<f32>> {
        let b = std::fs::read(self.dir.join(format!("{name}.f32"))).map_err(|e| format!("{name}: {e}"))?;
        Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

/// Scalars and roles from the metadata.
struct Info {
    ratio: Vec<usize>,
    kv: Vec<usize>,
    ix: Vec<usize>,
    cand_src: usize,
    base: ReadCfg,
    freqs: [Vec<f32>; 2],
}
impl Info {
    fn read(set: &GgufSet) -> Res<Info> {
        let c = ds_ref::Config::from_gguf(set)?;
        let f = |orig, base| ops::rope_freqs(c.rope_dim, orig, base, c.yarn_factor, c.yarn_beta_fast, c.yarn_beta_slow);
        Ok(Info {
            freqs: [f(0, c.rope_base), f(c.yarn_orig, c.comp_rope_base)],
            base: ReadCfg {
                eps: c.eps, hc_eps: c.hc_eps, route_scale: c.route_scale, swiglu_limit: c.swiglu_limit, hc_iters: c.hc_iters as i32, ratio: 0,
                is_source: false, is_index: false, cand: Cand::None, topk: c.ix_topk, cand_blocks: c.cand_blocks, cand_block: c.cand_block, rows_only: false, share: Share::WHOLE,
            },
            ratio: c.ratios,
            kv: c.kv_src,
            ix: c.ix_src,
            cand_src: c.cand_src,
        })
    }
    fn latest(v: &[usize], l: usize) -> Option<usize> {
        v.iter().copied().filter(|&s| s <= l).max()
    }
}

/// Rows of a KV source in memory of their own: rows, keys, compressor products.
struct Src {
    b: [DevBuf; 4],
    max_rows: usize,
}
impl Src {
    fn new(max_rows: usize) -> Res<Src> {
        let buf = |n: usize| DevBuf::new(n).map_err(es);
        let n = max_rows.max(1);
        Ok(Src { b: [buf(n * 288)?, buf(n * 80)?, buf(GRP_SLOTS * 2048)?, buf(GRP_SLOTS * 2048)?], max_rows })
    }
    fn at(&self) -> SourceRows {
        SourceRows { rows: self.b[0].ptr(), keys: self.b[1].ptr(), grp_kv: self.b[2].ptr(), grp_gate: self.b[3].ptr(), max_rows: self.max_rows }
    }
}
/// A choice for `rows` positions in memory of its own.
struct Chosen {
    mem: DevBuf,
    rows: usize,
    c: Choice,
}
impl Chosen {
    fn new(rows: usize, max_blocks: usize) -> Res<Chosen> {
        let mem = DevBuf::new(Choice::need(rows, max_blocks)).map_err(es)?;
        let c = unsafe { Choice::at(mem.ptr(), rows, max_blocks) };
        Ok(Chosen { mem, rows, c })
    }
    fn lists(&self) -> Res<(Vec<i32>, Vec<i32>)> {
        let (mut idx, mut cnt) = (vec![0i32; self.rows * TOPK], vec![0i32; self.rows]);
        self.mem.download(0, &mut idx).map_err(es)?;
        self.mem.download(self.rows * TOPK * 4, &mut cnt).map_err(es)?;
        Ok((idx, cnt))
    }
    /// The candidate blocks of `o`, and no choice yet.
    fn with_blocks_of(o: &Chosen, max_blocks: usize) -> Res<Chosen> {
        let new = Chosen::new(o.rows, max_blocks)?;
        new.mem.upload(0, &bytes(&o.mem)).map_err(es)?;
        new.set(&vec![-7; o.rows * TOPK], &vec![-7; o.rows])?;
        Ok(new)
    }
    fn set(&self, idx: &[i32], cnt: &[i32]) -> Res<()> {
        self.mem.upload(0, idx).map_err(es)?;
        self.mem.upload(self.rows * TOPK * 4, cnt).map_err(es)
    }
}
/// `s` rows of the whole buffers from row `off` on, at position `p0`, first in the seam.
fn slice(h: &DevBuf, pre: &DevBuf, eng: Option<&DevBuf>, off: usize, s: usize, p0: usize) -> Slice {
    with_picture(h, pre, eng, None, off, s, p0)
}
/// The same where `pic` marks the rows of a picture.
fn with_picture(h: &DevBuf, pre: &DevBuf, eng: Option<&DevBuf>, pic: Option<&DevBuf>, off: usize, s: usize, p0: usize) -> Slice {
    let engram = eng.map_or(std::ptr::null(), |e| e.at(off * 24 * ENGRAM_ROW));
    Slice { h: h.at(off * H * 4), pre: pre.at(off * 16), engram, picture: pic.map_or(std::ptr::null(), |p| p.at(off) as _), s, p0, at: 0 }
}
fn bytes(b: &DevBuf) -> Vec<u8> {
    let mut v = vec![0u8; b.len()];
    b.download(0, &mut v).unwrap();
    v
}

struct Block {
    layer: ReadLayer,
    ring: DevBuf,
    _bufs: Vec<DevBuf>,
}
fn block(set: &GgufSet, info: &Info, l: usize, topk: usize, cand_blocks: usize) -> Res<Block> {
    part(set, info, l, topk, cand_blocks, Share::WHOLE)
}
/// What a card holds of a block.
fn part(set: &GgufSet, info: &Info, l: usize, topk: usize, cand_blocks: usize, share: Share) -> Res<Block> {
    let is_ix = info.ix.contains(&l) && info.ratio[l] > 0;
    let cfg = ReadCfg {
        ratio: info.ratio[l],
        is_source: info.kv.contains(&l) && info.ratio[l] > 0,
        is_index: is_ix,
        cand: if l == info.cand_src { Cand::Make } else if is_ix && l > info.cand_src { Cand::Use } else { Cand::None },
        topk,
        cand_blocks,
        share: share.clone(),
        ..info.base.clone()
    };
    let freqs = DevBuf::from_slice(&info.freqs[(cfg.ratio > 0) as usize]).map_err(es)?;
    let mut bufs = Vec::new();
    // the buffers move into the Block next to the layer, so the addresses stay valid as long as it does
    let layer = unsafe {
        ReadLayer::new(&cfg, freqs.ptr() as *const f32, &mut |name| {
            let Some(t) = set.tensor(&format!("blk.{l}.{name}")) else { return Ok(None) };
            let v = share.of(name, Tensor { fmt: t.ty.id(), bytes: set.read_tensor(t).map_err(es)? })?;
            let b = DevBuf::from_slice(&v.bytes).map_err(es)?;
            let r = DevTensor { ptr: b.ptr(), fmt: v.fmt };
            bufs.push(b);
            Ok(Some(r))
        })?
    };
    bufs.push(freqs);
    let ring = new_ring().map_err(es)?;
    ring.upload(0, &vec![0xffu8; ring.len()]).map_err(es)?; // E4M3 NaN: a row nobody wrote must show up
    Ok(Block { layer, ring, _bufs: bufs })
}

/// Values of one run, all rows of the dump, by name (dump names); integers as f32.
#[derive(Default)]
struct Out {
    v: BTreeMap<&'static str, Vec<f32>>,
    lists: Vec<Vec<i32>>,
    state: Vec<Vec<u8>>,
}

struct Case {
    set: GgufSet,
    info: Info,
    d: Dump,
    l: usize,
    helpers: Vec<Dump>,
    /// Routed experts' sum and shared expert of the rows with details (reference).
    routed: Vec<f32>,
    shared: Vec<f32>,
}

impl Case {
    fn new(root: &Path, l: usize) -> Res<Case> {
        let set = open_model()?;
        let info = Info::read(&set)?;
        let d = Dump::open(root, l)?;
        let mut need = Vec::new();
        if info.ratio[l] > 0 {
            need = vec![Info::latest(&info.kv, l).unwrap(), Info::latest(&info.ix, l).unwrap()];
            need.dedup();
            need.retain(|&x| x != l);
        }
        let helpers = need.iter().map(|&x| Dump::open(root, x)).collect::<Res<Vec<_>>>()?;
        // shared expert on the CPU from the reference's FFN input
        ds_ref::mat::set_threads(4);
        let mat = |n: &str| -> Res<ds_ref::mat::Mat> {
            let t = set.require_tensor(&format!("blk.{l}.{n}")).map_err(es)?;
            Ok(ds_ref::mat::Mat { fmt: ds_quant::QuantFormat::from_ggml_type(t.ty.id()).map_err(es)?, k: t.dims[0] as usize, rows: t.n_rows() as usize, data: std::sync::Arc::new(set.read_tensor(t).map_err(es)?), off: 0 })
        };
        let (g, u, w) = (mat("ffn_gate_shexp.weight")?, mat("ffn_up_shexp.weight")?, mat("ffn_down_shexp.weight")?);
        let (x, moe) = (d.file("x_ffn")?, d.file("moe_out")?);
        let mut shared = Vec::new();
        for r in x.chunks(D) {
            let gu = ds_ref::mat::matvec_many(&[(&g, r), (&u, r)]);
            let a: Vec<f32> = gu[0].iter().zip(&gu[1]).map(|(&g, &u)| ops::swiglu(g, u, info.base.swiglu_limit)).collect();
            shared.extend(ds_ref::mat::matvec(&w, &a));
        }
        let routed = moe.iter().zip(&shared).map(|(m, s)| m - s).collect();
        Ok(Case { set, info, d, l, helpers, routed, shared })
    }

    fn run(&self, cuts: &[usize]) -> Res<Out> {
        self.run_with(cuts, false)
    }

    /// `ref_window`: after every slice its window rows in the ring are replaced by the reference's.
    fn run_with(&self, cuts: &[usize], ref_window: bool) -> Res<Out> {
        let (n, info, from) = (self.d.n, &self.info, self.d.from);
        assert_eq!(cuts.iter().sum::<usize>(), n);
        let (topk, cb) = (self.d.num("topk").unwrap_or(info.base.topk), self.d.num("cand_blocks").unwrap_or(info.base.cand_blocks));
        let ratio = info.ratio[self.l];
        let max_rows = if ratio > 0 { n / ratio } else { 0 };
        let src = Src::new(max_rows.max(1))?;
        for b in &src.b {
            b.upload(0, &vec![0xffu8; b.len()]).map_err(es)?;
        }
        let ch = Chosen::new(n, max_rows.div_ceil(8).max(1))?;
        let most = *cuts.iter().max().unwrap();
        let ws = ReadWs::new(most, most, max_rows, true)?;
        let up = |d: &Dump| -> Res<(DevBuf, DevBuf)> { Ok((DevBuf::from_slice(&d.file("h_in")?).map_err(es)?, DevBuf::from_slice(&d.file("pre_in")?).map_err(es)?)) };
        let mut helpers = Vec::new();
        for d in &self.helpers {
            assert_eq!(d.meta.get("tokens"), self.d.meta.get("tokens"), "dumps of different prompts");
            let l = d.num("layer").unwrap();
            helpers.push((block(&self.set, info, l, topk, cb)?, up(d)?, self.engram(d, l)?));
        }
        let b = block(&self.set, info, self.l, topk, cb)?;
        let (h, pre) = up(&self.d)?;
        let eng = self.engram(&self.d, self.l)?;
        let flags = self.d.list("picture").into_iter().map(|v| v as u8).collect::<Vec<_>>();
        let pic = if flags.is_empty() { None } else { Some(DevBuf::from_slice(&flags).map_err(es)?) };
        let win_ref = if ref_window { self.d.file("win")? } else { Vec::new() };
        let mut o = Out::default();
        let put = |o: &mut Out, k: &'static str, v: Vec<f32>| o.v.entry(k).or_default().extend(v);
        let nul = std::ptr::null_mut();
        let mut p0 = 0;
        for &s in cuts {
            let choice = ch.c.from_row(p0);
            for (hb, (hh, hp), he) in &helpers {
                unsafe { ws.part_a(&hb.layer, hb.ring.ptr(), Some(&src.at()), Some(&choice), &with_picture(hh, hp, he.as_ref(), pic.as_ref(), p0, s, p0), nul)? };
            }
            let sl = with_picture(&h, &pre, eng.as_ref(), pic.as_ref(), p0, s, p0);
            unsafe { ws.part_a(&b.layer, b.ring.ptr(), Some(&src.at()), Some(&choice), &sl, nul)? };
            // every value of the rows with details; the attention state of all rows
            let get = |v: Val, w: usize| -> Res<Vec<f32>> {
                let mut x = vec![0f32; s * w];
                if let Val::O | Val::Q = v {
                    // kept in fp16
                    let mut h = vec![0u16; s * w];
                    ws.download(v, &mut h)?;
                    x = h.into_iter().map(ds_quant::fp::f16_to_f32).collect();
                } else {
                    ws.download(v, &mut x)?;
                }
                Ok(x[from.saturating_sub(p0).min(s) * w..].to_vec())
            };
            for (k, v, w) in [("a_mix", Val::AMix, 24), ("x_attn", Val::XAttn, D), ("qr", Val::Qr, 1280), ("q", Val::Q, 32768), ("o", Val::O, 32768), ("attn_out", Val::AttnOut, D), ("f_mix", Val::FMix, 24), ("x_ffn", Val::XFfn, D), ("rscore", Val::RScore, 384), ("rw", Val::Rw, 6), ("shared", Val::Moe, D)] {
                put(&mut o, k, get(v, w)?);
            }
            if b.layer.has_engram() {
                put(&mut o, "engram_in", get(Val::EngIn, H)?);
                put(&mut o, "engram_gates", get(Val::EngGates, 4)?);
            }
            let skip = from.saturating_sub(p0).min(s);
            let streams = |o: &mut Out, k: &'static str| -> Res<()> {
                let mut x = vec![0f32; (s - skip) * H];
                h.download((p0 + skip) * H * 4, &mut x).map_err(es)?;
                put(o, k, x);
                Ok(())
            };
            streams(&mut o, "mid")?;
            let mut pk = vec![0u16; s * 6];
            ws.download(Val::Picks, &mut pk)?;
            put(&mut o, "picks", pk[skip * 6..].iter().map(|&v| v as f32).collect());
            let mut kv = vec![0u8; s * 528];
            ws.download(Val::KvNew, &mut kv)?;
            put(&mut o, "win", unpack(Fmt::Fp8, &kv));
            if b.layer.cfg.is_source {
                let all = |v: Val, rows: usize| -> Res<Vec<f32>> {
                    let mut x = vec![0f32; rows * 512];
                    ws.download(v, &mut x)?;
                    Ok(x)
                };
                put(&mut o, "ckr", all(Val::Ckr, s)?);
                if ratio > 1 {
                    put(&mut o, "cgr", all(Val::Cgr, s)?);
                }
                put(&mut o, "lat", all(Val::Lat, (p0 + s) / ratio - p0 / ratio)?);
            }
            if b.layer.cfg.is_index {
                self.scores(&ws, &mut o, p0, s)?;
            }
            // routed experts: the reference's sum (rows without details: nothing, and they are not compared)
            let mut m = vec![0f32; s * D];
            ws.download(Val::Moe, &mut m)?;
            let r0 = (p0 + skip - from.min(p0 + skip)) * D;
            for (a, r) in m[skip * D..].iter_mut().zip(&self.routed[r0..]) {
                *a += r;
            }
            put(&mut o, "moe_out", m[skip * D..].to_vec());
            ws.upload(Val::Moe, &m)?;
            unsafe { ws.part_b(&b.layer, &sl, nul)? };
            streams(&mut o, "h_out")?;
            if ref_window {
                for p in p0..p0 + s {
                    let mut row = [0u8; 528];
                    pack_row(Fmt::Fp8, &win_ref[p * 512..(p + 1) * 512], &mut row);
                    b.ring.upload(p % RING * 528, &row).map_err(es)?;
                }
            }
            p0 += s;
        }
        let mut pv = vec![0f32; n * 4];
        pre.download(0, &mut pv).map_err(es)?;
        put(&mut o, "pre_out", pv);
        o.state.push(bytes(&b.ring));
        if ratio > 0 {
            o.state.extend(src.b.iter().map(bytes));
            let (comp, ik) = (unpack(Fmt::Fp4, &o.state[1]), unpack(Fmt::Fp4p, &o.state[2]));
            put(&mut o, "comp", comp);
            put(&mut o, "ik", ik);
            let (idx, cnt) = ch.lists()?;
            o.lists = cnt.iter().enumerate().map(|(t, &c)| idx[t * TOPK..t * TOPK + c as usize].to_vec()).collect();
        }
        Ok(o)
    }

    /// Query, head weights and scores of the rows that needed scores (the ones the dump has).
    fn scores(&self, ws: &ReadWs, o: &mut Out, p0: usize, s: usize) -> Res<()> {
        let have: Vec<usize> = (p0..p0 + s).filter(|p| self.d.meta.contains_key(&format!("score_n.{p}"))).collect();
        let Some(&first) = have.first() else { return Ok(()) };
        let (mut q, mut qs, mut iw) = (vec![0i8; s * 4096], vec![0f32; s * 128], vec![0f32; s * 32]);
        ws.download(Val::Iq8, &mut q)?;
        ws.download(Val::IqScale, &mut qs)?;
        ws.download(Val::Iw, &mut iw)?;
        let ratio = self.info.ratio[self.l];
        let stride = ((p0 + s) / ratio).div_ceil(128) * 128;
        let mut sc = vec![0f32; have.len() * stride];
        ws.download(Val::Score, &mut sc)?;
        for &p in &have {
            let t = p - p0;
            o.v.entry("iq").or_default().extend((0..4096).map(|i| q[t * 4096 + i] as f32 * qs[t * 128 + i / 32]));
            o.v.entry("iw").or_default().extend(&iw[t * 32..(t + 1) * 32]);
            o.v.entry("score").or_default().extend(&sc[(p - first) * stride..][..(p + 1) / ratio]);
        }
        Ok(())
    }

    /// Table rows of an Engram block, read from the model file.
    fn engram(&self, d: &Dump, l: usize) -> Res<Option<DevBuf>> {
        if self.set.tensor(&format!("blk.{l}.engram_kv.weight")).is_none() {
            return Ok(None);
        }
        let t = self.set.require_tensor("per_layer_token_embd.weight").map_err(es)?;
        let mut b = vec![0u8; d.n * 24 * ENGRAM_ROW];
        for p in 0..d.n {
            for (i, r) in d.list(&format!("engram_rows.{p}")).into_iter().enumerate() {
                self.set.read_range_into(t, r * ENGRAM_ROW as u64, &mut b[(p * 24 + i) * ENGRAM_ROW..][..ENGRAM_ROW]).map_err(es)?;
            }
        }
        Ok(Some(DevBuf::from_slice(&b).map_err(es)?))
    }

    fn check(&self, o: &Out) -> Res<()> {
        let steps = [("engram_in", H), ("engram_gates", 4), ("x_attn", D), ("qr", 1280), ("q", 32768), ("win", 512), ("ckr", 512), ("cgr", 512), ("lat", 512), ("comp", 512), ("ik", 128), ("iq", 4096), ("iw", 32), ("score", 0), ("o", 32768), ("attn_out", D), ("a_mix", 24), ("mid", H), ("f_mix", 24), ("x_ffn", D), ("rscore", 384), ("rw", 6), ("shared", D), ("moe_out", D), ("h_out", H)];
        println!("block {}: {} positions, steps of {}", self.l, self.d.n, self.d.n - self.d.from);
        println!("{:<13} {:>6} {:>11} {:>11} {:>16}", "step", "rows", "max rel L2", "mean rel L2", "values differ");
        let mut worst = 0.0f64;
        let (flips, mut fail) = (self.window_flips(o)?, true);
        let picks = self.d.file("picks")?;
        for (name, w) in steps {
            let Some(g) = o.v.get(name) else { continue };
            if name == "ik" && !self.info.kv.contains(&self.l) {
                continue; // only the dumps of the source blocks have the keys
            }
            let r = if name == "shared" { self.shared.clone() } else { self.d.file(name)? };
            // the reference stores -inf for rows outside the candidate blocks, the kernels leave their scores and mask them later
            let masked: Vec<f32>;
            let g = if name == "score" && g.len() == r.len() {
                masked = g.iter().zip(&r).map(|(&g, &r)| if r == f32::NEG_INFINITY { r } else { g }).collect();
                &masked
            } else {
                g
            };
            if g.len() != r.len() {
                return Err(format!("{name}: {} values, the dump has {}", g.len(), r.len()));
            }
            let w = if w == 0 { g.len() } else { w };
            let mut rel: Vec<f64> = Vec::new();
            for (i, (a, b)) in g.chunks(w).zip(r.chunks(w)).enumerate() {
                if name == "rw" && o.v["picks"][i * 6..i * 6 + 6] != picks[i * 6..i * 6 + 6] {
                    continue; // weights of other experts
                }
                let e = a.iter().zip(b).filter(|(x, y)| x != y).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>();
                let q = b.iter().filter(|v| v.is_finite()).map(|y| (*y as f64).powi(2)).sum::<f64>();
                rel.push((e / q.max(1e-300)).sqrt());
            }
            let max = rel.iter().fold(0.0f64, |m, &v| if v.is_nan() || v > m { v } else { m });
            let differ = g.iter().zip(&r).filter(|(a, b)| a != b).count();
            let worst_row = rel.iter().enumerate().fold(0, |m, (i, &v)| if v > rel[m] { i } else { m });
            println!("{name:<13} {:>6} {max:>11.3e} {:>11.3e} {differ:>8}/{} (row {worst_row})", rel.len(), rel.iter().sum::<f64>() / rel.len() as f64, g.len());
            if name == "h_out" {
                worst = max;
                let mean = rel.iter().sum::<f64>() / rel.len() as f64;
                // the streams of the first block are the embedding alone, small beside what the block adds
                fail = !(max <= if self.l == 0 { 2.0 } else { 1.0 } * TOL_H && mean <= TOL_MEAN);
                println!("window rows with a flipped value: {flips:?}");
            }
        }
        // router picks
        let bias = |name: &str| -> Res<Vec<f32>> {
            let t = self.set.require_tensor(&format!("blk.{}.{name}.bias", self.l)).map_err(es)?;
            Ok(self.set.read_tensor(t).map_err(es)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
        };
        let (bias, flags) = ([bias("exp_probs_b")?, bias("exp_probs_b_vl")?], self.d.list("picture"));
        let rs = self.d.file("rscore")?;
        let mut bad = 0;
        let mut ndiff = 0;
        for (i, (g, r)) in o.v["picks"].chunks(6).zip(picks.chunks(6)).enumerate() {
            if g == r {
                continue;
            }
            ndiff += 1;
            let key = |e: f32| rs[i * 384 + e as usize] + bias[flags.get(self.d.from + i).map_or(0, |&f| f as usize)][e as usize];
            let gap = g.iter().zip(r).map(|(&a, &b)| (key(a) - key(b)).abs()).fold(0.0, f32::max);
            println!("  position {}: picks {g:?}, reference {r:?}, largest score gap of a swap {gap:.3e}", self.d.from + i);
            bad += (gap > PICK_MARGIN) as usize;
        }
        println!("router picks: {ndiff} of {} rows differ, {bad} of them by more than {PICK_MARGIN:e}", picks.len() / 6);
        // compressed rows attended
        let mut ld = 0;
        for (p, l) in o.lists.iter().enumerate() {
            let r: Vec<i32> = self.d.list(&format!("comp_rows.{p}")).into_iter().map(|v| v as i32).collect();
            if *l == r {
                continue;
            }
            ld += 1;
            let a: Vec<_> = l.iter().filter(|x| !r.contains(x)).collect();
            let b: Vec<_> = r.iter().filter(|x| !l.contains(x)).collect();
            println!("  position {p}: compressed rows {a:?} instead of {b:?}{}", self.swap_gap(p, &a, &b, o)?);
        }
        println!("compressed-row lists: {ld} of {} differ", o.lists.len());
        if bad > 0 || ndiff * 12 > picks.len() / 6 || fail {
            return Err(format!("block {}: {bad} wrong picks, h_out {worst:.3e} (limits {TOL_H:e}, mean {TOL_MEAN:e})", self.l));
        }
        // a list may differ only by rows whose reference scores are close to the cut (see swap_gap) and only rarely
        if ld * 200 > o.lists.len().max(200) {
            return Err(format!("{ld} compressed-row lists differ"));
        }
        Ok(())
    }

    /// Positions whose window row differs from the reference's (a value that sat on an FP8 rounding border).
    fn window_flips(&self, o: &Out) -> Res<Vec<usize>> {
        let r = self.d.file("win")?;
        Ok(o.v["win"].chunks(512).zip(r.chunks(512)).enumerate().filter(|(_, (a, b))| a != b).map(|(p, _)| p).collect())
    }

    /// The reference and GPU scores of the swapped rows, for index sources (they have the scores).
    fn swap_gap(&self, p: usize, a: &[&i32], b: &[&i32], o: &Out) -> Res<String> {
        let Some(g) = o.v.get("score") else { return Ok(String::new()) };
        let r = self.d.file("score")?;
        let mut at = 0;
        for q in 0..p {
            at += self.d.num(&format!("score_n.{q}")).unwrap_or(0);
        }
        let f = |x: &i32| (r[at + *x as usize], g[at + *x as usize]);
        Ok(format!("; (reference, GPU) score {:?} / {:?}", a.iter().map(|x| f(x)).collect::<Vec<_>>(), b.iter().map(|x| f(x)).collect::<Vec<_>>()))
    }
}

fn unpack(f: Fmt, b: &[u8]) -> Vec<f32> {
    let mut o = vec![0f32; b.len() / f.row_bytes() * f.values()];
    for (r, x) in b.chunks_exact(f.row_bytes()).zip(o.chunks_mut(f.values())) {
        unpack_row(f, r, x);
    }
    o
}

/// Relative L2 of each row of `w` values.
fn far(a: &[f32], b: &[f32], w: usize) -> Vec<f64> {
    let d = |(a, b): (&[f32], &[f32])| {
        let e: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum();
        (e / b.iter().map(|y| (*y as f64).powi(2)).sum::<f64>().max(1e-300)).sqrt()
    };
    a.chunks(w).zip(b.chunks(w)).map(d).collect()
}

/// The same rows in other slices: the same state and choices, bit for bit, and streams as close as those of the reference.
fn same(a: &Out, b: &Out, what: &str) {
    let engram = a.v.contains_key("engram_in");
    for k in EXACT.iter().filter(|k| !engram && a.v.contains_key(*k)) {
        let bits = |x: &Vec<f32>| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert!(bits(&a.v[k]) == bits(&b.v[k]), "{k} differs between one slice and {what}");
    }
    let lists = a.lists.iter().zip(&b.lists).filter(|(a, b)| a != b).count();
    assert!(lists * 50 <= if engram { a.lists.len() } else { 0 }, "{lists} choices differ between one slice and {what}");
    assert!(engram || a.state == b.state, "conversation state differs between one slice and {what}");
    let d = far(&a.v["h_out"], &b.v["h_out"], H);
    let (max, mean) = (d.iter().fold(0.0, |m: f64, &v| m.max(v)), d.iter().sum::<f64>() / d.len() as f64);
    println!("{what}: state and choices equal to the one-slice run, streams {max:.1e} apart (mean {mean:.1e})");
    assert!(max <= TOL_H && mean <= TOL_MEAN);
}

fn full(env: &str, default: &str, l: usize) {
    let c = Case::new(&dir(env, default), l).unwrap();
    let n = c.d.n;
    let one = c.run(&[n]).unwrap();
    c.check(&one).unwrap();
    same(&one, &c.run(&[64, n - 64]).unwrap(), "64 + rest");
    let mut v = vec![64; n / 64];
    v.extend((n % 64 > 0).then_some(n % 64));
    same(&one, &c.run(&v).unwrap(), "slices of 64");
    same(&one, &c.run(&[65, 1, 2, 37, n - 105]).unwrap(), "65 + 1 + 2 + 37 + rest");
}
fn short(l: usize) {
    full("DSRS_DUMP_SHORT", "comp/short", l)
}
fn long(l: usize) {
    full("DSRS_DUMP_LONG", "comp/long", l)
}

macro_rules! dump_tests {
    ($($name:ident: $f:ident($l:expr);)*) => { $(
        #[test]
        #[ignore = "needs the model and the dumps (see the head of this file)"]
        fn $name() { $f($l) }
    )* };
}
fn l1(l: usize) {
    full("DSRS_DUMP_L1", "dump/l1", l)
}
fn picture(l: usize) {
    full("DSRS_DUMP_PICTURE", "dump/picture", l)
}
dump_tests! {
    block1_engram: l1(1);
    block2_short: short(2);
    block3_short: short(3);
    block8_short: short(8);
    block14_short: short(14);
    block20_short: short(20);
    block24_short: short(24);
    block36_short: short(36);
    block39_short: short(39);
    block2_long: long(2);
    block3_long: long(3);
    block8_long: long(8);
    block14_long: long(14);
    block20_long: long(20);
    block24_long: long(24);
    block36_long: long(36);
    block39_long: long(39);
    block0_picture: picture(0);
    block1_picture: picture(1);
    block2_picture: picture(2);
    block3_picture: picture(3);
    block14_picture: picture(14);
    block20_picture: picture(20);
    block24_picture: picture(24);
    block36_picture: picture(36);
    block39_picture: picture(39);
}

/// A block in two halves, as two cards compute it (here one card, one half after the other): each adds the other one's part to its
/// attention output and to its experts' sum. Both must end with the same bits, close to those of the block in one piece.
fn halves(env: &str, default: &str, l: usize) {
    let c = Case::new(&dir(env, default), l).unwrap();
    let (n, info, ratio) = (c.d.n, &c.info, c.info.ratio[l]);
    let whole = c.run(&[n]).unwrap();
    let (topk, cb) = (c.d.num("topk").unwrap_or(info.base.topk), c.d.num("cand_blocks").unwrap_or(info.base.cand_blocks));
    let max_rows = if ratio > 0 { n / ratio } else { 0 };
    let cuts = [70, n - 70];
    struct Half {
        b: Block,
        helpers: Vec<(Block, DevBuf, DevBuf)>,
        src: Src,
        ch: Chosen,
        ws: ReadWs,
        h: DevBuf,
        pre: DevBuf,
        host: HostBuf,
    }
    let up = |d: &Dump, k: &str| DevBuf::from_slice(&d.file(k).unwrap()).unwrap();
    let two = Share::halves(l).map(|share| Half {
        b: part(&c.set, info, l, topk, cb, share).unwrap(),
        helpers: c.helpers.iter().map(|d| (block(&c.set, info, d.num("layer").unwrap(), topk, cb).unwrap(), up(d, "h_in"), up(d, "pre_in"))).collect(),
        src: Src::new(max_rows.max(1)).unwrap(),
        ch: Chosen::new(n, max_rows.div_ceil(8).max(1)).unwrap(),
        ws: ReadWs::new(cuts[1], cuts[1], max_rows, false).unwrap(),
        h: up(&c.d, "h_in"),
        pre: up(&c.d, "pre_in"),
        host: HostBuf::new(cuts[1] * (D * 2 + 4)).unwrap(),
    });
    let eng = c.engram(&c.d, l).unwrap();
    let nul = std::ptr::null_mut();
    let mut p0 = 0;
    let mut picks = [Vec::new(), Vec::new()];
    for s in cuts {
        let bytes = s * D * 2; // the values; the scales of the rows behind them
        // SAFETY of all calls: the buffers hold the rows of the dump, and every download waits for the work before it.
        unsafe {
            for x in &two {
                let ch = x.ch.c.from_row(p0);
                for (b, h, pre) in &x.helpers {
                    x.ws.part_a(&b.layer, b.ring.ptr(), Some(&x.src.at()), Some(&ch), &slice(h, pre, None, p0, s, p0), nul).unwrap();
                }
                x.ws.attention(&x.b.layer, x.b.ring.ptr(), Some(&x.src.at()), Some(&ch), &slice(&x.h, &x.pre, eng.as_ref(), p0, s, p0), nul).unwrap();
                x.ws.sum_out(x.ws.val(Val::AttnOut).0, x.host.ptr() as _, x.host.ptr().wrapping_add(bytes) as _, s, nul).unwrap();
            }
            sync().unwrap();
            for (k, x) in two.iter().enumerate() {
                let sl = slice(&x.h, &x.pre, eng.as_ref(), p0, s, p0);
                x.ws.sum_in(two[1 - k].host.ptr() as _, two[1 - k].host.ptr().wrapping_add(bytes) as _, x.ws.val(Val::AttnOut).0, s, nul).unwrap();
                x.ws.ffn(&x.b.layer, x.b.ring.ptr(), Some(&x.src.at()), Some(&x.ch.c.from_row(p0)), &sl, nul).unwrap();
            }
            sync().unwrap();
            two.iter().for_each(|x| x.ws.sum_out(x.ws.val(Val::Moe).0, x.host.ptr() as _, x.host.ptr().wrapping_add(bytes) as _, s, nul).unwrap());
            sync().unwrap();
            for (k, x) in two.iter().enumerate() {
                x.ws.sum_in(two[1 - k].host.ptr() as _, two[1 - k].host.ptr().wrapping_add(bytes) as _, x.ws.val(Val::Moe).0, s, nul).unwrap();
                let mut m = vec![0f32; s * D];
                x.ws.download(Val::Moe, &mut m).unwrap();
                let skip = c.d.from.saturating_sub(p0).min(s);
                let r0 = (p0 + skip - c.d.from.min(p0 + skip)) * D;
                m[skip * D..].iter_mut().zip(&c.routed[r0..]).for_each(|(a, r)| *a += r);
                x.ws.upload(Val::Moe, &m).unwrap();
                let mut v = vec![0u16; s * 6];
                x.ws.download(Val::Picks, &mut v).unwrap();
                picks[k].extend(v);
                x.ws.part_b(&x.b.layer, &slice(&x.h, &x.pre, eng.as_ref(), p0, s, p0), nul).unwrap();
            }
            sync().unwrap();
        }
        p0 += s;
    }
    let [a, b] = &two;
    assert!(picks[0] == picks[1] && bytes(&a.h) == bytes(&b.h) && bytes(&a.pre) == bytes(&b.pre) && bytes(&a.b.ring) == bytes(&b.b.ring), "the halves end with different bits");
    let mut h = vec![0f32; n * H];
    a.h.download(0, &mut h).unwrap();
    let far = far(&h[c.d.from * H..], &whole.v["h_out"], H).into_iter().fold(0.0, f64::max);
    let same_picks = picks[0][c.d.from * 6..].iter().zip(&whole.v["picks"]).filter(|(a, b)| **a as f32 != **b).count();
    println!("block {l} in halves: {} rows at most {far:.2e} from the block in one piece, {same_picks} other picks", n - c.d.from);
    assert!(far < TOL_H && same_picks * 12 <= picks[0].len());
    // what later rows read depends only on what entered the block, and on the Engram
    assert!(eng.is_some() || bytes(&a.b.ring) == whole.state[0] && (ratio == 0 || (0..2).all(|i| bytes(&a.src.b[i]) == whole.state[1 + i])));
}

#[test]
#[ignore = "needs the model and the dumps (see the head of this file)"]
fn halves_of_a_block_add_up_to_it() {
    halves("DSRS_DUMP_L1", "dump/l1", 1);
    for l in [3, 20, 24, 39] {
        halves("DSRS_DUMP_SHORT", "comp/short", l);
    }
    halves("DSRS_DUMP_LONG", "comp/long", 20);
}

/// The workspace as the engine uses it (keep = false: buffers shared between steps, scores in batches) at the largest slice:
/// 4,096 rows at once and as 1,000 + 3,096, one after the other or with part a of both before part b, in memory of its own or lent,
/// leave the state of the keep = true run, bit for bit, and its streams but for the rounding; `rows_only` leaves the same rows and keys.
/// Inputs: the long dump's rows, repeated.
#[test]
#[ignore = "needs the model and the dumps (see the head of this file)"]
fn largest_slice_shared_buffers() {
    const S: usize = 4096;
    let set = open_model().unwrap();
    let info = Info::read(&set).unwrap();
    let root = dir("DSRS_DUMP_LONG", "comp/long");
    for ls in [&[2usize, 3][..], &[14], &[20, 24]] {
        let mut r = Rng(3);
        let eng = DevBuf::from_slice(&(0..S * 24 * ENGRAM_ROW).map(|i| if i % 18 == 1 { 0x20 } else { r.next() as u8 }).collect::<Vec<u8>>()).unwrap();
        let bl: Vec<Block> = ls.iter().map(|&l| block(&set, &info, l, 512, 2048).unwrap()).collect();
        let dumps: Vec<Dump> = ls.iter().map(|&l| Dump::open(&root, l).unwrap()).collect();
        let max_rows = S / info.ratio[ls[0]];
        // `both`: part a of all slices first; `rows_only`: just that call. Outputs: seam and streams per block, then the state.
        let run = |cuts: &[usize], keep: bool, both: bool, rows_only: bool| -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
            let (src, ch) = (Src::new(max_rows).unwrap(), Chosen::new(S, 0).unwrap());
            for b in src.b.iter().chain([&ch.mem]) {
                b.upload(0, &vec![0xffu8; b.len()]).unwrap();
            }
            let most = *cuts.iter().max().unwrap();
            let room = if both { S } else { most };
            // lent memory: the bytes behind it stay as they are
            let need = ReadWs::need(most, room, max_rows);
            let lent = (!keep).then(|| DevBuf::from_slice(&vec![0x5au8; need + 4096]).unwrap());
            let ws = match &lent {
                Some(m) => unsafe { ReadWs::at(m.ptr(), need, most, room, max_rows) }.unwrap(),
                None => ReadWs::new(most, room, max_rows, keep).unwrap(),
            };
            let (mut out, mut state) = (Vec::new(), Vec::new());
            let nul = std::ptr::null_mut();
            for (b, d) in bl.iter().zip(&dumps) {
                b.ring.upload(0, &vec![0xffu8; b.ring.len()]).unwrap();
                let rep = |name: &str, w: usize| -> DevBuf {
                    let v = d.file(name).unwrap();
                    DevBuf::from_slice(&(0..S * w).map(|i| v[i % (d.n * w)]).collect::<Vec<f32>>()).unwrap()
                };
                let (h, pre) = (rep("h_in", H), rep("pre_in", 4));
                let mut seam = [Vec::new(), Vec::new(), Vec::new()];
                let part_b = |sl: &Slice, seam: &mut [Vec<u8>; 3]| {
                    for (x, (v, w)) in seam.iter_mut().zip([(Val::XFfn, D * 4), (Val::Picks, 12), (Val::Rw, 24)]) {
                        let mut y = vec![0u8; (sl.at + sl.s) * w];
                        ws.download(v, &mut y).unwrap();
                        x.extend(&y[sl.at * w..]);
                    }
                    unsafe { ws.part_b(&b.layer, sl, nul).unwrap() };
                };
                let (mut p0, mut later) = (0, Vec::new());
                for &s in cuts {
                    let sl = Slice { at: if both { p0 } else { 0 }, ..slice(&h, &pre, b.layer.has_engram().then_some(&eng), p0, s, p0) };
                    if rows_only {
                        unsafe { ws.rows_only(&b.layer, b.ring.ptr(), Some(&src.at()), &sl, nul).unwrap() };
                    } else {
                        unsafe { ws.part_a(&b.layer, b.ring.ptr(), Some(&src.at()), Some(&ch.c.from_row(p0)), &sl, nul).unwrap() };
                        if both {
                            later.push(sl);
                        } else {
                            part_b(&sl, &mut seam);
                        }
                    }
                    p0 += s;
                }
                later.iter().for_each(|sl| part_b(sl, &mut seam));
                sync().unwrap();
                state.push(bytes(&b.ring));
                if !rows_only {
                    let hb = bytes(&h);
                    assert!(hb.chunks_exact(4).all(|c| f32::from_le_bytes(c.try_into().unwrap()).is_finite()), "a stream value is not finite");
                    out.extend(seam);
                    out.extend([hb, bytes(&pre)]);
                }
            }
            if !rows_only {
                out.push(bytes(&ch.mem));
            }
            state.extend(src.b.iter().map(bytes));
            if let Some(m) = &lent {
                assert!(bytes(m)[need..].iter().all(|&v| v == 0x5a), "wrote behind the lent memory");
            }
            (out, state)
        };
        let a = run(&[S], true, false, false);
        let two = &[1000, S - 1000][..];
        for (cuts, both, rows_only) in [(&[S][..], false, false), (two, false, false), (two, true, false), (two, false, true)] {
            let b = run(cuts, false, both, rows_only);
            assert!(a.0.len() == b.0.len() || (rows_only && b.0.is_empty()));
            for (i, (x, y)) in a.1.iter().zip(&b.1).enumerate() {
                assert!(x == y, "blocks {ls:?}, cut {cuts:?}, both {both}, rows only {rows_only}: state {i} differs");
            }
            // of each block: FFN input, picks, their weights, streams, pre vectors; then the choices
            let floats = |v: &Vec<u8>| v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
            let mut worst = 0.0;
            for (i, (x, y)) in a.0.iter().zip(&b.0).enumerate() {
                if i % 5 == 3 && i / 5 < ls.len() {
                    worst = far(&floats(y), &floats(x), H).into_iter().fold(worst, f64::max);
                }
            }
            println!("blocks {ls:?}, cut {cuts:?}, part a of both first {both}, rows only {rows_only}: state of the keep = true run, streams {worst:.1e} apart");
            assert!(worst <= 2.0 * TOL_H && a.0.last().filter(|_| !rows_only) == b.0.last());
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

/// Random but valid packed rows / keys, as if a conversation of `n` compressed rows had been read.
fn fill_source(src: &Src, n: usize, r: &mut Rng) {
    let mut rows = vec![0u8; n * 288];
    for row in rows.chunks_mut(288) {
        row[..256].iter_mut().for_each(|b| *b = r.next() as u8);
        row[256..].iter_mut().for_each(|b| *b = 0x18 + (r.next() % 16) as u8);
    }
    src.b[0].upload(0, &rows).unwrap();
    let mut keys = vec![0u8; n * 80];
    for row in keys.chunks_mut(80) {
        row[..64].iter_mut().for_each(|b| *b = r.next() as u8);
        row[64..68].iter_mut().for_each(|b| *b = 121 + (r.next() % 4) as u8);
    }
    src.b[1].upload(0, &keys).unwrap();
    for b in &src.b[2..] {
        b.upload(0, &(0..GRP_SLOTS * 512).map(|_| r.unit()).collect::<Vec<f32>>()).unwrap();
    }
}

/// The candidate blocks and the choice in a long conversation with the real parameters: the rows of the slice cross the point
/// where candidate blocks start (16,384 compressed rows), and one much later. Scores against an f64 sum over the GPU's own query,
/// the selections against ds-ref's functions on the GPU's scores (exact).
#[test]
#[ignore = "needs the model and the dumps (see the head of this file)"]
fn long_history_candidates() {
    let set = open_model().unwrap();
    let info = Info::read(&set).unwrap();
    let root = dir("DSRS_DUMP_LONG", "comp/long");
    let mut r = Rng(77);
    for p0 in [16384 - 40, 40_000] {
        let s = 70;
        let max_rows = p0 + s;
        let src = Src::new(max_rows).unwrap();
        fill_source(&src, p0, &mut r);
        let ch = Chosen::new(s, max_rows.div_ceil(8)).unwrap();
        let ws = ReadWs::new(s, s, max_rows, true).unwrap();
        let mut keep: Vec<Option<Vec<bool>>> = vec![None; s];
        for l in [20usize, 24] {
            let b = block(&set, &info, l, 512, 2048).unwrap();
            b.ring.upload(0, &vec![0x31u8; b.ring.len()]).unwrap();
            let d = Dump::open(&root, l).unwrap();
            let (h, pre) = (DevBuf::from_slice(&d.file("h_in").unwrap()).unwrap(), DevBuf::from_slice(&d.file("pre_in").unwrap()).unwrap());
            let sl = slice(&h, &pre, None, 0, s, p0);
            unsafe { ws.part_a(&b.layer, b.ring.ptr(), Some(&src.at()), Some(&ch.c), &sl, std::ptr::null_mut()).unwrap() };
            let (mut q, mut qs, mut iw) = (vec![0i8; s * 4096], vec![0f32; s * 128], vec![0f32; s * 32]);
            ws.download(Val::Iq8, &mut q).unwrap();
            ws.download(Val::IqScale, &mut qs).unwrap();
            ws.download(Val::Iw, &mut iw).unwrap();
            let stride = max_rows.div_ceil(128) * 128;
            let mut sc = vec![0f32; s * stride];
            ws.download(Val::Score, &mut sc).unwrap();
            let mut kb = vec![0u8; max_rows * 80];
            src.b[1].download(0, &mut kb).unwrap();
            let keys = unpack(Fmt::Fp4p, &kb);
            let (idx, cnt) = ch.lists().unwrap();
            let mut worst = 0f64;
            let mut restricted = 0;
            for t in 0..s {
                let n = p0 + t + 1;
                let mut row = sc[t * stride..][..n].to_vec();
                if t % 23 == 0 {
                    for g in (0..n).step_by(37) {
                        let (mut want, mut mag) = (0f64, 0f64);
                        for hh in 0..32 {
                            let dt: f64 = (0..128).map(|e| q[(t * 32 + hh) * 128 + e] as f64 * qs[t * 128 + hh * 4 + e / 32] as f64 * keys[g * 128 + e] as f64).sum();
                            want += dt.max(0.0) * iw[t * 32 + hh] as f64;
                            mag += dt.max(0.0) * iw[t * 32 + hh].abs() as f64;
                        }
                        worst = worst.max((want - row[g] as f64).abs() / mag.max(1e-30));
                    }
                }
                if l == 20 {
                    keep[t] = (n.div_ceil(8) > 2048).then(|| ops::candidate_rows(&row, n, 2048, 8));
                } else if let Some(k) = &keep[t] {
                    restricted += 1;
                    row.iter_mut().zip(k).for_each(|(v, &k)| if !k { *v = f32::NEG_INFINITY });
                }
                let want: Vec<i32> = ops::topk_sorted(&row, 512).into_iter().map(|v| v as i32).collect();
                assert_eq!(cnt[t] as usize, want.len(), "block {l} row {t}");
                assert_eq!(idx[t * TOPK..t * TOPK + want.len()], want[..], "block {l} row {t}");
            }
            assert!(worst < 5e-7, "score error {worst:.2e}");
            // without memory for the checks a long conversation has only its candidates scored
            let (used, other) = (ReadWs::new(s, s, max_rows, false).unwrap(), Chosen::with_blocks_of(&ch, max_rows.div_ceil(8)).unwrap());
            let (h, pre) = (DevBuf::from_slice(&d.file("h_in").unwrap()).unwrap(), DevBuf::from_slice(&d.file("pre_in").unwrap()).unwrap());
            let sl = slice(&h, &pre, None, 0, s, p0);
            unsafe { used.part_a(&b.layer, b.ring.ptr(), Some(&src.at()), Some(&other.c), &sl, std::ptr::null_mut()).unwrap() };
            let (idx2, cnt2) = other.lists().unwrap();
            assert_eq!(cnt2, cnt, "block {l}: the same number of rows");
            for t in 0..s {
                let at = t * TOPK..t * TOPK + cnt[t] as usize;
                assert_eq!(idx2[at.clone()], idx[at], "block {l} row {t} from the candidates alone");
            }
            println!("p0 {p0} block {l}: {s} choices exact ({restricted} inside candidate blocks), worst score error {worst:.2e} of the absolute sum");
        }
    }
}

/// An index source without the model: only [`ReadWs::choose`] runs on it.
fn index_only(ratio: usize, cand: Cand, cand_blocks: usize) -> ReadLayer {
    ReadLayer::bare(&ReadCfg {
        eps: 0.0, hc_eps: 0.0, route_scale: 1.0, swiglu_limit: 0.0, hc_iters: 0, ratio, is_source: false, is_index: true, cand,
        topk: TOPK, cand_blocks, cand_block: 8, rows_only: false, share: Share::WHOLE,
    })
}
/// `s` rows from position `p0` on for [`ReadWs::choose`].
fn only_rows(s: usize, p0: usize) -> Slice {
    let nul = std::ptr::null_mut();
    Slice { h: nul, pre: nul, engram: nul, picture: std::ptr::null(), s, p0, at: 0 }
}
/// Queries of an index source as they lie in the workspace: codes (twice the value), a scale for every 32 of them, the weights of the heads.
struct Queries {
    q: Vec<i8>,
    scale: Vec<f32>,
    w: Vec<f32>,
}
impl Queries {
    /// `spread`: how many powers of two the scales are taken from. With 30 of them the float sums over a head have to round.
    fn random(s: usize, spread: u64, r: &mut Rng) -> Queries {
        let mut q: Vec<i8> = (0..s * 4096).map(|_| code(r.next() as u8) as i8).collect();
        let mut scale: Vec<f32> = (0..s * 128).map(|_| 2f32.powi((r.next() % spread) as i32 - spread as i32 / 2)).collect();
        // now and then 32 zeros, which get the smallest scale there is
        for i in (5..s * 128).step_by(97) {
            q[i * 32..(i + 1) * 32].fill(0);
            scale[i] = f32::from_bits(1 << 22);
        }
        Queries { q, scale, w: (0..s * 32).map(|_| r.unit() * 0.02 + 0.005).collect() }
    }
    fn put(&self, ws: &ReadWs) {
        ws.upload(Val::Iq8, &self.q).unwrap();
        ws.upload(Val::IqScale, &self.scale).unwrap();
        ws.upload(Val::Iw, &self.w).unwrap();
    }
    /// The scores of all keys as the kernels have to make them, bit by bit: whole numbers for every 32 values, then f32 in this order.
    fn scores(&self, keys: &[u8]) -> Vec<f32> {
        let n = keys.len() / 80;
        let vals: Vec<i16> = keys.chunks(80).flat_map(|k| k[..64].iter().flat_map(|&b| [code(b), code(b >> 4)])).collect();
        let row = |t: usize, out: &mut [f32]| {
            let q: Vec<i16> = self.q[t * 4096..(t + 1) * 4096].iter().map(|&v| v as i16).collect();
            for (g, o) in out.iter_mut().enumerate() {
                let mut eighth = [0f32; 4];
                for h in 0..32 {
                    let mut d = 0f32;
                    for b in 0..4 {
                        let dot: i32 = q[h * 128 + b * 32..][..32].iter().zip(&vals[g * 128 + b * 32..][..32]).map(|(&a, &b)| a as i32 * b as i32).sum();
                        let ks = 0.5 * f32::from_bits((keys[g * 80 + 64 + b] as u32) << 23);
                        d = (dot as f32).mul_add(self.scale[t * 128 + h * 4 + b] * ks, d);
                    }
                    eighth[h / 8] = d.max(0.0).mul_add(self.w[t * 32 + h], eighth[h / 8]);
                }
                *o = ((eighth[0] + eighth[1]) + eighth[2]) + eighth[3];
            }
        };
        let mut all = vec![0f32; self.w.len() / 32 * n];
        let next = std::sync::Mutex::new(all.chunks_mut(n).enumerate());
        let work = || {
            while let Some((t, out)) = { next.lock().unwrap().next() } {
                row(t, out);
            }
        };
        std::thread::scope(|s| (0..4).for_each(|_| drop(s.spawn(work))));
        all
    }
}
/// Twice the value of an E2M1 code (the low 4 bits).
fn code(c: u8) -> i16 {
    [0, 1, 2, 3, 4, 6, 8, 12][c as usize & 7] * if c & 8 > 0 { -1 } else { 1 }
}
/// `n` random packed keys, `kinds` different ones at most; the scales as in [`Queries::random`].
fn random_keys(n: usize, kinds: usize, spread: u64, r: &mut Rng) -> Vec<u8> {
    let mut keys = vec![0u8; n * 80];
    for g in 0..n {
        if g >= kinds {
            let from = r.next() as usize % kinds * 80;
            keys.copy_within(from..from + 80, g * 80);
            continue;
        }
        let k = &mut keys[g * 80..][..80];
        k[..64].iter_mut().for_each(|b| *b = r.next() as u8);
        k[64..68].iter_mut().for_each(|b| *b = (127 - spread / 2 + r.next() % spread) as u8);
        if g % 41 == 7 {
            k[16..32].fill(0x80); // zeros of both signs
            k[65] = 1;
        }
    }
    keys
}
/// Candidate blocks as the bits of a [`Choice`].
fn block_bits(blocks: &[bool], words: usize) -> Vec<u32> {
    let mut v = vec![0u32; words];
    blocks.iter().enumerate().filter(|b| *b.1).for_each(|(b, _)| v[b / 32] |= 1 << (b % 32));
    v
}

/// Two things that the index kernels build on, without a GPU. The bits of 1.5 * 2^23 plus a sum of 32 products of codes are a float, and one fused
/// operation makes the sum times a scale of it, exactly. And the k largest values lie in the blocks whose largest value reaches the k-th largest of these.
#[test]
fn what_the_index_kernels_build_on() {
    const TOP: f32 = 12582912.0;
    for i in -32 * 144..=32 * 144 {
        let f = f32::from_bits((TOP.to_bits() as i32 + i) as u32);
        for s in [f32::from_bits(1 << 22), 2f32.powi(-126), 2f32.powi(-20), 0.5, 1.0, 2f32.powi(60)] {
            assert_eq!(f.mul_add(s, -TOP * s), i as f32 * s);
        }
    }
    let mut r = Rng(4);
    for (n, k, kinds) in [(9_003, 512, 1 << 30), (9_003, 512, 700), (4_500, 512, 3), (100, 5, 20)] {
        let v: Vec<f32> = (0..n).map(|_| (r.next() % kinds) as f32 - 5.0).collect();
        let best: Vec<f32> = v.chunks(8).map(|b| b.iter().copied().fold(f32::NEG_INFINITY, f32::max)).collect();
        let mut order = best.clone();
        order.sort_by(|a, b| b.total_cmp(a));
        let near: Vec<f32> = v.iter().enumerate().map(|(i, &v)| if best[i / 8] >= order[k - 1] { v } else { f32::NEG_INFINITY }).collect();
        assert_eq!(ops::topk_sorted(&near, k), ops::topk_sorted(&v, k));
    }
}

/// Scores and choices of index sources for random queries and keys, bit by bit against the same sums on the CPU and ds-ref's choices, with memory for
/// the checks and as the engine runs it: one row and many, numbers of keys that are no multiple of anything, equal keys, candidate blocks.
#[test]
fn scores_and_choices_are_exact() {
    let mut r = Rng(2024);
    let (none, all) = (Cand::None, usize::MAX);
    // rows, keys that the last row sees, ratio, different keys, powers of two of the scales, role, candidate blocks
    for (s, n, ratio, kinds, spread, role, cand_blocks) in [
        (1, 521, 2, all, 4, none, 2048),
        (40, 530, 1, all, 4, none, 2048), // the first rows take every key
        (5, 777, 1, all, 30, none, 2048),
        (33, 4_099, 2, all, 4, none, 2048),
        (70, 12_345, 2, all, 30, none, 2048),
        (19, 40_961, 1, all, 4, none, 2048),
        (12, 9_001, 2, 1, 4, none, 2048),             // a row's scores are all equal
        (12, 9_001, 2, 40, 4, none, 2048),            // so many are equal that nearly every block counts
        (12, 20_011, 2, 3_000, 4, none, 2048),        // some are, at the cut too
        (70, 830, 1, all, 4, Cand::Make, 100),        // the first rows have no more than 100 blocks
        (21, 5_003, 2, 1_500, 30, Cand::Make, 100),
        (21, 1_401, 1, all, 4, Cand::Use, 100),
        (70, 5_003, 1, 1_500, 30, Cand::Use, 100),    // so long that only the candidates are scored
    ] {
        let (p0, keys, q) = (n * ratio - s, random_keys(n, kinds, spread, &mut r), Queries::random(s, spread, &mut r));
        let seen = |t: usize| (p0 + t + 1) / ratio;
        let scores = q.scores(&keys);
        let row = |t: usize| &scores[t * n..][..seen(t)];
        // of rows with more than `cand_blocks` blocks: the candidates, which their scores make or another index source has made
        let blocks: Vec<Option<Vec<bool>>> = (0..s)
            .map(|t| {
                let (nb, mut left) = (seen(t).div_ceil(8), cand_blocks);
                let mut given = |_| {
                    let on = left > 0 && r.next() % 8 == 0;
                    left -= on as usize;
                    on
                };
                (nb > cand_blocks).then(|| match role {
                    Cand::Make => ops::candidate_rows(row(t), seen(t), cand_blocks, 8).chunks(8).map(|c| c[0]).collect(),
                    _ => (0..nb).map(&mut given).collect(),
                })
            })
            .collect();
        let choices: Vec<Vec<i32>> = (0..s)
            .map(|t| {
                let mut v = row(t).to_vec();
                if let (Cand::Use, Some(b)) = (role, &blocks[t]) {
                    v.iter_mut().enumerate().filter(|(g, _)| !b[g / 8]).for_each(|(_, v)| *v = f32::NEG_INFINITY);
                }
                ops::topk_sorted(&v, TOPK).into_iter().map(|g| g as i32).collect()
            })
            .collect();
        let src = Src::new(n).unwrap();
        src.b[1].upload(0, &keys).unwrap();
        let (words, bits_at) = (n.div_ceil(8).div_ceil(32), s * (TOPK + 1) * 4);
        for keep in [true, false] {
            let what = format!("{s} rows, {n} keys, ratio {ratio}, {role:?}, memory for checks: {keep}");
            let (ws, ch) = (ReadWs::new(s, s, n, keep).unwrap(), Chosen::new(s, n.div_ceil(8)).unwrap());
            q.put(&ws);
            ch.set(&vec![-7; s * TOPK], &vec![-7; s]).unwrap();
            if role == Cand::Use {
                let bits: Vec<u32> = blocks.iter().flat_map(|b| block_bits(b.as_deref().unwrap_or_default(), words)).collect();
                ch.mem.upload(bits_at, &bits).unwrap();
            }
            // SAFETY: all buffers hold s rows and n keys, and the downloads wait for the work.
            unsafe { ws.choose(&index_only(ratio, role, cand_blocks), &src.at(), &ch.c, &only_rows(s, p0), std::ptr::null_mut()).unwrap() };
            if keep {
                let (stride, first) = (n.next_multiple_of(128), (0..s).find(|&t| seen(t) > TOPK).unwrap());
                let mut got = vec![0f32; s * stride];
                ws.download(Val::Score, &mut got).unwrap();
                for t in first..s {
                    if let Some((g, (a, b))) = got[(t - first) * stride..].iter().zip(row(t)).enumerate().find(|(_, (a, b))| a.to_bits() != b.to_bits()) {
                        panic!("{what}: row {t}, key {g}: {a} instead of {b}");
                    }
                }
            }
            let (idx, cnt) = ch.lists().unwrap();
            for t in 0..s {
                assert_eq!(idx[t * TOPK..][..cnt[t] as usize], choices[t][..], "{what}: the choice of row {t}");
            }
            if role == Cand::Make {
                let mut bits = vec![0u32; s * words];
                ch.mem.download(bits_at, &mut bits).unwrap();
                for (t, b) in blocks.iter().enumerate().filter_map(|(t, b)| Some((t, b.as_ref()?))) {
                    let w = b.len().div_ceil(32);
                    assert_eq!(bits[t * words..][..w], block_bits(b, w), "{what}: the candidate blocks of row {t}");
                }
            }
        }
    }
}

/// The kernels for scores and choices of an index source alone, on random keys: DSRS_READ_S rows, DSRS_READ_N compressed rows (lists). In the engine a
/// slice of 4,096 rows takes 32 of them at a time with 500,000 compressed rows, as here.
#[test]
#[ignore = "a measurement"]
fn scores_and_choices_timing() {
    let list = |env: &str, d: &str| -> Vec<usize> { std::env::var(env).unwrap_or(d.into()).split(',').map(|x| x.parse().unwrap()).collect() };
    let mut r = Rng(9);
    for n in list("DSRS_READ_N", "12000,100000,500000") {
        let src = Src::new(n).unwrap();
        src.b[1].upload(0, &random_keys(n, n, 4, &mut r)).unwrap();
        for s in list("DSRS_READ_S", "32,64,128") {
            let (ws, ch, l) = (ReadWs::new(s, s, n, false).unwrap(), Chosen::new(s, n.div_ceil(8)).unwrap(), index_only(2, Cand::None, 2048));
            Queries::random(s, 4, &mut r).put(&ws);
            const TIMES: usize = 50;
            let run = |times: usize| -> f64 {
                sync().unwrap();
                let t0 = std::time::Instant::now();
                // SAFETY: all buffers hold s rows and n keys, and live until the work is done.
                (0..times).for_each(|_| unsafe { ws.choose(&l, &src.at(), &ch.c, &only_rows(s, 2 * n - s), std::ptr::null_mut()).unwrap() });
                sync().unwrap();
                t0.elapsed().as_secs_f64() * 1e3 / times as f64
            };
            run(5);
            let both = run(TIMES);
            ws.profile(true);
            run(TIMES);
            let (t, us, rate) = (ws.times(), both * 1e3 / s as f64, (n * s) as f64 / both / 1e6);
            let [scores, choice] = [t[10], t[11]].map(|t| t / TIMES as f64);
            println!("{n:>7} keys, {s:>4} rows: {both:.4} ms, {us:.2} us a row, {rate:.1}e9 scores a second; with a wait after each {scores:.4} + {choice:.4}");
        }
    }
}

#[test]
fn product_kernel_matches_f64_and_does_not_depend_on_the_cut() {
    let mut r = Rng(5);
    for (rows, k, t, ldx) in [(24usize, 20480usize, 3usize, 20480usize), (1024, 4096, 130, 32768), (512, 5120, 257, 5120), (129, 64, 1, 64)] {
        let w: Vec<f32> = (0..rows * k).map(|_| r.unit() * 0.03).collect();
        let x: Vec<f32> = (0..(t - 1) * ldx + k).map(|_| r.unit()).collect();
        let (dw, dx, ldc) = (DevBuf::from_slice(&w).unwrap(), DevBuf::from_slice(&x).unwrap(), rows + 7);
        let run = |cuts: &[usize]| -> Vec<f32> {
            let c = DevBuf::from_slice(&vec![-7f32; t * ldc]).unwrap();
            let mut t0 = 0;
            for &n in cuts {
                unsafe { gemm(dw.ptr() as *const f32, rows, k, dx.at(t0 * ldx * 4) as *const f32, ldx, n, c.at(t0 * ldc * 4) as *mut f32, ldc).unwrap() };
                t0 += n;
            }
            let mut o = vec![0f32; t * ldc];
            c.download(0, &mut o).unwrap();
            o
        };
        let o = run(&[t]);
        let mut worst = 0f64;
        for tt in [0, t / 2, t - 1] {
            for rr in (0..rows).step_by(1 + rows / 40) {
                let (mut s, mut m) = (0f64, 0f64);
                for i in 0..k {
                    let p = w[rr * k + i] as f64 * x[tt * ldx + i] as f64;
                    s += p;
                    m += p * p;
                }
                worst = worst.max((s - o[tt * ldc + rr] as f64).abs() / m.sqrt());
            }
            assert!(o[tt * ldc + rows..(tt + 1) * ldc].iter().all(|&v| v == -7.0), "wrote outside its rows");
        }
        // rounding of a random-sign sum: up to 1,024 terms in order (root of 1,024, plus a margin), then the sums of the pieces
        let limit = 6e-8 * (40.0 + 2.0 * (k as f64 / 1024.0).sqrt());
        println!("{rows} x {k}, {t} rows: worst error {worst:.2e} of the root of the summed squares (limit {limit:.1e})");
        assert!(worst < limit);
        if t > 1 {
            assert!(run(&[1, t - 1]).iter().zip(&o).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}

/// First figures: milliseconds per slice, 3 runs after one warm-up, wall time around a sync. DSRS_READ_S / DSRS_READ_P0: lists.
#[test]
#[ignore = "needs the model and the dumps (see the head of this file)"]
fn timing() {
    let set = open_model().unwrap();
    let info = Info::read(&set).unwrap();
    let list = |env: &str, d: &str| -> Vec<usize> { std::env::var(env).unwrap_or(d.into()).split(',').map(|x| x.parse().unwrap()).collect() };
    let root = dir("DSRS_DUMP_LONG", "comp/long");
    let mut r = Rng(9);
    // product kernel alone
    {
        let (rows, k, t) = (5120, 8192, 2048);
        let (w, x, c) = (DevBuf::new(rows * k * 4).unwrap(), DevBuf::new(t * k * 4).unwrap(), DevBuf::new(t * rows * 4).unwrap());
        w.upload(0, &(0..rows * k).map(|_| r.unit()).collect::<Vec<f32>>()).unwrap();
        x.upload(0, &(0..t * k).map(|_| r.unit()).collect::<Vec<f32>>()).unwrap();
        for _ in 0..3 {
            let t0 = std::time::Instant::now();
            for _ in 0..5 {
                unsafe { gemm(w.ptr() as *const f32, rows, k, x.ptr() as *const f32, k, t, c.ptr() as *mut f32, rows).unwrap() };
            }
            sync().unwrap();
            let s = t0.elapsed().as_secs_f64() / 5.0;
            println!("product {rows} x {k} x {t}: {:.3} ms, {:.1} TFLOP/s", s * 1e3, 2.0 * (rows * k * t) as f64 / s / 1e12);
        }
    }
    for l in list("DSRS_READ_L", "3,2,20,14") {
        let b = block(&set, &info, l, 512, 2048).unwrap();
        b.ring.upload(0, &(0..b.ring.len()).map(|i| if i % 528 < 512 { (r.next() & 0xbf) as u8 } else { 119 }).collect::<Vec<u8>>()).unwrap();
        let d = Dump::open(&root, l).unwrap();
        let (hs, ps) = (d.file("h_in").unwrap(), d.file("pre_in").unwrap());
        for p0 in list("DSRS_READ_P0", "0,100000") {
            for s in list("DSRS_READ_S", "512,2048") {
                let ratio = info.ratio[l];
                let max_rows = (p0 + s) / ratio;
                let src = Src::new(max_rows).unwrap();
                fill_source(&src, max_rows, &mut r);
                let ch = Chosen::new(s, max_rows.div_ceil(8)).unwrap();
                // a choice for the blocks that only read one: spread over the whole conversation
                let (mut idx, mut cnt) = (vec![0i32; s * TOPK], vec![0i32; s]);
                for t in 0..s {
                    let n = (p0 + t + 1) / ratio;
                    let k = n.min(TOPK);
                    cnt[t] = k as i32;
                    for i in 0..k {
                        idx[t * TOPK + i] = (i * n / k) as i32;
                    }
                }
                ch.set(&idx, &cnt).unwrap();
                let ws = ReadWs::new(s, s, max_rows, false).unwrap();
                let h = DevBuf::new(s * H * 4).unwrap();
                let pre = DevBuf::new(s * 16).unwrap();
                let eng = b.layer.has_engram().then(|| DevBuf::from_slice(&(0..s * 24 * ENGRAM_ROW).map(|i| if i % 18 == 1 { 0x20 } else { r.next() as u8 }).collect::<Vec<u8>>()).unwrap());
                let sl = slice(&h, &pre, eng.as_ref(), 0, s, p0);
                let mut ms = Vec::new();
                for i in 0..5 {
                    for t in 0..s {
                        let q = t % d.n;
                        h.upload(t * H * 4, &hs[q * H..(q + 1) * H]).unwrap();
                        pre.upload(t * 16, &ps[q * 4..(q + 1) * 4]).unwrap();
                    }
                    ws.profile(i == 4);
                    sync().unwrap();
                    let t0 = std::time::Instant::now();
                    unsafe {
                        ws.part_a(&b.layer, b.ring.ptr(), Some(&src.at()), Some(&ch.c), &sl, std::ptr::null_mut()).unwrap();
                        ws.part_b(&b.layer, &sl, std::ptr::null_mut()).unwrap();
                    }
                    sync().unwrap();
                    ms.push(t0.elapsed().as_secs_f64() * 1e3);
                }
                let mut three = ms[1..4].to_vec();
                three.sort_by(f64::total_cmp);
                let mid = three[1];
                let parts: Vec<String> = STAGES.iter().zip(ws.times()).filter(|x| x.1 > 0.005).map(|(n, t)| format!("{n} {t:.2}")).collect();
                println!("block {l} p0 {p0} S {s}: {:.2} {:.2} {:.2} ms per slice, {:.4} ms per row (median); workspace {:.0} MiB; stages: {}", ms[1], ms[2], ms[3], mid / s as f64, ws.bytes() as f64 / 1048576.0, parts.join(", "));
            }
        }
    }
}
