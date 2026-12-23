//! The GPU picture encoder (`ds_cuda::vision`) against the CPU reference (`ds-vision`) without its BF16 roundings (`Variant::fine`): how far
//! the rows are from it, beside how far the reference with its roundings is.
//!
//! `small_tower_matches_cpu` uses made-up weights and needs no model. The `real_*` tests need the mmproj GGUF (env DSRS_MMPROJ, default the
//! 1214 set), and in runs/ (env DSRS_RUNS) the three pictures (runs/vision) and the CPU's rows (runs/vision-gpu, made once by
//! `cpu_reference_rows`, which does not touch the card and takes a long time: env DSRS_THREADS, DSRS_LARGEST=1 for the largest one too). Run:
//!   cargo test -p ds-cuda --release --offline --test vision -- --ignored cpu_reference_rows --nocapture
//!   gpulock.sh cargo test -p ds-cuda --release --offline --test vision -- --ignored real_ --nocapture

use ds_cuda::vision::{VisionCfg, VisionGpu, VisionWeights};
use ds_gguf::GgufSet;
use ds_quant::{decode_to_vec, QuantFormat};
use ds_vision::{to_bf16, unbf16, Tower, Variant};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

const FINE: Variant = Variant { fine: true, swap_axes: false, no_newline: false, silu_aligner: false, tanh_gelu: false };
const SAVED: [&str; 3] = ["shapes", "word", "chart"];
/// The smallest picture the Strata server sends (546 x 546) and one of exactly 1,024 tokens (14 rows of 72).
const SMALLEST: (usize, usize) = (546, 546);
const LARGEST: (usize, usize) = (3024, 588);

/// One GPU test at a time: they time the card and read its free memory.
fn gpu() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// Uniform in [-1, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// A made-up picture: a gradient, 40 coloured rectangles, a little noise.
fn picture(w: usize, h: usize) -> Vec<u8> {
    let mut r = Rng(((w as u64) << 32 | h as u64) | 1);
    let mut rgb = vec![0u8; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let at = (y * w + x) * 3;
            rgb[at..at + 3].copy_from_slice(&[(x * 255 / w) as u8, (y * 255 / h) as u8, 128]);
        }
    }
    for _ in 0..40 {
        let (x0, y0) = (r.below(w), r.below(h));
        let (x1, y1) = ((x0 + 1 + r.below(w / 3 + 1)).min(w), (y0 + 1 + r.below(h / 3 + 1)).min(h));
        let c = [r.below(256) as u8, r.below(256) as u8, r.below(256) as u8];
        for y in y0..y1 {
            for x in x0..x1 {
                rgb[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&c);
            }
        }
    }
    for v in &mut rgb {
        *v = v.saturating_add(r.below(9) as u8).saturating_sub(4);
    }
    rgb
}

/// Five sizes (multiples of 14, at most 1,024 tokens) from a fixed seed.
fn random_sizes() -> Vec<(usize, usize)> {
    let mut r = Rng(0x5eed_2026_1222);
    let mut v = Vec::new();
    while v.len() < 5 {
        let (gw, gh) = (1 + r.below(110), 1 + r.below(110));
        if (gh + 2) / 3 * ((gw + 2) / 3 + 1) + 2 <= 1024 {
            v.push((gw * 14, gh * 14));
        }
    }
    v
}

/// rms (a - b) / rms b
fn far(a: &[u16], b: &[u16]) -> f64 {
    assert_eq!(a.len(), b.len(), "row counts differ");
    let (fa, fb) = (unbf16(a), unbf16(b));
    assert!(fa.iter().all(|x| x.is_finite()), "a value is not finite");
    let sum = |f: &dyn Fn(f64, f64) -> f64| fa.iter().zip(&fb).map(|(&x, &y)| f(x as f64, y as f64)).sum::<f64>();
    (sum(&|x, y| (x - y) * (x - y)) / sum(&|_, y| y * y)).sqrt()
}

// ---- made-up weights ----

/// Values of a tensor of the made-up tower: seeded by its name, scaled so that the activations stay near 1.
fn fake(cfg: &VisionCfg, name: &str) -> Vec<f32> {
    let (d, i, p, m, out) = (cfg.dim, cfg.inter, cfg.patch, cfg.merge, cfg.out);
    let ends = |s: &str| name.ends_with(s);
    let (n, k) = match () {
        _ if name == "v.patch_embd.weight" => (d * 3 * p * p, 3 * p * p),
        _ if name == "mm.1.weight" => (out * d * m * m, d * m * m),
        _ if name == "mm.2.weight" => (out * out, out),
        _ if ends("attn_qkv.weight") => (3 * d * d, d),
        _ if ends("attn_out.weight") => (d * d, d),
        _ if ends("ffn_gate.weight") || ends("ffn_up.weight") => (i * d, d),
        _ if ends("ffn_down.weight") => (d * i, i),
        _ if ends("attn_qkv.bias") => (3 * d, 0),
        _ if name == "mm.1.bias" || name == "mm.2.bias" || name.contains("token_embd") || ends("image_newline") => (out, 0),
        _ => (d, 0),
    };
    let mut r = Rng(name.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3)));
    let scale = if ends("ln1.weight") || ends("ln2.weight") || ends("post_ln.weight") {
        return (0..n).map(|_| 1.0 + 0.2 * r.unit()).collect();
    } else if k == 0 {
        0.2
    } else {
        1.5 / (k as f32).sqrt()
    };
    (0..n).map(|_| scale * r.unit()).collect()
}

#[test]
fn small_tower_matches_cpu() {
    let _g = gpu();
    let cfg = VisionCfg { layers: 2, dim: 128, heads: 8, inter: 160, patch: 4, merge: 3, out: 24, theta: 10000.0, eps: 1e-6 };
    let cpu_cfg = ds_vision::Config {
        layers: cfg.layers,
        dim: cfg.dim,
        heads: cfg.heads,
        inter: cfg.inter,
        patch: cfg.patch,
        merge: cfg.merge,
        out: cfg.out,
        theta: cfg.theta,
        eps: cfg.eps,
    };
    let cpu = Tower::from_tensors(cpu_cfg, &mut |n| Ok(fake(&cfg, n))).unwrap();
    let weights = || VisionWeights::from_tensors(cfg, &mut |n| Ok(fake(&cfg, n))).unwrap();
    let mut enc = VisionGpu::new(weights());
    // one patch, an odd patch count with part cells, more patches than one pass of rows and of attention scores
    for (gw, gh) in [(1, 1), (5, 7), (61, 47), (110, 78), (7, 5)] {
        let (w, h) = (gw * cfg.patch, gh * cfg.patch);
        let rgb = picture(w, h);
        let want = to_bf16(&cpu.encode(&rgb, w, h, 8, FINE).unwrap());
        let old = far(&to_bf16(&cpu.encode(&rgb, w, h, 8, Variant::default()).unwrap()), &want);
        let got = enc.encode(&rgb, w, h).unwrap();
        let new = far(&got, &want);
        println!("{gw} x {gh} patches: {} tokens, {new:.2e} from the exact rows, with BF16 between the steps {old:.2e}", got.len() / cfg.out);
        assert!(new < 1.5e-3, "{gw} x {gh}: {new:.2e}");
        // block by block, and once more from host memory
        enc.free();
        assert_eq!(enc.held_bytes(), 0);
        enc.begin(&rgb, w, h).unwrap();
        assert!(enc.step(Duration::ZERO).unwrap().is_none(), "there are two blocks");
        assert_eq!(enc.step(Duration::ZERO).unwrap().unwrap(), got, "{gw} x {gh}: a repeat differs");
        assert!(enc.step(Duration::ZERO).is_err(), "nothing is being encoded");
    }
    assert!(enc.encode(&picture(10, 8), 10, 8).is_err(), "a side that is no multiple of the patch");
    assert!(enc.encode(&[0; 5], 4, 4).is_err(), "too few bytes");
    let big = 4 * 3 * 40;
    assert!(enc.encode(&picture(big, big), big, big).is_err(), "more than 1,024 tokens");
}

// ---- the model's weights ----

fn mmproj() -> PathBuf {
    std::env::var_os("DSRS_MMPROJ").map(PathBuf::from).unwrap_or_else(|| panic!("set DSRS_MMPROJ to the mmproj file"))
}

fn runs(sub: &str) -> PathBuf {
    std::env::var_os("DSRS_RUNS").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs"), PathBuf::from).join(sub)
}

fn weights() -> VisionWeights {
    let set = GgufSet::open_paths(&[mmproj()]).unwrap();
    let md = set.metadata();
    let u = |k: &str| md.get_uint(k).unwrap() as usize;
    let cfg = VisionCfg {
        layers: u("clip.vision.block_count"),
        dim: u("clip.vision.embedding_length"),
        heads: u("clip.vision.attention.head_count"),
        inter: u("clip.vision.feed_forward_length"),
        patch: u("clip.vision.patch_size"),
        merge: u("clip.vision.projector.scale_factor"),
        out: u("clip.vision.projection_dim"),
        theta: 10000.0,
        eps: md.get_float("clip.vision.attention.layer_norm_epsilon").unwrap() as f32,
    };
    VisionWeights::from_tensors(cfg, &mut |name| {
        let t = set.require_tensor(name).map_err(|e| e.to_string())?;
        let fmt = QuantFormat::from_ggml_type(t.ty.id()).map_err(|e| e.to_string())?;
        decode_to_vec(fmt, &set.read_tensor(t).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
    })
    .unwrap()
}

fn read_rows(path: &Path) -> Vec<u16> {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

/// A saved picture (PPM P6, 255).
fn saved(name: &str) -> (Vec<u8>, usize, usize) {
    let p = runs("vision").join(format!("{name}.ppm"));
    let b = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    let mut lines = b.splitn(4, |&c| c == b'\n');
    assert_eq!(lines.next().unwrap(), b"P6");
    let size: Vec<usize> = std::str::from_utf8(lines.next().unwrap()).unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect();
    assert_eq!(lines.next().unwrap(), b"255");
    (lines.next().unwrap().to_vec(), size[0], size[1])
}

/// The pictures of the real tests: name, pixels, width, height.
fn cases() -> Vec<(String, Vec<u8>, usize, usize)> {
    let mut v: Vec<_> = SAVED.iter().map(|n| (n.to_string(), saved(n))).map(|(n, (rgb, w, h))| (n, rgb, w, h)).collect();
    let made = random_sizes().into_iter().filter(|(w, h)| w * h < 1_000_000).chain(std::env::var_os("DSRS_LARGEST").map(|_| LARGEST));
    v.extend(made.map(|(w, h)| ("made up".into(), picture(w, h), w, h)));
    v
}

/// The CPU's rows of a case; `fine`: without the roundings.
fn cpu_file(name: &str, w: usize, h: usize, fine: bool) -> PathBuf {
    let what = if name == "made up" { "cpu" } else { name };
    runs("vision-gpu").join(format!("{what}-{w}x{h}.{}.bf16", if fine { "fine" } else { "span" }))
}

/// Not a check: makes the CPU rows the GPU is compared with. No GPU.
#[test]
#[ignore = "slow CPU run that writes runs/vision-gpu; run by name before the real_ tests"]
fn cpu_reference_rows() {
    let threads = std::env::var("DSRS_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    std::fs::create_dir_all(runs("vision-gpu")).unwrap();
    let tower = Tower::load(&mmproj()).unwrap();
    for (name, rgb, w, h) in cases() {
        for fine in [true, false] {
            let file = cpu_file(&name, w, h, fine);
            if file.exists() {
                println!("{}: already there", file.display());
                continue;
            }
            let t = Instant::now();
            let rows = tower.encode(&rgb, w, h, threads, if fine { FINE } else { Variant::default() }).unwrap();
            let bytes: Vec<u8> = to_bf16(&rows).iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(&file, bytes).unwrap();
            println!("{}: {} tokens, {:.0} s on {threads} threads", file.display(), rows.len() / tower.cfg.out, t.elapsed().as_secs_f64());
        }
    }
}

#[test]
#[ignore = "needs the mmproj, runs/vision and runs/vision-gpu (cpu_reference_rows)"]
fn real_rows_are_nearer_than_the_references() {
    let _g = gpu();
    let mut enc = VisionGpu::new(weights());
    for (name, rgb, w, h) in cases() {
        let exact = read_rows(&cpu_file(&name, w, h, true));
        let old = far(&read_rows(&cpu_file(&name, w, h, false)), &exact);
        let got = enc.encode(&rgb, w, h).unwrap();
        let new = far(&got, &exact);
        println!("{name} {w} x {h}: {} tokens, {new:.2e} from the exact rows, with BF16 between the steps {old:.2e}", got.len() / 5120);
        assert!(new < 0.5 * old, "{name} {w} x {h}: {new:.2e}, the reference {old:.2e}");
    }
}

#[test]
#[ignore = "needs the mmproj and runs/vision"]
fn real_repeats_are_identical() {
    let _g = gpu();
    let mut enc = VisionGpu::new(weights());
    for (rgb, w, h) in [saved("shapes"), (picture(LARGEST.0, LARGEST.1), LARGEST.0, LARGEST.1)] {
        let first = enc.encode(&rgb, w, h).unwrap();
        let bad = (1..20).filter(|_| enc.encode(&rgb, w, h).unwrap() != first).count();
        println!("{w} x {h}: {bad} of 19 repeats differ from the first run");
        assert_eq!(bad, 0);
    }
}

#[test]
#[ignore = "needs the mmproj; prints times and VRAM"]
fn real_time_and_vram() {
    let _g = gpu();
    let used = || ds_cuda::device_info(0).map(|d| d.total_mib - d.free_mib).unwrap() as i64;
    let mut enc = VisionGpu::new(weights());
    let before = used();
    for (w, h) in [SMALLEST, (1148, 1218), LARGEST] {
        let rgb = picture(w, h);
        let mut ms = |keep: bool| {
            let mut v: Vec<f64> = (0..5)
                .map(|_| {
                    if !keep {
                        enc.free();
                    }
                    let t = Instant::now();
                    enc.encode(&rgb, w, h).unwrap();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            v.sort_by(f64::total_cmp);
            v[2]
        };
        let (alone, next) = (ms(false), ms(true));
        let mut longest = Duration::ZERO;
        enc.begin(&rgb, w, h).unwrap();
        loop {
            let t = Instant::now();
            let r = enc.step(Duration::ZERO).unwrap();
            longest = longest.max(t.elapsed());
            if r.is_some() {
                break;
            }
        }
        println!(
            "{w} x {h}: median of 5 {alone:.1} ms, {next:.1} ms with the weights there; longest step {:.1} ms; {:.0} MB held, {} MiB of the card",
            longest.as_secs_f64() * 1e3,
            enc.held_bytes() as f64 / 1e6,
            used() - before
        );
    }
}
