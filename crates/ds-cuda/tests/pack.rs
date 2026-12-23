//! Packed KV rows: GPU and CPU pack / unpack against ds-ref's roundings, bit for bit (RTX 5090), and the ring helper.
//! The attention-shaped read benchmark is `bench_attn_report` (ignored by default).

use ds_cuda::pack::*;
use ds_cuda::DevBuf;
use ds_ref::ops::{fp4_round_e4m3, fp4_round_pow2, fp8_round};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn sign(&mut self) -> f32 {
        if self.next() & 1 == 0 {
            1.0
        } else {
            -1.0
        }
    }
    fn finite(&mut self) -> f32 {
        loop {
            let v = f32::from_bits(self.next() as u32);
            if v.is_finite() {
                return v;
            }
        }
    }
}

const KINDS: [&str; 6] = ["random", "real-looking", "zeros", "denormals", "huge", "midpoints"];
const ROWS_PER_KIND: usize = 40_000; // 240,000 rows per format

fn group_of(fmt: Fmt) -> usize {
    if fmt == Fmt::Fp4 {
        16
    } else {
        32
    }
}

fn ulp_step(v: f32, k: i64) -> f32 {
    // k ulps away from zero (k < 0: towards zero)
    if v == 0.0 {
        return v;
    }
    let r = f32::from_bits((v.to_bits() as i64 + k) as u32);
    if r.is_finite() {
        r
    } else {
        v
    }
}

fn e4m3_grid() -> Vec<f32> {
    let mut g: Vec<f32> = (0..=448 * 512).map(|i| ds_ref::ops::e4m3_round(i as f32 / 512.0)).collect();
    g.dedup();
    assert_eq!(g.len(), 127);
    g
}

/// One group: an anchor fixes the group's scale s, the other values are rounding midpoints times s and their
/// neighbours. Returns how many values were placed exactly on a midpoint.
fn midpoint_group(fmt: Fmt, r: &mut Rng, x: &mut [f32], grid: &[f32]) -> usize {
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let (s, top) = match fmt {
        Fmt::Fp8 => {
            // every 8th group: around the amax floor (1e-4) or the largest scales
            let e = match r.below(16) {
                0 => -22,
                1 => 119,
                _ => r.below(40) as i32 - 20,
            };
            (2f32.powi(e), 448.0f32)
        }
        Fmt::Fp4 => {
            // an E4M3 scale; sometimes the anchor sits on a midpoint between two scales
            let i = 8 + r.below(119) as usize;
            let s = if r.below(4) == 0 && i + 1 < grid.len() { (grid[i] + grid[i + 1]) * 0.5 } else { grid[i] };
            (s, 6.0)
        }
        Fmt::Fp4p => {
            let e = match r.below(16) {
                0 => -126,
                1 => 125,
                _ => r.below(60) as i32 - 30,
            };
            (2f32.powi(e), 6.0)
        }
    };
    let mut hits = 0;
    for v in x.iter_mut() {
        let mid = if fmt == Fmt::Fp8 {
            let i = r.below(126) as usize;
            (grid[i] + grid[i + 1]) * 0.5
        } else {
            let i = r.below(7) as usize;
            (E2M1[i] + E2M1[i + 1]) * 0.5
        };
        let k = r.below(3) as i64 - 1;
        let m = ulp_step(mid * s, k) * r.sign();
        if k == 0 {
            hits += 1;
        }
        *v = if m.is_finite() { m } else { 0.0 };
    }
    // the anchor: the group's amax, at the scale boundary or one or two ulps beside it
    let a = ulp_step(top * s, r.below(5) as i64 - 2);
    let at = r.below(x.len() as u64) as usize;
    x[at] = if a.is_finite() { a } else { f32::MAX } * r.sign();
    hits
}

fn make_row(kind: usize, fmt: Fmt, r: &mut Rng, x: &mut [f32], grid: &[f32]) -> usize {
    let g = group_of(fmt);
    match kind {
        0 => {
            for c in x.chunks_mut(g) {
                let s = 2f32.powi(r.below(40) as i32 - 20);
                for v in c {
                    *v = (r.unit() * 2.0 - 1.0) * s;
                }
            }
        }
        1 => {
            // an RMS-normed row: roughly Gaussian around 1, a few outliers
            for v in x.iter_mut() {
                let gauss: f32 = (0..6).map(|_| r.unit()).sum::<f32>() - 3.0;
                *v = gauss * 1.4 * if r.below(200) == 0 { 12.0 } else { 1.0 };
            }
        }
        2 => {
            let mode = r.below(3);
            for v in x.iter_mut() {
                *v = match mode {
                    0 => 0.0,
                    1 => 0.0 * r.sign(),
                    _ if r.below(8) == 0 => (r.unit() * 2.0 - 1.0) * 1e-3,
                    _ => 0.0 * r.sign(),
                };
            }
        }
        3 => {
            let mixed = r.below(2) == 0;
            for v in x.iter_mut() {
                *v = f32::from_bits((r.next() as u32) & 0x807f_ffff);
                if mixed && r.below(16) == 0 {
                    *v = f32::MIN_POSITIVE * (1.0 + r.unit() * 1000.0) * r.sign();
                }
            }
        }
        4 => {
            let mode = r.below(3);
            for v in x.iter_mut() {
                *v = match mode {
                    0 => f32::MAX * (0.5 + 0.5 * r.unit()) * r.sign(),
                    1 => r.finite(),
                    _ if r.below(32) == 0 => f32::MAX * r.sign(),
                    _ => (r.unit() * 2.0 - 1.0) * 1e4,
                };
            }
        }
        _ => return x.chunks_mut(g).map(|c| midpoint_group(fmt, r, c, grid)).sum(),
    }
    0
}

fn ref_round(fmt: Fmt, x: &mut [f32]) {
    match fmt {
        Fmt::Fp8 => fp8_round(x),
        Fmt::Fp4 => fp4_round_e4m3(x),
        Fmt::Fp4p => fp4_round_pow2(x),
    }
}

fn first_diff(a: &[f32], b: &[f32]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits())
}

fn check_format(fmt: Fmt) {
    let (d, rb) = (fmt.values(), fmt.row_bytes());
    assert_eq!(device_row_shape(fmt), (d, rb));
    let grid = e4m3_grid();
    const CHUNK: usize = 8_000;
    let raw_dev = DevBuf::new(CHUNK * d * 4).unwrap();
    let packed_dev = DevBuf::new(CHUNK * rb).unwrap();
    let back_dev = DevBuf::new(CHUNK * d * 4).unwrap();
    let (mut rows, mut mids) = (0usize, 0usize);
    for (kind, name) in KINDS.iter().enumerate() {
        for c in 0..ROWS_PER_KIND / CHUNK {
            let mut r = Rng(0x9e37_79b9_7f4a_7c15 ^ ((fmt as u64) << 40) ^ ((kind as u64) << 20) ^ (c as u64 + 1));
            let mut raw = vec![0.0f32; CHUNK * d];
            for row in raw.chunks_mut(d) {
                mids += make_row(kind, fmt, &mut r, row, &grid);
            }
            let mut want = raw.clone();
            let mut cpu = vec![0u8; CHUNK * rb];
            let mut cpu_back = vec![0.0f32; CHUNK * d];
            let per = CHUNK / 8;
            std::thread::scope(|s| {
                for (((w, p), u), x) in want.chunks_mut(per * d).zip(cpu.chunks_mut(per * rb)).zip(cpu_back.chunks_mut(per * d)).zip(raw.chunks(per * d)) {
                    s.spawn(move || {
                        for (((w, p), u), x) in w.chunks_mut(d).zip(p.chunks_mut(rb)).zip(u.chunks_mut(d)).zip(x.chunks(d)) {
                            ref_round(fmt, w);
                            pack_row(fmt, x, p);
                            unpack_row(fmt, p, u);
                        }
                    });
                }
            });
            if let Some(i) = first_diff(&cpu_back, &want) {
                panic!("{fmt:?} {name}: CPU row {} value {}: raw {:e} got {:e} want {:e}", i / d, i % d, raw[i], cpu_back[i], want[i]);
            }
            raw_dev.upload(0, &raw).unwrap();
            packed_dev.upload(0, &vec![0xAAu8; CHUNK * rb]).unwrap();
            unsafe { pack_device(fmt, raw_dev.ptr() as *const f32, CHUNK, packed_dev.ptr() as *mut u8) }.unwrap();
            let mut gpu = vec![0u8; CHUNK * rb];
            packed_dev.download(0, &mut gpu).unwrap();
            if let Some(i) = gpu.iter().zip(&cpu).position(|(a, b)| a != b) {
                panic!("{fmt:?} {name}: row {} byte {}: GPU {:#04x} CPU {:#04x}", i / rb, i % rb, gpu[i], cpu[i]);
            }
            for chunked in [false, true] {
                back_dev.upload(0, &vec![f32::NAN; CHUNK * d]).unwrap();
                unsafe { unpack_device(fmt, packed_dev.ptr() as *const u8, CHUNK, back_dev.ptr() as *mut f32, chunked) }.unwrap();
                let mut back = vec![0.0f32; CHUNK * d];
                back_dev.download(0, &mut back).unwrap();
                if let Some(i) = first_diff(&back, &want) {
                    panic!("{fmt:?} {name} chunked={chunked}: GPU row {} value {}: raw {:e} got {:e} want {:e}", i / d, i % d, raw[i], back[i], want[i]);
                }
            }
            rows += CHUNK;
        }
    }
    assert!(rows >= 200_000 && mids > 1_000_000, "rows {rows} midpoints {mids}");
    println!("{fmt:?}: {rows} rows of {d} values, {rb} B each, {mids} values on a rounding midpoint: all bit-equal");
}

#[test]
fn fp8_rows_match_ds_ref() {
    check_format(Fmt::Fp8);
}

#[test]
fn fp4_rows_match_ds_ref() {
    check_format(Fmt::Fp4);
}

#[test]
fn fp4p_keys_match_ds_ref() {
    check_format(Fmt::Fp4p);
}

/// Every slot of a ring holds the position last written there: compare `Ring` with that over writes and truncations.
#[test]
fn ring_wrap_and_truncate() {
    for slots in [128u64, 129, 144] {
        let mut r = Rng(slots);
        let mut ring = Ring::new(slots);
        let mut mem = vec![None::<u64>; slots as usize];
        let held = |mem: &[Option<u64>], p: u64| mem[(p % slots) as usize] == Some(p);
        for _ in 0..20_000 {
            if r.below(4) == 0 && !ring.is_empty() {
                let back = r.below(200).min(ring.len());
                let len = ring.len() - back;
                let missing = ring.truncate(len);
                // positions the next query (at len) needs from before len
                for p in len.saturating_sub(127)..len {
                    assert_eq!(!held(&mem, p), missing.contains(&p), "slots {slots} len {len} pos {p}");
                }
                for p in missing.clone() {
                    mem[(p % slots) as usize] = Some(p);
                }
                ring.restored(missing);
            } else {
                for _ in 0..r.below(20) {
                    mem[ring.slot(ring.len()) as usize] = Some(ring.len());
                    ring.push(1);
                    let p = ring.len() - 1;
                    assert!(ring.valid(p), "a row just written sees its window");
                }
            }
            for p in ring.held() {
                assert!(held(&mem, p), "slots {slots}: position {p} claimed but overwritten");
            }
            if let Some(p) = ring.len().checked_sub(2) {
                assert_eq!(ring.valid(p), Ring::window(p).all(|q| held(&mem, q)), "slots {slots} pos {p}");
            }
        }
    }
    assert_eq!(Ring::window(0), 0..1);
    assert_eq!(Ring::window(127), 0..128);
    assert_eq!(Ring::window(128), 1..129);
    // two rows written before attending: 128 slots lose the first row's oldest, 129 do not
    for (slots, ok) in [(128, false), (129, true)] {
        let mut ring = Ring::new(slots);
        ring.push(302);
        assert_eq!(ring.valid(300), ok);
    }
}

#[test]
#[ignore = "benchmark, report only"]
fn bench_attn_report() {
    let mut r = Rng(7);
    let mut gauss = |n: usize| -> Vec<f32> { (0..n).map(|_| (r.unit() * 2.0 - 1.0) * 1.7).collect() };
    let (q, mut wf, mut cf) = (gauss(64 * 512), gauss(128 * 512), gauss(512 * 512));
    let mut wp = vec![0u8; 128 * 528];
    let mut cp = vec![0u8; 512 * 288];
    for (x, p) in wf.chunks_mut(512).zip(wp.chunks_mut(528)) {
        pack_row(Fmt::Fp8, x, p);
        unpack_row(Fmt::Fp8, p, x);
    }
    for (x, p) in cf.chunks_mut(512).zip(cp.chunks_mut(288)) {
        pack_row(Fmt::Fp4, x, p);
        unpack_row(Fmt::Fp4, p, x);
    }
    let dq = DevBuf::from_slice(&q).unwrap();
    let dwf = DevBuf::from_slice(&wf).unwrap();
    let dcf = DevBuf::from_slice(&cf).unwrap();
    let dwp = DevBuf::from_slice(&wp).unwrap();
    let dcp = DevBuf::from_slice(&cp).unwrap();
    let ds = DevBuf::from_slice(&[0.0f32; 64]).unwrap();
    let out = DevBuf::new(64 * 512 * 4).unwrap();
    let mut first: Vec<f32> = Vec::new();
    for run in 1..=3 {
        for (v, name) in ["f32", "packed, pk_*_at", "packed, pk_*_load16 scores"].iter().enumerate() {
            let ms = unsafe {
                bench_attn(v as i32, dq.ptr() as _, dwf.ptr() as _, dcf.ptr() as _, dwp.ptr() as _, dcp.ptr() as _, ds.ptr() as _, out.ptr() as _, 200)
            }
            .unwrap();
            let mut o = vec![0.0f32; 64 * 512];
            out.download(0, &mut o).unwrap();
            if first.is_empty() {
                first = o.clone();
            }
            let maxd = o.iter().zip(&first).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            println!("run {run}: {name:28} {ms:.4} ms per launch (64 heads x 640 rows), max |out - f32 out| {maxd:e}");
            if v == 1 {
                assert!(first_diff(&o, &first).is_none(), "pk_*_at reads differ from the f32 rows");
            } else {
                assert!(maxd < 1e-4);
            }
        }
    }
}

/// `pack_rounded` gives back every rounded row (`pack_row` changes a few FP4 ones), 0xff bytes for a NaN row, and refuses others.
#[test]
fn packing_rounded_rows() {
    let grid = e4m3_grid();
    for fmt in [Fmt::Fp8, Fmt::Fp4, Fmt::Fp4p] {
        let mut r = Rng(11 + fmt as u64);
        let (d, mut changed, rows) = (fmt.values(), 0usize, 20_000);
        for n in 0..rows {
            let mut x = vec![0.0f32; d];
            make_row([0, 1, 5][n % 3], fmt, &mut r, &mut x, &grid);
            ref_round(fmt, &mut x);
            let mut p = vec![0u8; fmt.row_bytes()];
            let mut back = vec![0.0f32; d];
            pack_row(fmt, &x, &mut p);
            unpack_row(fmt, &p, &mut back);
            changed += first_diff(&back, &x).is_some() as usize;
            assert_eq!(first_diff(&unpack(fmt, &pack_rounded(fmt, &x).unwrap()), &x), None, "{fmt:?} row {n}");
        }
        let nan = pack_rounded(fmt, &vec![f32::NAN; d]).unwrap();
        assert!(nan.iter().all(|&b| b == 0xff) && unpack(fmt, &nan).iter().all(|v| !v.is_finite()));
        let mut x = vec![1.0; 2 * d];
        x[d + 3] = 1.0001;
        assert!(pack_rounded(fmt, &x).unwrap_err().starts_with("row 1"));
        println!("{fmt:?}: {changed} of {rows} rounded rows change value when packed again");
        if fmt == Fmt::Fp8 {
            assert_eq!(changed, 0);
        }
    }
}
