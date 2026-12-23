//! No model needed: a small tower with made-up weights against a second, plain reading of the same formulas.

use super::*;

const CFG: Config = Config { layers: 2, dim: 16, heads: 2, inter: 12, patch: 2, merge: 3, out: 10, theta: 10000.0, eps: 1e-6 };

/// Values in (-amp, amp), fixed by the name.
fn noise(name: &str, n: usize, amp: f32) -> Vec<f32> {
    let mut s = name.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3));
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * amp
        })
        .collect()
}

fn len_of(c: &Config, name: &str) -> usize {
    let (d, i) = (c.dim, c.inter);
    let tail = name.strip_prefix("v.blk.").map(|s| s.split_once('.').unwrap().1).unwrap_or(name);
    match tail {
        "attn_qkv.weight" => 3 * d * d,
        "attn_qkv.bias" => 3 * d,
        "attn_out.weight" => d * d,
        "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" => i * d,
        "v.patch_embd.weight" => d * 3 * c.patch * c.patch,
        "mm.1.weight" => c.out * d * c.merge * c.merge,
        "mm.2.weight" => c.out * c.out,
        "mm.1.bias" | "mm.2.bias" | "v.token_embd.img_start" | "v.image_newline" | "v.token_embd.img_end" => c.out,
        _ => d,
    }
}

fn weights(name: &str) -> Vec<f32> {
    let n = len_of(&CFG, name);
    // norm weights near 1 so the signal keeps its size
    if name.contains("ln") {
        noise(name, n, 0.2).iter().map(|v| 1.0 + v).collect()
    } else {
        noise(name, n, 0.4)
    }
}

fn tower() -> Tower {
    Tower::from_tensors(CFG, &mut |n| Ok(weights(n))).unwrap()
}

fn picture(w: usize, h: usize) -> Vec<u8> {
    noise("rgb", w * h * 3, 1.0).iter().map(|v| ((v + 1.0) * 127.5) as u8).collect()
}

fn w(name: &str) -> Vec<f32> {
    weights(name).into_iter().map(bf).collect()
}

fn lin(x: &[f32], m: &[f32]) -> Vec<f32> {
    (0..m.len() / x.len()).map(|o| (0..x.len()).map(|k| x[k] * m[o * x.len() + k]).sum()).collect()
}

fn norm(x: &[f32], g: &[f32]) -> Vec<f32> {
    let rs = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + CFG.eps).sqrt();
    x.iter().zip(g).map(|(v, g)| bf(g * (v * rs))).collect()
}

/// The span computed value by value, rotate-half written as the reference model writes it.
fn plain(rgb: &[u8], width: usize, height: usize) -> Vec<f32> {
    let c = CFG;
    let (gh, gw, p, d, hd) = (height / c.patch, width / c.patch, c.patch, c.dim, c.dim / c.heads);
    let n = gh * gw;
    let mut x: Vec<Vec<f32>> = (0..n)
        .map(|i| {
            let mut patch = Vec::new();
            for ch in 0..3 {
                for y in 0..p {
                    for xx in 0..p {
                        let u = rgb[(((i / gw) * p + y) * width + (i % gw) * p + xx) * 3 + ch] as f32;
                        patch.push(bf((u / 255.0 - 0.5) / 0.5));
                    }
                }
            }
            lin(&patch, &w("v.patch_embd.weight")).iter().zip(w("v.patch_embd.bias")).map(|(a, b)| a + b).collect()
        })
        .collect();
    for l in 0..c.layers {
        let k = |s: &str| w(&format!("v.blk.{l}.{s}"));
        let qkv: Vec<Vec<f32>> = x
            .iter()
            .enumerate()
            .map(|(r, x)| {
                let mut y: Vec<f32> = lin(&norm(x, &k("ln1.weight")), &k("attn_qkv.weight")).iter().zip(k("attn_qkv.bias")).map(|(a, b)| bf(a + b)).collect();
                let (row, col) = (r / gw, r % gw);
                // freqs = [row * f, col * f] over hd/2; emb = [freqs, freqs]; x cos + rotate_half(x) sin
                let f: Vec<f32> = (0..hd / 4).map(|i| 1.0 / c.theta.powf((2 * i) as f32 / (hd / 2) as f32)).collect();
                let freqs: Vec<f32> = f.iter().map(|f| row as f32 * f).chain(f.iter().map(|f| col as f32 * f)).collect();
                for h in 0..2 * c.heads {
                    let old = y[h * hd..(h + 1) * hd].to_vec();
                    for e in 0..hd {
                        let a = freqs[e % (hd / 2)];
                        let rot = if e < hd / 2 { -old[e + hd / 2] } else { old[e - hd / 2] };
                        y[h * hd + e] = bf(old[e] * a.cos() + rot * a.sin());
                    }
                }
                y
            })
            .collect();
        let mut o = vec![vec![0.0f32; d]; n];
        for h in 0..c.heads {
            for i in 0..n {
                let s: Vec<f32> = (0..n).map(|j| (0..hd).map(|e| qkv[i][h * hd + e] * qkv[j][d + h * hd + e]).sum::<f32>() / (hd as f32).sqrt()).collect();
                let m = s.iter().cloned().fold(f32::MIN, f32::max);
                let den: f32 = s.iter().map(|v| (v - m).exp()).sum();
                let p: Vec<f32> = s.iter().map(|v| bf((v - m).exp() / den)).collect();
                for e in 0..hd {
                    o[i][h * hd + e] = bf((0..n).map(|j| p[j] * qkv[j][2 * d + h * hd + e]).sum());
                }
            }
        }
        for i in 0..n {
            let y = lin(&o[i], &k("attn_out.weight"));
            let b = k("attn_out.bias");
            for e in 0..d {
                x[i][e] += y[e] + b[e];
            }
            let xn = norm(&x[i], &k("ln2.weight"));
            let g = lin(&xn, &k("ffn_gate.weight"));
            let u = lin(&xn, &k("ffn_up.weight"));
            let mid: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| bf(bf(bf(g) / (1.0 + (-bf(g)).exp())) * bf(u))).collect();
            for (x, y) in x[i].iter_mut().zip(lin(&mid, &k("ffn_down.weight"))) {
                *x += y;
            }
        }
    }
    let x: Vec<Vec<f32>> = x.iter().map(|x| norm(x, &w("v.post_ln.weight"))).collect();
    let m = c.merge;
    let (nh, nw) = ((gh + m - 1) / m, (gw + m - 1) / m);
    let mut span = w("v.token_embd.img_start");
    for bi in 0..nh {
        for bj in 0..nw {
            let mut cell = Vec::new();
            for ch in 0..d {
                for kh in 0..m {
                    for kw in 0..m {
                        let (y, xx) = (bi * m + kh, bj * m + kw);
                        cell.push(if y < gh && xx < gw { x[y * gw + xx][ch] } else { 0.0 });
                    }
                }
            }
            let a: Vec<f32> = lin(&cell, &w("mm.1.weight")).iter().zip(w("mm.1.bias")).map(|(a, b)| bf(gelu_erf(bf(a + b)))).collect();
            span.extend(lin(&a, &w("mm.2.weight")).iter().zip(w("mm.2.bias")).map(|(a, b)| bf(a + b)));
        }
        span.extend(w("v.image_newline"));
    }
    span.extend(w("v.token_embd.img_end"));
    span
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

#[test]
fn encoder_matches_the_plain_reading() {
    // 5 x 4 patches: both sides leave a part cell, so the zero padding is in it. 4 x 7 patches: 2 output rows of 3, so
    // taking one side for the other shows
    for (wd, ht, nh, nw) in [(8, 10, 2, 2), (14, 8, 2, 3)] {
        let rgb = picture(wd, ht);
        let got = tower().encode(&rgb, wd, ht, 3, Variant::default()).unwrap();
        assert_eq!(got.len(), (nh * (nw + 1) + 2) * CFG.out);
        let want = plain(&rgb, wd, ht);
        let size = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let diff = max_diff(&got, &want);
        assert!(diff <= size / 64.0, "{wd} x {ht}: max difference {diff} at values up to {size}");
    }
}

#[test]
fn attention_weights_are_bf16() {
    let mut row = [0.3f32, 1.7, -2.0, 0.9, 0.11];
    softmax(&mut row, 0.125, false);
    assert!(row.iter().all(|&v| v == bf(v)), "{row:?}");
    assert!((row.iter().sum::<f32>() - 1.0).abs() < 0.02);
}

#[test]
fn the_token_limit_counts_the_markers() {
    let c = Config { layers: 32, dim: 1024, heads: 16, inter: 2816, patch: 14, merge: 3, out: 5120, theta: 10000.0, eps: 1e-6 };
    // 2 cells x 510: 2 * 511 + 2 = 1024 positions fit; 31 x 32 cells: 31 * 33 + 2 = 1025 do not
    assert_eq!(grid(&c, 510 * 42, 2 * 42).unwrap(), (6, 1530, 2, 510));
    assert!(grid(&c, 32 * 42, 31 * 42).is_err());
}

#[test]
fn threads_do_not_change_a_bit() {
    let rgb = picture(14, 8);
    let t = tower();
    let a = t.encode(&rgb, 14, 8, 1, Variant::default()).unwrap();
    assert_eq!(a, t.encode(&rgb, 14, 8, 8, Variant::default()).unwrap());
}

#[test]
fn every_fault_changes_the_rows() {
    let rgb = picture(12, 12);
    let t = tower();
    let base = t.encode(&rgb, 12, 12, 4, Variant::default()).unwrap();
    let swapped = t.encode(&rgb, 12, 12, 4, Variant { swap_axes: true, ..Default::default() }).unwrap();
    assert!(max_diff(&base, &swapped) > 0.01);
    let silu = t.encode(&rgb, 12, 12, 4, Variant { silu_aligner: true, ..Default::default() }).unwrap();
    assert!(max_diff(&base, &silu) > 0.01);
    let bare = t.encode(&rgb, 12, 12, 4, Variant { no_newline: true, ..Default::default() }).unwrap();
    assert_eq!(base.len() - bare.len(), 2 * CFG.out);
}

#[test]
fn rotary_split_rows_first() {
    let inv = inv_freq(64, 10000.0);
    assert_eq!(inv.len(), 16);
    assert_eq!(inv[0], 1.0);
    assert!((inv[1] - 10000f32.powf(-1.0 / 16.0)).abs() < 1e-7);
    let start: Vec<f32> = (0..64).map(|i| 1.0 + i as f32 / 64.0).collect();
    // a far position, so that even the slowest frequency moves a BF16 value
    for (row, col, moved) in [(1000, 0, 0..16), (0, 1000, 16..32)] {
        let mut v = start.clone();
        rope2d(&mut v, row, col, &inv, false, false);
        for d in 0..32 {
            let changed = v[d] != bf(start[d]) || v[d + 32] != bf(start[d + 32]);
            assert_eq!(changed, moved.contains(&d), "row {row} col {col} pair {d}");
        }
    }
}

#[test]
fn unfold_order_and_padding() {
    // 2 x 4 patches of 2 channels, patch (y, x) holds 10y + x and 100 more
    let x: Vec<f32> = (0..2).flat_map(|y| (0..4).flat_map(move |x| [(10 * y + x) as f32, (100 + 10 * y + x) as f32])).collect();
    let u = unfold(&x, 2, 4, 3, 2, 1, 2);
    assert_eq!(u[..9], [0.0, 1.0, 2.0, 10.0, 11.0, 12.0, 0.0, 0.0, 0.0]);
    assert_eq!(u[9..18], [100.0, 101.0, 102.0, 110.0, 111.0, 112.0, 0.0, 0.0, 0.0]);
    assert_eq!(u[18..27], [3.0, 0.0, 0.0, 13.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
}

#[test]
fn erf_and_gelu_values() {
    for (x, want) in [(0.0f32, 0.0f32), (0.5, 0.520_499_9), (1.0, 0.842_700_8), (2.4, 0.999_311_5), (2.6, 0.999_764), (-1.0, -0.842_700_8), (6.0, 1.0)] {
        assert!((erf(x) - want).abs() < 1e-6, "erf({x}) = {}", erf(x));
    }
    assert!((gelu_erf(1.0) - 0.841_344_7).abs() < 1e-6);
    assert!((gelu_erf(-1.0) + 0.158_655_25).abs() < 1e-6);
}

#[test]
fn sizes_of_the_real_tower() {
    let c = Config { layers: 32, dim: 1024, heads: 16, inter: 2816, patch: 14, merge: 3, out: 5120, theta: 10000.0, eps: 1e-6 };
    // the smallest picture the server makes: 546 x 546
    assert_eq!(grid(&c, 546, 546).unwrap(), (39, 39, 13, 13));
    assert_eq!(13 * 14 + 2, 184);
    assert!(grid(&c, 545, 546).is_err());
    assert!(grid(&c, 14 * 96, 14 * 96).is_err()); // 32 x 32 cells: 1058 positions
}

#[test]
fn a_wrong_size_tensor_is_refused() {
    let r = Tower::from_tensors(CFG, &mut |n| Ok(if n == "mm.1.bias" { vec![0.0; 3] } else { weights(n) }));
    assert!(r.err().unwrap().contains("mm.1.bias"));
}
