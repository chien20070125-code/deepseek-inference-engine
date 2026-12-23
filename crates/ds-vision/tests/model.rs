//! With the real mmproj (ignored unless asked for):
//! `cargo test -p ds-vision --release --offline -- --ignored --nocapture`
//! `DSVISION_MMPROJ` names another file.

use ds_vision::{Config, Tower, Variant};


#[test]
#[ignore]
fn real_tower_loads_and_encodes() {
    let path = std::env::var("DSVISION_MMPROJ").unwrap_or_else(|_| panic!("set DSVISION_MMPROJ to the mmproj file"));
    let t = Tower::load(std::path::Path::new(&path)).expect("load");
    assert_eq!(t.cfg, Config { layers: 32, dim: 1024, heads: 16, inter: 2816, patch: 14, merge: 3, out: 5120, theta: 10000.0, eps: 1e-6 });
    // 84 x 84: 6 x 6 patches, 2 x 2 cells, 8 positions; left half red, right half blue
    let rgb: Vec<u8> = (0..84 * 84).flat_map(|i| if i % 84 < 42 { [220u8, 30, 30] } else { [30, 30, 220] }).collect();
    let a = t.encode(&rgb, 84, 84, 8, Variant::default()).expect("encode");
    assert_eq!(a.len(), 8 * 5120);
    assert!(a.iter().all(|v| v.is_finite()));
    assert_eq!(a, t.encode(&rgb, 84, 84, 3, Variant::default()).unwrap());
    let norm = |v: &[f32]| v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
    let norms: Vec<f64> = a.chunks(5120).map(norm).collect();
    eprintln!("weights {} B, row norms {norms:?}", t.weight_bytes());
}
