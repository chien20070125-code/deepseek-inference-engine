//! Picture intake against the Strata service. `data/picture_golden.bin` (and, when they were made,
//! `runs/pic/full.bin` and `runs/pic/mutated.bin`, which are not in the repository) come from a script (not copied) which
//! runs the old Python code.

use ds_serve::chat::ApiError;
use ds_serve::picture::{self, fit_size, load, load_all, span_length, Source};
use std::io::{BufReader, Read};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

fn url(data: &[u8]) -> String {
    const ABC: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::from("data:image/x;base64,");
    for c in data.chunks(3) {
        let n = c.iter().enumerate().fold(0u32, |n, (i, &b)| n | (b as u32) << (16 - 8 * i));
        for i in 0..4 {
            out.push(if i <= c.len() { ABC[(n >> (18 - 6 * i) & 63) as usize] as char } else { '=' });
        }
    }
    out
}

fn sources<'a>(urls: &[&'a str]) -> Vec<Source<'a>> {
    urls.iter().map(|u| Source::new(u)).collect()
}

fn check_request(urls: &[&str]) -> Result<(), ApiError> {
    picture::check_request(&sources(urls).iter().collect::<Vec<_>>())
}

fn tool_picture_notes(tool: &[&str], others: &[&str]) -> Vec<(usize, String)> {
    let (tool, others) = (sources(tool), sources(others));
    picture::tool_picture_notes(&tool.iter().collect::<Vec<_>>(), &others.iter().collect::<Vec<_>>())
}

struct Case {
    name: String,
    file: Vec<u8>,
    refused: bool,
    lossy: bool,
    size: (u32, u32, u32),
    hash: u64,
    step: usize,
    samples: Vec<u8>,
}

fn take<const N: usize>(r: &mut impl Read) -> [u8; N] {
    let mut b = [0; N];
    r.read_exact(&mut b).expect("golden file");
    b
}

fn bytes(r: &mut impl Read, n: usize) -> Vec<u8> {
    let mut b = vec![0; n];
    r.read_exact(&mut b).expect("golden file");
    b
}

fn cases(mut r: impl Read) -> impl Iterator<Item = Case> {
    assert_eq!(&take::<4>(&mut r), b"PICG");
    std::iter::from_fn(move || {
        let mut first = [0; 1];
        if r.read(&mut first).expect("golden file") == 0 {
            return None;
        }
        let n = u16::from_le_bytes([first[0], take::<1>(&mut r)[0]]) as usize;
        let name = String::from_utf8(bytes(&mut r, n)).unwrap();
        let n = u32::from_le_bytes(take(&mut r)) as usize;
        let file = bytes(&mut r, n);
        let [refused, lossy] = take::<2>(&mut r);
        let size = (u32::from_le_bytes(take(&mut r)), u32::from_le_bytes(take(&mut r)), u32::from_le_bytes(take(&mut r)));
        let hash = u64::from_le_bytes(take(&mut r));
        let step = u32::from_le_bytes(take(&mut r)) as usize;
        let n = u32::from_le_bytes(take(&mut r)) as usize;
        let samples = bytes(&mut r, n);
        Some(Case { name, file, refused: refused != 0, lossy: lossy != 0, size, hash, step, samples })
    })
}

fn fnv(data: &[u8]) -> u64 {
    data.chunks(8).fold(0xCBF29CE484222325, |h, c| {
        let mut v = [0; 8];
        v[..c.len()].copy_from_slice(c);
        (h ^ u64::from_le_bytes(v)).wrapping_mul(0x100000001B3)
    })
}

#[derive(Default)]
struct Tally {
    cases: usize,
    same_verdict: usize,
    refused: usize,
    exact: usize,
    lossy: usize,
    worst_mean: (f64, String),
    worst_max: (u8, String),
    wrong: Vec<String>,
    /// Old reads it and this refuses it, and the reverse.
    stricter: Vec<String>,
    looser: Vec<String>,
}

fn compare(t: &mut Tally, c: Case) {
    t.cases += 1;
    let got = load(&url(&c.file));
    let p = match (got, c.refused) {
        (Err(_), true) => {
            t.same_verdict += 1;
            t.refused += 1;
            return;
        }
        (Ok(_), true) => return t.looser.push(c.name),
        (Err(e), false) => return t.stricter.push(format!("{}: {}", c.name, e.message)),
        (Ok(p), false) => p,
    };
    t.same_verdict += 1;
    if (p.w, p.h, p.span) != c.size {
        t.wrong.push(format!("{}: size {:?}, old {:?}", c.name, (p.w, p.h, p.span), c.size));
        return;
    }
    assert_eq!(p.rgb.len(), (p.w * p.h * 3) as usize);
    if !c.lossy {
        if fnv(&p.rgb) == c.hash {
            t.exact += 1;
        } else {
            t.wrong.push(format!("{}: pixels differ (lossless)", c.name));
        }
        return;
    }
    t.lossy += 1;
    let ours: Vec<u8> = p.rgb.iter().step_by(c.step.max(1)).copied().collect();
    assert_eq!(ours.len(), c.samples.len(), "{}", c.name);
    let diff = ours.iter().zip(&c.samples).map(|(a, b)| a.abs_diff(*b));
    let mean = diff.clone().map(u64::from).sum::<u64>() as f64 / ours.len() as f64;
    let max = diff.max().unwrap_or(0);
    if fnv(&p.rgb) == c.hash {
        t.exact += 1;
    }
    if std::env::var_os("PIC_VERBOSE").is_some() {
        println!("lossy {:<34} mean {mean:.3} max {max}", c.name);
    }
    if mean > t.worst_mean.0 {
        t.worst_mean = (mean, c.name.clone());
    }
    if max > t.worst_max.0 {
        t.worst_max = (max, c.name.clone());
    }
}

impl Tally {
    fn report(&self, what: &str) {
        println!(
            "{what}: {} cases, {} same verdict ({} refused by both), {} byte-identical, {} lossy; worst mean {:.3} \
             ({}), worst max {} ({})",
            self.cases,
            self.same_verdict,
            self.refused,
            self.exact,
            self.lossy,
            self.worst_mean.0,
            self.worst_mean.1,
            self.worst_max.0,
            self.worst_max.1
        );
        for (title, list) in [("wrong", &self.wrong), ("only we refuse", &self.stricter), ("only old refuses", &self.looser)]
        {
            println!("  {title}: {}", list.len());
            for line in list.iter().take(if std::env::var_os("PIC_VERBOSE").is_some() { usize::MAX } else { 8 }) {
                println!("    {line}");
            }
        }
    }

    fn check(&self) {
        assert!(self.wrong.is_empty() && self.stricter.is_empty() && self.looser.is_empty(), "differs from the old code");
        assert!(self.worst_mean.0 <= 1.0, "lossy mean difference {}", self.worst_mean.0);
    }
}

fn runs(name: &str) -> Option<BufReader<std::fs::File>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../runs/pic").join(name);
    std::fs::File::open(path).ok().map(BufReader::new)
}

const GOLDEN: &[u8] = include_bytes!("data/picture_golden.bin");

#[test]
fn same_as_the_old_service() {
    let mut t = Tally::default();
    for c in cases(GOLDEN) {
        compare(&mut t, c);
    }
    t.report("committed");
    assert!(t.cases >= 100);
    t.check();
}

#[test]
fn same_as_the_old_service_at_all_sizes() {
    let Some(file) = runs("full.bin") else { return println!("runs/pic/full.bin was not made: skipped") };
    let mut t = Tally::default();
    for c in cases(file) {
        compare(&mut t, c);
    }
    t.report("full");
    t.check();
}

/// The largest pictures the limits let through, one at a time (`--nocapture` shows the times).
#[test]
fn same_as_the_old_service_at_the_limits() {
    let Some(file) = runs("huge.bin") else { return println!("runs/pic/huge.bin was not made: skipped") };
    let mut t = Tally::default();
    for c in cases(file) {
        let (name, at) = (c.name.clone(), Instant::now());
        compare(&mut t, c);
        println!("{name}: {:?}", at.elapsed());
    }
    t.report("at the limits");
    t.check();
}

/// Damaged files: how often the verdict is the old one. Reported, not required: the decoders differ.
#[test]
fn damaged_files_against_the_old_service() {
    let Some(file) = runs("mutated.bin") else { return println!("runs/pic/mutated.bin was not made: skipped") };
    let mut t = Tally::default();
    for c in cases(file) {
        compare(&mut t, c);
    }
    t.report("mutated");
}

#[test]
fn only_data_addresses() {
    for bad in ["http://127.0.0.1:20999/a.png", "https://example.com/a.png", "file:///C:/a.png", "C:\\a.png", "/a", ""] {
        let e = load(bad).unwrap_err();
        assert_eq!(e.status, 400);
        assert!(e.message.contains("only a picture sent in the request"), "{bad}: {}", e.message);
    }
    for bad in ["data:image/png;base64", "data:,QUJ", "data:,\u{e9}"] {
        assert!(load(bad).unwrap_err().message.contains("data: URL could not be read"), "{bad}");
    }
    assert!(load("data:,QUJD").unwrap_err().message.contains("could not be read"));
}

/// Base64 the way Python's b64decode takes it: line breaks and other characters are skipped.
#[test]
fn base64_with_noise_and_the_declared_type_does_not_matter() {
    let png = cases(GOLDEN).find(|c| c.name == "png RGB").unwrap().file;
    let want = load(&url(&png)).unwrap();
    let plain = url(&png);
    let (_, body) = plain.split_once(',').unwrap();
    let noisy: String = body.as_bytes().chunks(19).map(|c| format!("{}\r\n !", std::str::from_utf8(c).unwrap())).collect();
    assert_eq!(load(&format!("data:image/jpeg;base64,{noisy}")).unwrap(), want);
    assert_eq!(load(&format!("data:,{body}")).unwrap(), want);
    // Padding where none is due (after one character of a group) is noise too.
    assert_eq!(load(&format!("data:,{}==={}", &body[..5], &body[5..])).unwrap(), want);
    assert_eq!(want.span as u64, span_length(want.w, want.h));
}

#[test]
fn sizes() {
    assert_eq!(span_length(672, 672), 274);
    assert_eq!(span_length(42, 42), 4);
    assert_eq!(span_length(14, 14), 4);
    // The old code's answers where the size of the shrink steps shows.
    assert_eq!(fit_size(1920, 1080), (1722, 966));
    assert_eq!(fit_size(6000, 4000), (1596, 1050));
    assert_eq!(fit_size(1344, 1344), (1260, 1260));
    assert_eq!(fit_size(1, 60_000), (42, 21_042));
    for (w, h) in [(1, 1), (100, 100), (4000, 3000), (50, 3000), (1, 64_000_000), (64_000_000, 1)] {
        let (nw, nh) = fit_size(w, h);
        assert_eq!((nw % 42, nh % 42), (0, 0));
        assert!(span_length(nw, nh) <= 1024, "{w}x{h} -> {nw}x{nh}");
    }
}

/// A tiny grey PNG with another size written over its header.
fn png_naming(w: u32, h: u32) -> Vec<u8> {
    let mut png = cases(GOLDEN).find(|c| c.name == "png grey 8").unwrap().file;
    png[16..20].copy_from_slice(&w.to_be_bytes());
    png[20..24].copy_from_slice(&h.to_be_bytes());
    png
}

#[test]
fn header_bombs_are_refused_at_once() {
    let mut bombs = vec![("png", png_naming(100_000, 100_000)), ("png wide", png_naming(u32::MAX, u32::MAX))];
    let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xC0, 0, 11, 8, 0xFF, 0xFF, 0xFF, 0xFF, 1, 1, 0x11, 0];
    jpeg.extend([0xFF, 0xD9]);
    bombs.push(("jpeg", jpeg));
    bombs.push(("gif", [&b"GIF89a\xff\xff\xff\xff\x00\x00\x00,"[..], &[0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 0, 0x3B]].concat()));
    let mut bmp = b"BM".to_vec();
    for v in [0u32, 0, 54, 40, 100_000, 100_000, 0x0018_0001, 0, 0, 0, 0, 0, 0] {
        bmp.extend(v.to_le_bytes());
    }
    bombs.push(("bmp", bmp));
    let riff = |kind: &[u8], body: &[u8]| {
        let mut f = b"RIFF\x40\0\0\0WEBP".to_vec();
        f.extend(kind);
        f.extend((body.len() as u32).to_le_bytes());
        f.extend(body);
        f
    };
    bombs.push(("webp lossless", riff(b"VP8L", &[0x2F, 0xFE, 0xBF, 0xFF, 0x0F, 0, 0, 0, 0, 0])));
    bombs.push(("webp canvas", riff(b"VP8X", &[0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF])));
    bombs.push(("webp lossy", riff(b"VP8 ", &[0, 0, 0, 0x9D, 1, 0x2A, 0xFF, 0x3F, 0xFF, 0x3F])));
    for (name, file) in bombs {
        let t = Instant::now();
        let e = load(&url(&file)).unwrap_err();
        assert!(e.message.contains("pixels; this server reads pictures of at most 64,000,000"), "{name}: {}", e.message);
        assert!(t.elapsed() < Duration::from_millis(100), "{name}: {:?}", t.elapsed());
    }
    assert!(load(&url(&png_naming(8001, 8000))).unwrap_err().message.contains("8001 x 8000"));
    // Within the limit by its header, but far too short to hold that many pixels.
    let t = Instant::now();
    assert!(load(&url(&png_naming(8000, 8000))).is_err());
    assert!(t.elapsed() < Duration::from_millis(100));
}

/// Pillow misses this checksum; here it is what shows damaged data.
#[test]
fn a_png_with_a_wrong_checksum_is_refused() {
    let mut png = cases(GOLDEN).find(|c| c.name == "png RGB").unwrap().file;
    load(&url(&png)).unwrap();
    let end = png.len() - 12; // the last IDAT's checksum ends where IEND starts
    png[end - 1] ^= 1;
    assert!(load(&url(&png)).unwrap_err().message.contains("a checksum"));
}

#[test]
fn many_scans_are_refused() {
    let c = cases(GOLDEN).find(|c| c.name == "scans").unwrap();
    assert!(load(&url(&c.file)).unwrap_err().message.contains("more than 100 scans"));
}

#[test]
fn limits_of_one_request() {
    let small = url(&png_naming(10, 10));
    let big = url(&png_naming(8000, 8000));
    let bad = url(b"not an image");
    let many = vec![small.as_str(); 256];
    check_request(&many).unwrap();
    let more = vec![small.as_str(); 257];
    assert!(check_request(&more).unwrap_err().message.contains("has 257 pictures; this server reads at most 256"));
    let heavy = vec![big.as_str(); 19];
    assert!(check_request(&heavy).unwrap_err().message.contains("over 1,200,000,000 pixels together"));
    check_request(&heavy[..18]).unwrap();
    // 18 x 64,000,000 + 8000 x 6000 is the limit exactly.
    let (rest, over) = (url(&png_naming(8000, 6000)), url(&png_naming(1, 1)));
    let mut full = heavy[..18].to_vec();
    full.push(&rest);
    check_request(&full).unwrap();
    assert!(tool_picture_notes(&full[18..], &full[..18]).is_empty());
    full.push(&over);
    assert!(check_request(&full).is_err());
    assert_eq!(tool_picture_notes(&full[19..], &full[..19]).len(), 1);
    assert!(check_request(&[bad.as_str()]).is_err());

    // Tool pictures: the newest are kept, the oldest become notes; the user's own count first.
    let tool = vec![small.as_str(); 258];
    let notes = tool_picture_notes(&tool, &[&small]);
    assert_eq!(notes.iter().map(|n| n.0).collect::<Vec<_>>(), [0, 1, 2]);
    assert!(notes[0].1.contains("the newest ones are kept"));
    let notes = tool_picture_notes(&[&big, &bad, &small], &vec![big.as_str(); 18]);
    assert_eq!(notes.iter().map(|n| n.0).collect::<Vec<_>>(), [0, 1]);
    assert!(notes[1].1.contains("could not be read"));
}

/// A 24-bit BMP of one colour: files of one size differ only in their pixels.
fn bmp(w: u32, h: u32, colour: u8) -> Vec<u8> {
    let pixels = (w * 3).next_multiple_of(4) * h;
    let mut d = b"BM".to_vec();
    for v in [54 + pixels, 0, 54, 40, w, h, 1 | 24 << 16, 0, pixels, 0, 0, 0, 0] {
        d.extend(v.to_le_bytes());
    }
    d.resize(d.len() + pixels as usize, colour);
    d
}

#[test]
fn a_picture_seen_before_is_the_same_one() {
    let (a, b) = (url(&bmp(640, 480, 11)), url(&bmp(640, 480, 12)));
    assert_eq!(a.len(), b.len());
    let cold = load(&a).unwrap();
    let warm = load(&a).unwrap();
    assert_eq!(cold, warm);
    // the very pixels, and the place for the key an engine derives from them
    assert!(std::sync::Arc::ptr_eq(&cold.rgb, &warm.rgb) && std::sync::Arc::ptr_eq(&cold.key, &warm.key));
    let other = load(&b).unwrap();
    assert_eq!((other.w, other.h), (cold.w, cold.h));
    assert_ne!(other.rgb, cold.rgb);
    // the limits of a request count the header's pixels, not those of the resized picture, also from the cache
    let big = url(&bmp(8000, 4000, 1));
    load(&big).unwrap();
    assert!(check_request(&vec![big.as_str(); 37]).is_ok());
    assert!(check_request(&vec![big.as_str(); 38]).unwrap_err().message.contains("over 1,200,000,000 pixels"));
}

#[test]
fn all_pictures_of_a_request() {
    let good: Vec<String> = (0..5).map(|i| url(&bmp(100, 100, 100 + i))).collect();
    let bad = url(b"BM, but no picture");
    let urls = [&good[0], &bad, &good[1], &good[0], &bad, &good[2], &good[3], &good[4]].map(String::as_str);
    let read = |fatal: &[bool]| {
        let s = sources(&urls);
        load_all(&s.iter().collect::<Vec<_>>(), fatal)
    };
    // a failure that does not refuse the request: every one is read, cold as warm
    let cold = read(&[false; 8]);
    for (u, got) in urls.iter().zip(&cold) {
        assert_eq!(got.clone().unwrap(), load(u));
    }
    assert!(cold[1].as_ref().unwrap().is_err() && cold[0] == cold[3]);
    assert_eq!(read(&[false; 8]), cold);
    // one that does: all before it are there
    let got = read(&[true; 8]);
    assert!(got[0].is_some() && got[1] == cold[1]);
}

#[test]
fn a_picture_that_refuses_the_request_stops_the_decoding() {
    // none seen before; the first fails at once, the others take a while each
    let mut urls = vec![url(b"BM, but another that is no picture")];
    urls.extend((0..8).map(|i| url(&bmp(1500, 1500, 200 + i))));
    let s = sources(&urls.iter().map(String::as_str).collect::<Vec<_>>());
    let mut fatal = vec![false; urls.len()];
    fatal[0] = true;
    let got = load_all(&s.iter().collect::<Vec<_>>(), &fatal);
    assert!(got[0].as_ref().unwrap().is_err());
    assert!(got.last().unwrap().is_none());
    // what was started is in front of what was not
    assert!(got.iter().skip_while(|r| r.is_some()).all(|r| r.is_none()));
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n.max(1) as u64) as usize
    }
}

fn damage(rng: &mut Random, seed: &[u8]) -> Vec<u8> {
    let mut d = seed.to_vec();
    match rng.below(7) {
        0 => d.truncate(rng.below(d.len())),
        1 => {
            for _ in 0..1 + rng.below(6) {
                let at = rng.below(d.len());
                d[at] ^= 1 << rng.below(8);
            }
        }
        // Sizes and lengths live in the first bytes: give them extreme values.
        2 | 3 => {
            for _ in 0..1 + rng.below(3) {
                let v: u32 = [0, 1, 2, 7999, 8000, 16383, 65535, 1 << 24, u32::MAX][rng.below(9)];
                let v = if rng.below(2) == 0 { v.to_be_bytes() } else { v.to_le_bytes() };
                let at = rng.below(d.len().min(160));
                for (to, from) in d[at..].iter_mut().zip(v).take(1 + rng.below(4)) {
                    *to = from;
                }
            }
        }
        4 => {
            let at = rng.below(d.len());
            let n = (1 + rng.below(60)).min(d.len() - at);
            d.drain(at..at + n);
        }
        5 => {
            let at = rng.below(d.len());
            let extra: Vec<u8> = (0..1 + rng.below(30)).map(|_| rng.below(256) as u8).collect();
            d.splice(at..at, extra);
        }
        // A stretch copied elsewhere: chunks and segments twice, or in the wrong place.
        _ => {
            let from = rng.below(d.len());
            let piece = d[from..(from + 1 + rng.below(200)).min(d.len())].to_vec();
            let at = rng.below(d.len());
            d.splice(at..at, piece);
        }
    }
    d
}

/// 30,000 damaged files: no panic (also none that `load` would turn into an error) and no file over 3 s. Peak memory
/// is measured from outside.
#[test]
fn damaged_files_never_panic() {
    static PANICS: AtomicUsize = AtomicUsize::new(0);
    let old_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if info.location().is_none_or(|l| !l.file().ends_with("picture.rs") || l.file().contains("src")) {
            PANICS.fetch_add(1, Ordering::Relaxed);
        }
        old_hook(info);
    }));
    let seeds: Vec<Vec<u8>> = cases(GOLDEN).map(|c| c.file).filter(|f| !f.is_empty()).collect();
    let mut rng = Random(0x5EED_2026_1222);
    let (mut read, mut worst) = (0, (Duration::ZERO, 0));
    for i in 0..30_000 {
        let file = damage(&mut rng, &seeds[i % seeds.len()]);
        if file.is_empty() {
            continue;
        }
        let u = url(&file);
        let t = Instant::now();
        read += load(&u).is_ok() as usize;
        if t.elapsed() > worst.0 {
            worst = (t.elapsed(), i);
        }
    }
    println!("30000 damaged files: {read} read, slowest {:?} (number {})", worst.0, worst.1);
    assert_eq!(PANICS.load(Ordering::Relaxed), 0);
    assert!(worst.0 < Duration::from_secs(3), "{:?}", worst.0);
}

/// The large pictures of the full set, cut and bit-flipped.
#[test]
fn damaged_large_files() {
    let Some(file) = runs("full.bin") else { return println!("runs/pic/full.bin was not made: skipped") };
    let mut rng = Random(0x1222_2026);
    let (mut n, mut worst) = (0, (Duration::ZERO, String::new()));
    for c in cases(file).filter(|c| c.size.0 > 0 && c.file.len() > 30_000) {
        for cut in [c.file.len() - 3, c.file.len() / 2, 4000] {
            for file in [c.file[..cut.min(c.file.len())].to_vec(), damage(&mut rng, &c.file)] {
                let u = url(&file);
                let t = Instant::now();
                let _ = load(&u);
                n += 1;
                if t.elapsed() > worst.0 {
                    worst = (t.elapsed(), c.name.clone());
                }
            }
        }
    }
    println!("{n} damaged large files: slowest {:?} ({})", worst.0, worst.1);
    assert!(worst.0 < Duration::from_secs(3), "{:?}", worst.0);
}
