//! Pictures in a request: `data:` addresses, decoding, resizing, prompt positions.
//!
//! The measure is the Strata service (Strata DSV41 `serve/ds_pictures.py` on Pillow 12.3, with the `request_limits` of the
//! server's settings): Pillow's choices about modes, transparency, EXIF and resampling are reproduced here, so lossless
//! files give the same bytes.

use crate::chat::ApiError;
use ds_core::engine::Picture;
use ds_state::{sha256::Sha256, Key128};
use image::{ColorType, ImageDecoder};
use std::borrow::Cow;
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock};

/// Pixels of one picture, as its header names them.
pub const MAX_PIXELS: u64 = 64_000_000;
/// Pixels of all pictures of one request together.
pub const REQUEST_PIXELS: u64 = 1_200_000_000;
/// Pictures in one request.
pub const MAX_PICTURES: usize = 256;
/// Scans of one JPEG: it is decoded once more for every scan.
const MAX_SCANS: usize = 100;
/// Pictures decoded at the same time, over all requests.
const DECODES: usize = 2;
/// Bytes of decoded pictures kept for later requests, unless [`set_cache_bytes`] says otherwise.
const CACHE_BYTES: usize = 512 << 20;
// The served pack's vision.* keys.
const PATCH: u64 = 14;
const MERGE: u64 = 3;
const MAX_TOKENS: u64 = 1024;
const MIN_PIXELS: u64 = 295_936;

const DATA_ONLY: &str = "this server reads only a picture sent in the request itself (a data: URL, base64): \
                         an image URL or a file path is not read";
const OVER: &str = "over this server's limit of pictures in one request; the newest ones are kept";
const TRUNCATED: &str = "the image file is truncated";

/// A data: URL's SHA-256 (128 bits of it) and length. Cryptographic: the pictures of all users are under these keys.
type Id = (Key128, usize);

/// What an earlier request left about a picture.
#[derive(Clone)]
struct Known {
    /// Pixels the header names: what the limits of a request count.
    pixels: u64,
    picture: Picture,
}

/// Pictures that were read, under a cap on their bytes; the longest unused goes first. A damaged one is not kept.
struct Cache {
    cap: usize,
    bytes: usize,
    uses: u64,
    /// With the number of the last use.
    map: HashMap<Id, (u64, Known)>,
}

impl Cache {
    fn new(cap: usize) -> Cache {
        Cache { cap, bytes: 0, uses: 0, map: HashMap::new() }
    }

    fn get(&mut self, id: &Id) -> Option<Known> {
        self.uses += 1;
        let entry = self.map.get_mut(id)?;
        entry.0 = self.uses;
        Some(entry.1.clone())
    }

    fn put(&mut self, id: Id, known: Known) {
        let size = |k: &Known| k.picture.rgb.len();
        if size(&known) > self.cap {
            return;
        }
        self.uses += 1;
        self.bytes += size(&known);
        if let Some(old) = self.map.insert(id, (self.uses, known)) {
            self.bytes -= size(&old.1);
        }
        self.trim();
    }

    fn trim(&mut self) {
        // A scan each: the entries are few, a picture being about a megabyte or more.
        while self.bytes > self.cap {
            let Some(&oldest) = self.map.iter().min_by_key(|e| e.1 .0).map(|e| e.0) else { return };
            if let Some(old) = self.map.remove(&oldest) {
                self.bytes -= old.1.picture.rgb.len();
            }
        }
    }
}

static CACHE: LazyLock<Mutex<Cache>> = LazyLock::new(|| Mutex::new(Cache::new(CACHE_BYTES)));

fn cache() -> std::sync::MutexGuard<'static, Cache> {
    CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The bytes of decoded pictures kept from one request to the next; 0 keeps none.
pub fn set_cache_bytes(bytes: usize) {
    let mut c = cache();
    c.cap = bytes;
    c.trim();
}

/// One picture of a request: its address, hashed once, and what the cache has of it.
pub struct Source<'a> {
    url: &'a str,
    seen: OnceLock<(Id, Option<Known>)>,
    pixels: OnceLock<Result<u64, ApiError>>,
}

impl<'a> Source<'a> {
    pub fn new(url: &'a str) -> Source<'a> {
        Source { url, seen: OnceLock::new(), pixels: OnceLock::new() }
    }

    fn seen(&self) -> &(Id, Option<Known>) {
        self.seen.get_or_init(|| {
            let mut h = Sha256::new();
            h.update(self.url.as_bytes());
            let id = (Key128::from_bytes(&h.finish()[..16]), self.url.len());
            let known = cache().get(&id);
            (id, known)
        })
    }

    fn pixels(&self) -> Result<u64, ApiError> {
        let of = || match &self.seen().1 {
            Some(k) => Ok(k.pixels),
            None => pixels_of(self.url),
        };
        self.pixels.get_or_init(of).clone()
    }
}

/// Reads the picture behind an `image_url` address. Only `data:` addresses are taken: the engine never opens a
/// file or a network address a client names.
pub fn load(url: &str) -> Result<Picture, ApiError> {
    let source = Source::new(url);
    match &source.seen().1 {
        Some(k) => Ok(k.picture.clone()),
        None => decode(url).map(|k| keep(source.seen().0, k)),
    }
}

/// Reads the pictures of a request, the new ones `DECODES` at a time. `fatal`: a failure of this one refuses the
/// request, so none behind it is started; those are `None`, and only they.
pub fn load_all(sources: &[&Source], fatal: &[bool]) -> Vec<Option<Result<Picture, ApiError>>> {
    // the new ones, each once
    let mut first: HashMap<Id, usize> = HashMap::new();
    let mut new = Vec::new();
    for (i, s) in sources.iter().enumerate() {
        if let (id, None) = s.seen() {
            first.entry(*id).or_insert_with(|| {
                new.push((i, *id, s.url));
                i
            });
        }
    }
    let read: Vec<OnceLock<Result<Picture, ApiError>>> = sources.iter().map(|_| OnceLock::new()).collect();
    let (next, stop) = (AtomicUsize::new(0), AtomicBool::new(false));
    let work = || {
        while !stop.load(Ordering::SeqCst) {
            let Some(&(i, id, url)) = new.get(next.fetch_add(1, Ordering::SeqCst)) else { break };
            let got = decode(url).map(|k| keep(id, k));
            if got.is_err() && fatal[i] {
                stop.store(true, Ordering::SeqCst);
            }
            let _ = read[i].set(got);
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..DECODES.min(new.len()) {
            scope.spawn(work);
        }
        work();
    });
    let of = |s: &&Source| match s.seen() {
        (_, Some(k)) => Some(Ok(k.picture.clone())),
        (id, None) => read[first[id]].get().cloned(),
    };
    sources.iter().map(of).collect()
}

fn keep(id: Id, known: Known) -> Picture {
    let picture = known.picture.clone();
    cache().put(id, known);
    picture
}

fn decode(url: &str) -> Result<Known, ApiError> {
    let data = data_of(url)?;
    let head = header(&data)?;
    let _turn = Turn::take();
    // A panic in a decoder is the picture's fault like any other failure of it.
    std::panic::catch_unwind(|| prepare(&data, &head))
        .unwrap_or_else(|_| Err("the decoder failed".into()))
        .map(|picture| Known { pixels: head.w as u64 * head.h as u64, picture })
        .map_err(|why| unreadable(&why))
}

/// The limits that count over a whole request, from the headers alone. `sources`: every picture of the request.
pub fn check_request(sources: &[&Source]) -> Result<(), ApiError> {
    if sources.len() > MAX_PICTURES {
        return Err(ApiError::bad(format!(
            "the request has {} pictures; this server reads at most {MAX_PICTURES} in one request",
            sources.len()
        )));
    }
    let mut total = 0;
    for source in sources {
        total += source.pixels()?;
        if total > REQUEST_PIXELS {
            return Err(ApiError::bad(format!(
                "the request's pictures are over {} pixels together; send fewer or smaller ones",
                commas(REQUEST_PIXELS)
            )));
        }
    }
    Ok(())
}

/// Which of the pictures tools returned (`tool`, in prompt order) to leave out, and why, by their headers alone: one
/// that cannot be read, and, oldest first, those that would take the request over its limits. `others`: the request's
/// other pictures. An agent resends every tool result, so these never refuse the whole request.
pub fn tool_picture_notes(tool: &[&Source], others: &[&Source]) -> Vec<(usize, String)> {
    let mut notes = Vec::new();
    let mut count = others.len();
    let mut pixels: u64 = others.iter().filter_map(|s| s.pixels().ok()).sum();
    for (i, source) in tool.iter().enumerate().rev() {
        match source.pixels() {
            Err(e) => notes.push((i, e.message)),
            Ok(p) if count + 1 > MAX_PICTURES || pixels + p > REQUEST_PIXELS => notes.push((i, OVER.into())),
            Ok(p) => (count, pixels) = (count + 1, pixels + p),
        }
    }
    notes.reverse();
    notes
}

/// Image tokens of a `width` x `height` picture: its rows of merged patches, a newline each, start and end.
pub fn span_length(width: u32, height: u32) -> u64 {
    let n = |side: u32| (side as u64 / PATCH).div_ceil(MERGE);
    n(height) * (n(width) + 1) + 2
}

/// The size a `width` x `height` picture is resized to: both sides a multiple of 42, at least `MIN_PIXELS`, within
/// `MAX_TOKENS` positions.
pub fn fit_size(width: u32, height: u32) -> (u32, u32) {
    let cell = PATCH * MERGE;
    let snap = |scale: f64| {
        let side = |s: u32| ((s as f64 * scale / cell as f64).round_ties_even() as u64).max(1) * cell;
        (side(width) as u32, side(height) as u32)
    };
    let pixels = width as u64 * height as u64;
    let mut scale = if pixels < MIN_PIXELS { (MIN_PIXELS as f64 / pixels as f64).powf(0.5) } else { 1.0 };
    let (mut w, mut h) = snap(scale);
    while span_length(w, h) > MAX_TOKENS {
        scale *= 0.95;
        (w, h) = snap(scale);
        if w as u64 == cell && h as u64 == cell {
            break;
        }
    }
    (w, h)
}

fn unreadable(why: &str) -> ApiError {
    ApiError::bad(format!("the image could not be read ({why}); this server reads JPEG, PNG, WEBP, GIF, BMP"))
}

fn commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn pixels_of(url: &str) -> Result<u64, ApiError> {
    let head = header(&data_of(url)?)?;
    Ok(head.w as u64 * head.h as u64)
}

fn data_of(url: &str) -> Result<Vec<u8>, ApiError> {
    if !url.starts_with("data:") {
        return Err(ApiError::bad(DATA_ONLY));
    }
    let bad = |why| ApiError::bad(format!("the image's data: URL could not be read ({why})"));
    let (_, text) = url.split_once(',').ok_or_else(|| bad("list index out of range"))?;
    base64(text).map_err(bad)
}

/// As Python's `base64.b64decode`: other characters are skipped, padding ends the data only where it is due.
fn base64(text: &str) -> Result<Vec<u8>, &'static str> {
    if !text.is_ascii() {
        return Err("string argument should contain only ASCII characters");
    }
    let mut out = Vec::with_capacity(text.len() / 4 * 3 + 3);
    let (mut bits, mut quad, mut pads) = (0u32, 0, 0);
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' if quad >= 2 => {
                pads += 1;
                if quad + pads >= 4 {
                    return Ok(out);
                }
                continue;
            }
            _ => continue,
        };
        pads = 0;
        bits = bits << 6 | v as u32;
        quad = (quad + 1) % 4;
        match quad {
            2 => out.push((bits >> 4) as u8),
            3 => out.push((bits >> 2) as u8),
            0 => out.push(bits as u8),
            _ => {}
        }
    }
    if quad == 0 {
        Ok(out)
    } else {
        Err("incorrect padding")
    }
}

/// At most `DECODES` pictures are in memory as pixels at once.
struct Turn;

static BUSY: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

impl Turn {
    fn take() -> Turn {
        let mut busy = BUSY.0.lock().unwrap_or_else(|e| e.into_inner());
        while *busy >= DECODES {
            busy = BUSY.1.wait(busy).unwrap_or_else(|e| e.into_inner());
        }
        *busy += 1;
        Turn
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        *BUSY.0.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
        BUSY.1.notify_one();
    }
}

fn prepare(data: &[u8], head: &Header) -> Result<Picture, String> {
    let rgb = match head.kind {
        Kind::Jpeg => jpeg(data)?,
        Kind::Png => png(data, head)?,
        Kind::Webp => webp(data, head)?,
        Kind::Gif => gif(data, head)?,
        Kind::Bmp => bmp(data)?,
    };
    let rgb = turn_upright(rgb, orientation(data, head.kind));
    let (w, h) = fit_size(rgb.w, rgb.h);
    let data = if (w, h) == (rgb.w, rgb.h) {
        rgb.data
    } else {
        // Pillow gives up (MemoryError) when the weights of one side would pass 2 GiB, a side of some tens of
        // millions of pixels. It also bounds the time a resize can take.
        for (input, output) in [(rgb.w, w), (rgb.h, h)] {
            if output as usize * Axis::new(input as usize, output as usize).size > i32::MAX as usize / 8 {
                return Err("a side too long to resize".into());
            }
        }
        resize(&rgb, w, h)
    };
    Ok(Picture { rgb: Arc::new(data), w, h, span: span_length(w, h) as u32, key: Default::default() })
}

/// 8-bit RGB rows.
struct Rgb {
    w: u32,
    h: u32,
    data: Vec<u8>,
}

impl Rgb {
    fn new(w: u32, h: u32) -> Result<Rgb, String> {
        Ok(Rgb { w, h, data: zeros(w as usize * h as usize * 3)? })
    }
}

fn zeros(n: usize) -> Result<Vec<u8>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| "out of memory")?;
    v.resize(n, 0);
    Ok(v)
}

/// One channel of a pixel with alpha `a` over white, rounded as Pillow's paste does.
fn over_white(c: u8, a: u8) -> u8 {
    let t = c as u32 * a as u32 + 255 * (255 - a as u32) + 128;
    ((t + (t >> 8)) >> 8) as u8
}

fn le16(d: &[u8], at: usize) -> Option<u32> {
    Some(u16::from_le_bytes(d.get(at..at.checked_add(2)?)?.try_into().ok()?) as u32)
}

fn le24(d: &[u8], at: usize) -> Option<u32> {
    let b = d.get(at..at.checked_add(3)?)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], 0]))
}

fn le32(d: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(d.get(at..at.checked_add(4)?)?.try_into().ok()?))
}

fn be16(d: &[u8], at: usize) -> Option<u32> {
    le16(d, at).map(|v| (v as u16).swap_bytes() as u32)
}

fn be32(d: &[u8], at: usize) -> Option<u32> {
    le32(d, at).map(u32::swap_bytes)
}

// ---------------------------------------------------------------- headers

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Jpeg,
    Png,
    Webp,
    Gif,
    Bmp,
}

struct Header {
    kind: Kind,
    w: u32,
    h: u32,
}

/// Format and size by content, checked against `MAX_PIXELS` (and a JPEG's scans) before anything is decoded.
fn header(d: &[u8]) -> Result<Header, ApiError> {
    let kind = if d.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Kind::Jpeg
    } else if d.starts_with(b"\x89PNG\r\n\x1a\n") {
        Kind::Png
    } else if d.starts_with(b"RIFF") && d.get(8..12) == Some(b"WEBP") {
        Kind::Webp
    } else if d.starts_with(b"GIF87a") || d.starts_with(b"GIF89a") {
        Kind::Gif
    } else if d.starts_with(b"BM") {
        Kind::Bmp
    } else {
        return Err(unreadable("not an image of a known format"));
    };
    let size = match kind {
        Kind::Jpeg => {
            let j = jpeg_walk(d);
            if j.scans > MAX_SCANS {
                return Err(ApiError::bad(format!(
                    "the image is a JPEG of more than {MAX_SCANS} scans, which this server does not read (save it \
                     again as an ordinary JPEG)"
                )));
            }
            j.size
        }
        Kind::Png => (d.get(12..16) == Some(b"IHDR")).then(|| Some((be32(d, 16)?, be32(d, 20)?))).flatten(),
        Kind::Webp => webp_size(d),
        Kind::Gif => gif_open(d).map(|g| (g.w, g.h)),
        Kind::Bmp => bmp_open(d).ok().map(|b| (b.w, b.h)),
    };
    let (w, h) = size.ok_or_else(|| unreadable("a header this server does not know"))?;
    if w as u64 * h as u64 > MAX_PIXELS {
        return Err(ApiError::bad(format!(
            "the image is {w} x {h} pixels; this server reads pictures of at most {} pixels (send it smaller)",
            commas(MAX_PIXELS)
        )));
    }
    if w == 0 || h == 0 {
        return Err(unreadable("the picture has no size"));
    }
    Ok(Header { kind, w, h })
}

// ---------------------------------------------------------------- JPEG

#[derive(Default)]
struct Jpeg<'a> {
    size: Option<(u32, u32)>,
    components: u32,
    huffman: bool,
    scans: usize,
    /// The end marker is there.
    ended: bool,
    exif: Vec<u8>,
    xmp: Option<&'a [u8]>,
}

/// The segments, found the way the decoder finds them; what follows the end marker is not read.
fn jpeg_walk(d: &[u8]) -> Jpeg<'_> {
    let mut j = Jpeg::default();
    let mut at = 2;
    while at + 1 < d.len() {
        let kind = d[at + 1];
        if d[at] != 0xFF || matches!(kind, 0x00 | 0xD0..=0xD7 | 0xFF) {
            at += 1;
            continue;
        }
        match kind {
            0xD9 => {
                j.ended = true;
                break;
            }
            0xD8 | 0x01 => {
                at += 2;
                continue;
            }
            _ => {}
        }
        let Some(size) = be16(d, at + 2).filter(|s| *s >= 2) else { break };
        let end = (at + 2 + size as usize).min(d.len());
        let body = d.get(at + 4..end).unwrap_or_default();
        match kind {
            0xDA => {
                j.scans += 1;
                if j.scans > MAX_SCANS {
                    break;
                }
            }
            0xC0..=0xCF if !matches!(kind, 0xC4 | 0xC8 | 0xCC) && j.scans == 0 => {
                if let (Some(h), Some(w), Some(n)) = (be16(body, 1), be16(body, 3), body.get(5)) {
                    (j.size, j.components, j.huffman) = (Some((w, h)), *n as u32, kind < 0xC8);
                }
            }
            0xE1 if j.scans == 0 => {
                if body.starts_with(b"Exif\0\0") {
                    let from = if j.exif.is_empty() { 0 } else { 6 };
                    j.exif.extend_from_slice(&body[from..]);
                } else if let Some(x) = body.strip_prefix(b"http://ns.adobe.com/xap/1.0/\0") {
                    j.xmp = Some(x);
                }
            }
            _ => {}
        }
        at = end;
    }
    j
}

fn jpeg(d: &[u8]) -> Result<Rgb, String> {
    let j = jpeg_walk(d);
    let (w, h) = j.size.ok_or("no frame")?;
    // Pillow refuses a file that stops before its end marker. A Huffman file also holds at least a bit per block: a
    // short one that names a large frame is refused before the decoder takes memory for it.
    if !j.ended || (j.huffman && (d.len() as u64) * 8 < (w as u64 / 8) * (h as u64 / 8)) {
        return Err(TRUNCATED.into());
    }
    if j.components == 0 || j.components > 4 {
        return Err("unsupported JPEG".into());
    }
    let dec = image::codecs::jpeg::JpegDecoder::new(Cursor::new(d)).map_err(|e| e.to_string())?;
    let (w, h) = dec.dimensions();
    if (w, h) != j.size.unwrap_or_default() {
        return Err("the frame header does not match".into());
    }
    let color = dec.color_type();
    let mut buf = zeros(dec.total_bytes() as usize)?;
    dec.read_image(&mut buf).map_err(|e| e.to_string())?;
    match color {
        ColorType::Rgb8 => Ok(Rgb { w, h, data: buf }),
        ColorType::L8 => {
            let mut out = Rgb::new(w, h)?;
            for (p, v) in out.data.chunks_exact_mut(3).zip(&buf) {
                p.fill(*v);
            }
            Ok(out)
        }
        _ => Err("unsupported JPEG".into()),
    }
}

// ---------------------------------------------------------------- PNG

/// `(type, data)` of each chunk; a chunk the file cuts short is given as far as it goes.
fn png_chunks(d: &[u8]) -> impl Iterator<Item = (&[u8], &[u8])> {
    let mut at = 8;
    std::iter::from_fn(move || {
        let len = be32(d, at)? as usize;
        let kind = d.get(at + 4..at + 8)?;
        let data = &d[at + 8..(at + 8).saturating_add(len).min(d.len())];
        at = at.saturating_add(12).saturating_add(len);
        Some((kind, data))
    })
}

const CRC: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let (mut c, mut k) = (i as u32, 0);
        while k < 8 {
            c = c >> 1 ^ (0xEDB88320 & (c & 1).wrapping_neg());
            k += 1;
        }
        table[i] = c;
        i += 1;
    }
    table
};

fn crc32(parts: [&[u8]; 2]) -> u32 {
    !parts.iter().flat_map(|p| p.iter()).fold(!0, |c, &b| CRC[(c as u8 ^ b) as usize] ^ (c >> 8))
}

fn png_put(out: &mut Vec<u8>, kind: &[u8], body: &[u8]) {
    out.extend((body.len() as u32).to_be_bytes());
    out.extend(kind);
    out.extend(body);
    out.extend(crc32([kind, body]).to_be_bytes());
}

/// The chunks that make the pixels, as a whole file: the decoder here wants an end chunk and whole data chunks, which
/// Pillow does not miss. A wrong checksum refuses the file (Pillow looks only at those before the first IDAT, but then
/// sees damage to the data by zlib's own checksum, which the decoder here does not).
fn png_pixels_only(d: &[u8]) -> Result<Vec<u8>, String> {
    // Pillow takes a palette's tRNS before or after the PLTE, and gives entries past the palette's end to black; the
    // decoder here ignores such a chunk. So the tRNS is written after the PLTE, and the PLTE is made as long.
    let indexed = d.get(25) == Some(&3);
    let alphas = png_chunks(d).take_while(|c| c.0 != b"IDAT").filter(|c| c.0 == b"tRNS").last().filter(|_| indexed);
    let alphas = alphas.map(|c| c.1);
    if alphas.is_some_and(|a| a.len() > 256) {
        return Err("palette index out of range".into());
    }
    let mut out = d[..8].to_vec();
    let mut in_data = false;
    let mut at = 8;
    for (kind, body) in png_chunks(d) {
        if kind == b"IDAT" {
            in_data = true;
        } else if in_data {
            break;
        }
        match be32(d, at + 8 + body.len()) {
            Some(stored) if stored == crc32([kind, body]) => {}
            // The data is cut short.
            None if in_data => {}
            _ => return Err("broken PNG file (a checksum)".into()),
        }
        match (kind, alphas) {
            (b"PLTE", Some(a)) => {
                let mut palette = body.to_vec();
                palette.resize(body.len().max(a.len() * 3), 0);
                png_put(&mut out, kind, &palette);
                png_put(&mut out, b"tRNS", a);
            }
            (b"tRNS", Some(_)) => {}
            (b"IHDR" | b"PLTE" | b"tRNS" | b"IDAT", _) => match d.get(at..at + 12 + body.len()) {
                Some(whole) => out.extend(whole),
                None => png_put(&mut out, kind, body),
            },
            _ => {}
        }
        at += 12 + body.len();
    }
    png_put(&mut out, b"IEND", b"");
    Ok(out)
}

/// The bytes of a zlib stream from a PNG text chunk. The PNG decoder opens such a stream only for an XMP chunk, so it
/// is given a small file with one.
fn inflate(stream: &[u8]) -> Option<Vec<u8>> {
    let mut chunk = b"XML:com.adobe.xmp\0\x01\0\0\0".to_vec();
    chunk.extend(stream);
    let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
    png_put(&mut file, b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0]);
    png_put(&mut file, b"iTXt", &chunk);
    png_put(&mut file, b"IDAT", b"");
    png_put(&mut file, b"IEND", b"");
    image::codecs::png::PngDecoder::new(Cursor::new(file)).ok()?.xmp_metadata().ok()?
}

fn png(d: &[u8], head: &Header) -> Result<Rgb, String> {
    let (bits, color_type) = (*d.get(24).ok_or(TRUNCATED)?, *d.get(25).ok_or(TRUNCATED)?);
    // Deflate expands at most 1032 times: a short file that names a large picture is refused before memory is taken.
    let channels = match color_type {
        2 => 3,
        4 => 2,
        6 => 4,
        _ => 1,
    };
    let raw = head.h as u64 * (head.w as u64 * channels * bits as u64).div_ceil(8);
    let packed: u64 = png_chunks(d).filter(|c| c.0 == b"IDAT").map(|c| c.1.len() as u64).sum();
    if packed * 1032 + 1024 < raw {
        return Err(TRUNCATED.into());
    }
    let file = png_pixels_only(d)?;
    let dec = image::codecs::png::PngDecoder::new(Cursor::new(&file[..])).map_err(|e| e.to_string())?;
    let (w, h) = dec.dimensions();
    if (w, h) != (head.w, head.h) {
        return Err("the header does not match".into());
    }
    let color = dec.color_type();
    let mut buf = zeros(dec.total_bytes() as usize)?;
    dec.read_image(&mut buf).map_err(|e| e.to_string())?;
    let n = color.channel_count() as usize;
    let step = color.bytes_per_pixel() as usize / n;
    // The decoder turns a tRNS key of a grey or RGB picture into alpha; Pillow ignores it there.
    let alpha = matches!(color_type, 3 | 4 | 6) && (n == 2 || n == 4);
    // Pillow's 16-bit grey is clipped to 255 on the way to RGB; every other 16-bit picture keeps its high byte.
    let clip = color_type == 0 && step == 2;
    let size = n * step;
    let pixel = |p: &[u8]| -> [u8; 3] {
        let get = |k: usize| match step {
            1 => p[k],
            _ => {
                let v = u16::from_ne_bytes([p[k * 2], p[k * 2 + 1]]);
                (if clip { v.min(255) } else { v >> 8 }) as u8
            }
        };
        let a = if alpha { get(n - 1) } else { 255 };
        [0, 1, 2].map(|k| over_white(get(if n < 3 { 0 } else { k }), a))
    };
    let pixels = w as usize * h as usize;
    if size < 3 {
        let mut out = Rgb::new(w, h)?;
        for (to, from) in out.data.chunks_exact_mut(3).zip(buf.chunks_exact(size)) {
            to.copy_from_slice(&pixel(from));
        }
        return Ok(out);
    }
    // In place: a pixel of the result is never longer than one of the decoder's.
    for i in 0..pixels {
        let mut from = [0u8; 8];
        from[..size].copy_from_slice(&buf[i * size..][..size]);
        buf[i * 3..][..3].copy_from_slice(&pixel(&from));
    }
    buf.truncate(pixels * 3);
    buf.shrink_to_fit();
    Ok(Rgb { w, h, data: buf })
}

// ---------------------------------------------------------------- WEBP

/// The size a WEBP names, as the Strata service reads it.
fn webp_size(d: &[u8]) -> Option<(u32, u32)> {
    match d.get(12..16)? {
        b"VP8X" if d.len() >= 30 => Some((1 + le24(d, 24)?, 1 + le24(d, 27)?)),
        b"VP8L" if d.len() >= 25 && d[20] == 0x2F => {
            let bits = le32(d, 21)?;
            Some((1 + (bits & 0x3FFF), 1 + ((bits >> 14) & 0x3FFF)))
        }
        b"VP8 " if d.len() >= 30 && d[23..26] == [0x9D, 0x01, 0x2A] => {
            Some((le16(d, 26)? & 0x3FFF, le16(d, 28)? & 0x3FFF))
        }
        _ => None,
    }
}

/// `(type, data, chunk with its header and padding)` of the RIFF chunks in `d`.
fn riff_chunks(d: &[u8]) -> impl Iterator<Item = (&[u8], &[u8], &[u8])> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let kind = d.get(at..at + 4)?;
        let len = le32(d, at + 4)? as usize;
        let data = d.get(at + 8..(at + 8).checked_add(len)?)?;
        let whole = &d[at..(at + 8 + len + (len & 1)).min(d.len())];
        at += 8 + len + (len & 1);
        Some((kind, data, whole))
    })
}

/// A still WEBP: its pixels, three or four bytes each.
fn webp_still(d: &[u8], w: u32, h: u32) -> Result<(Vec<u8>, usize), String> {
    if webp_size(d) != Some((w, h)) {
        return Err("the header does not match".into());
    }
    // libwebp does not miss a profile, EXIF or XMP chunk that the flags promise; the decoder here does.
    let mut file = Cow::Borrowed(d);
    if d.get(12..16) == Some(b"VP8X") && d[20] & 0x2C != 0 {
        file.to_mut()[20] &= !0x2C;
    }
    let dec = image::codecs::webp::WebPDecoder::new(Cursor::new(&file[..])).map_err(|e| e.to_string())?;
    if dec.dimensions() != (w, h) {
        return Err("the header does not match".into());
    }
    let n = dec.color_type().bytes_per_pixel() as usize;
    let mut buf = zeros(dec.total_bytes() as usize)?;
    dec.read_image(&mut buf).map_err(|e| e.to_string())?;
    Ok((buf, n))
}

fn webp(d: &[u8], head: &Header) -> Result<Rgb, String> {
    let (w, h) = (head.w, head.h);
    // libwebp takes only a file that is all there: the RIFF size, and every chunk within it.
    let end = le32(d, 4).map(|n| n as usize + 8).filter(|&n| n <= d.len()).ok_or(TRUNCATED)?;
    let mut at = 12;
    while at + 8 <= end {
        let len = le32(d, at + 4).ok_or(TRUNCATED)? as usize;
        if len > end - at - 8 {
            return Err(TRUNCATED.into());
        }
        at += 8 + len + (len & 1);
    }
    let extended = d.get(12..16) == Some(b"VP8X");
    let flags = if extended { d[20] } else { 0 };
    if flags & 2 == 0 {
        let (mut buf, n) = webp_still(d, w, h)?;
        if n == 4 {
            for i in 0..w as usize * h as usize {
                let a = buf[i * 4 + 3];
                for k in 0..3 {
                    buf[i * 3 + k] = over_white(buf[i * 4 + k], a);
                }
            }
            buf.truncate(w as usize * h as usize * 3);
            buf.shrink_to_fit();
        }
        return Ok(Rgb { w, h, data: buf });
    }
    // Animated: the first frame on a clear canvas, as libwebp's animation decoder (which Pillow uses) builds it. The
    // frame is wrapped as a still file of its own.
    let frame = riff_chunks(&d[12..]).find(|c| c.0 == b"ANMF").ok_or("no frame")?.1;
    let at = |i| le24(frame, i).ok_or(TRUNCATED);
    let (x, y, fw, fh) = (at(0)? * 2, at(3)? * 2, at(6)? + 1, at(9)? + 1);
    if x as u64 + fw as u64 > w as u64 || y as u64 + fh as u64 > h as u64 {
        return Err("a frame outside the picture".into());
    }
    let parts: Vec<_> = riff_chunks(frame.get(16..).ok_or(TRUNCATED)?).collect();
    let mut body = Vec::new();
    if let Some(alpha) = parts.iter().find(|c| c.0 == b"ALPH") {
        body.extend_from_slice(b"VP8X\x0a\0\0\0\x10\0\0\0");
        body.extend_from_slice(&(fw - 1).to_le_bytes()[..3]);
        body.extend_from_slice(&(fh - 1).to_le_bytes()[..3]);
        body.extend_from_slice(alpha.2);
    }
    let picture = parts.iter().find(|c| c.0 == b"VP8 " || c.0 == b"VP8L").ok_or("no frame")?;
    body.extend_from_slice(picture.2);
    let mut file = b"RIFF".to_vec();
    file.extend_from_slice(&(body.len() as u32 + 4).to_le_bytes());
    file.extend_from_slice(b"WEBP");
    file.extend_from_slice(&body);
    let (buf, n) = webp_still(&file, fw, fh)?;
    let mut out = Rgb::new(w, h)?;
    let see_through = flags & 0x10 != 0;
    if see_through {
        out.data.fill(255);
    }
    for row in 0..fh as usize {
        for col in 0..fw as usize {
            let p = &buf[(row * fw as usize + col) * n..][..n];
            let a = if n == 4 && see_through { p[3] } else { 255 };
            let to = ((y as usize + row) * w as usize + x as usize + col) * 3;
            for k in 0..3 {
                out.data[to + k] = over_white(p[k], a);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- GIF

struct Gif<'a> {
    /// The screen, grown to hold the first frame.
    w: u32,
    h: u32,
    /// `None`: the indices are grey levels.
    palette: Option<&'a [u8]>,
    transparent: Option<u8>,
    /// Left, top, width, height of the first frame.
    frame: [u32; 4],
    interlaced: bool,
    /// From the LZW code size on.
    data: &'a [u8],
}

/// The next sub-block; `None` for the terminator and at the end of the file.
fn sub_block<'a>(d: &'a [u8], at: &mut usize) -> Option<&'a [u8]> {
    let len = *d.get(*at)? as usize;
    *at += 1;
    let block = &d[(*at).min(d.len())..(*at + len).min(d.len())];
    *at += len;
    (len > 0).then_some(block)
}

/// Everything up to the first frame's pixels, read as Pillow reads it.
fn gif_open(d: &[u8]) -> Option<Gif<'_>> {
    let (sw, sh, flags) = (le16(d, 6)?, le16(d, 8)?, *d.get(10)?);
    let mut at = 13;
    // A palette that says index i is grey i is no palette.
    let palette_at = |at: &mut usize, flags: u8| {
        let len = 3 << ((flags & 7) + 1);
        let p = &d[(*at).min(d.len())..(*at + len).min(d.len())];
        *at += len;
        (!p.chunks(3).enumerate().all(|(i, c)| c.iter().all(|&v| v as usize == i))).then_some(p)
    };
    let global = if flags & 128 != 0 { palette_at(&mut at, flags) } else { None };
    let mut transparent = None;
    loop {
        let c = *d.get(at)?;
        at += 1;
        match c {
            b';' => return None,
            b'!' => {
                let label = *d.get(at)?;
                at += 1;
                let block = sub_block(d, &mut at);
                if label == 249 {
                    if let Some(b) = block {
                        if b.first()? & 1 != 0 {
                            transparent = Some(*b.get(3)?);
                        }
                    }
                }
                if label != 254 || block.is_some() {
                    while sub_block(d, &mut at).is_some() {}
                }
            }
            b',' => {
                let frame = [le16(d, at)?, le16(d, at + 2)?, le16(d, at + 4)?, le16(d, at + 6)?];
                let flags = *d.get(at + 8)?;
                at += 9;
                let palette = if flags & 128 != 0 { palette_at(&mut at, flags) } else { global };
                return Some(Gif {
                    w: sw.max(frame[0] + frame[2]),
                    h: sh.max(frame[1] + frame[3]),
                    palette,
                    transparent,
                    frame,
                    interlaced: flags & 64 != 0,
                    data: d.get(at..)?,
                });
            }
            _ => {}
        }
    }
}

/// Fills the frame's `out.len()` indices. As in Pillow, an end code before that is a file cut short.
fn lzw(data: &[u8], out: &mut [u8]) -> Result<(), &'static str> {
    let bits = *data.first().ok_or(TRUNCATED)? as u32;
    if bits > 11 {
        return Err("a broken GIF");
    }
    let clear = 1usize << bits;
    let (mut prefix, mut suffix) = ([0u16; 4096], [0u8; 4096]);
    let mut stack = [0u8; 4097];
    let (mut size, mut next, mut old, mut first) = (bits + 1, clear + 2, None, 0u8);
    let (mut at, mut left) = (1, 0usize);
    let (mut word, mut have) = (0u32, 0u32);
    let mut done = 0;
    while done < out.len() {
        while have < size {
            if left == 0 {
                // Pillow reads nothing of a sub-block that is not all there.
                left = *data.get(at).ok_or(TRUNCATED)? as usize;
                at += 1;
                if at + left > data.len() {
                    return Err(TRUNCATED);
                }
                continue;
            }
            word |= (data[at] as u32) << have;
            at += 1;
            left -= 1;
            have += 8;
        }
        let code = (word & ((1 << size) - 1)) as usize;
        word >>= size;
        have -= size;
        if code == clear {
            (size, next, old) = (bits + 1, clear + 2, None);
            continue;
        }
        if code == clear + 1 {
            return Err(TRUNCATED);
        }
        let Some(before) = old else {
            if code > clear {
                return Err("a broken GIF");
            }
            first = code as u8;
            out[done] = first;
            done += 1;
            old = Some(code);
            continue;
        };
        if code > next {
            return Err("a broken GIF");
        }
        let mut top = 0;
        let mut c = code;
        if code == next {
            stack[0] = first;
            top = 1;
            c = before;
        }
        while c >= clear {
            stack[top] = suffix[c];
            top += 1;
            c = prefix[c] as usize;
            if top > 4096 {
                return Err("a broken GIF");
            }
        }
        first = c as u8;
        stack[top] = first;
        for &v in stack[..=top].iter().rev() {
            if done == out.len() {
                break;
            }
            out[done] = v;
            done += 1;
        }
        if next < 4096 {
            (prefix[next], suffix[next]) = (before as u16, first);
            next += 1;
            if next == 1 << size && size < 12 {
                size += 1;
            }
        }
        old = Some(code);
    }
    Ok(())
}

fn gif(d: &[u8], head: &Header) -> Result<Rgb, String> {
    let g = gif_open(d).ok_or(TRUNCATED)?;
    let [left, top, fw, fh] = g.frame.map(|v| v as usize);
    if fw == 0 || fh == 0 {
        return Err("an empty frame".into());
    }
    let (w, h) = (head.w as usize, head.h as usize);
    let mut indices = zeros(w * h)?;
    indices.fill(g.transparent.unwrap_or(0));
    let mut pixels = zeros(fw * fh)?;
    lzw(g.data, &mut pixels)?;
    let rows: Vec<usize> = if g.interlaced {
        [(0, 8), (4, 8), (2, 4), (1, 2)].iter().flat_map(|&(a, s)| (a..fh).step_by(s)).collect()
    } else {
        (0..fh).collect()
    };
    for (line, row) in pixels.chunks_exact(fw).zip(rows) {
        indices[(top + row) * w + left..][..fw].copy_from_slice(line);
    }
    let mut out = Rgb::new(head.w, head.h)?;
    for (p, &i) in out.data.chunks_exact_mut(3).zip(&indices) {
        match g.palette {
            // Pillow composites a transparent index only where the picture has a palette.
            Some(_) if g.transparent == Some(i) => p.fill(255),
            Some(pal) => p.copy_from_slice(pal.get(i as usize * 3..i as usize * 3 + 3).unwrap_or(&[0; 3])),
            None => p.fill(i),
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- BMP

#[derive(Default)]
struct Bmp<'a> {
    w: u32,
    h: u32,
    top_down: bool,
    bits: u32,
    compression: u32,
    /// Where the pixel data starts.
    offset: usize,
    /// Byte order of a direct-colour pixel, or of the palette's use: "1", "L", "P" or "".
    mode: &'static str,
    palette: &'a [u8],
    entry: usize,
}

/// The headers, as Pillow's BmpImagePlugin reads them.
fn bmp_open(d: &[u8]) -> Result<Bmp<'_>, &'static str> {
    let mut b = Bmp::default();
    b.offset = le32(d, 10).ok_or(TRUNCATED)? as usize;
    let size = le32(d, 14).ok_or(TRUNCATED)? as usize;
    if !matches!(size, 12 | 40 | 52 | 56 | 64 | 108 | 124) {
        return Err("unsupported BMP header");
    }
    let hd = d.get(18..14 + size).ok_or(TRUNCATED)?;
    let u16_at = |i| le16(hd, i).ok_or(TRUNCATED);
    let u32_at = |i| le32(hd, i).ok_or(TRUNCATED);
    let mut at = 14 + size;
    let mut colors = 0u64;
    let mut masks = [0u32; 4];
    b.entry = 4;
    if size == 12 {
        (b.w, b.h, b.bits, b.entry) = (u16_at(0)?, u16_at(2)?, u16_at(6)?, 3);
    } else {
        b.top_down = hd[7] == 0xFF;
        b.w = u32_at(0)?;
        b.h = if b.top_down { u32_at(4)?.wrapping_neg() } else { u32_at(4)? };
        (b.bits, b.compression, colors) = (u16_at(10)?, u32_at(12)?, u32_at(28)? as u64);
        if b.compression == 3 {
            if hd.len() >= 48 {
                for (i, m) in masks.iter_mut().enumerate().take(if hd.len() >= 52 { 4 } else { 3 }) {
                    *m = u32_at(36 + i * 4)?;
                }
            } else {
                for m in masks.iter_mut().take(3) {
                    *m = le32(d, at).ok_or(TRUNCATED)?;
                    at += 4;
                }
            }
        }
    }
    if !matches!(b.bits, 1 | 4 | 8 | 16 | 24 | 32) {
        return Err("unsupported BMP pixel depth");
    }
    if colors == 0 {
        colors = 1 << b.bits;
    }
    if b.offset == 14 + size && b.bits <= 8 {
        b.offset += b.entry * colors as usize;
    }
    b.mode = match b.bits {
        16 => "BGR;15",
        24 => "BGR",
        32 => "BGRX",
        _ => "P",
    };
    match b.compression {
        0..=2 => {}
        3 => {
            b.mode = match (b.bits, masks) {
                (32, [0xFF0000, 0xFF00, 0xFF, 0]) => "BGRX",
                (32, [0xFF000000, 0xFF0000, 0xFF00, 0]) => "XBGR",
                (32, [0xFF000000, 0xFF00, 0xFF, 0]) => "BGXR",
                (32, [0xFF000000, 0xFF0000, 0xFF00, 0xFF]) => "ABGR",
                (32, [0xFF, 0xFF00, 0xFF0000, 0xFF000000]) => "RGBA",
                (32, [0xFF0000, 0xFF00, 0xFF, 0xFF000000]) => "BGRA",
                (32, [0xFF000000, 0xFF00, 0xFF, 0xFF0000]) => "BGAR",
                (32, [0, 0, 0, 0]) => "BGRA",
                (24, [0xFF0000, 0xFF00, 0xFF, _]) => "BGR",
                (16, [0xF800, 0x7E0, 0x1F, _]) => "BGR;16",
                (16, [0x7C00, 0x3E0, 0x1F, _]) => "BGR;15",
                _ => return Err("unsupported BMP bitfields layout"),
            }
        }
        _ => return Err("unsupported BMP compression"),
    }
    if b.bits <= 8 {
        if colors > 65536 {
            return Err("unsupported BMP palette size");
        }
        let from = at.min(d.len());
        b.palette = &d[from..(from + b.entry * colors as usize).min(d.len())];
        let grey = (0..colors as usize).all(|i| {
            let v = if colors == 2 { [0, 255][i] } else { i as u8 };
            b.palette.get(i * b.entry..i * b.entry + 3) == Some(&[v; 3][..])
        });
        b.mode = match grey {
            true if colors == 2 => "1",
            true => "L",
            // Pillow refuses a palette of over 256 entries read, whatever number the header names.
            false if b.palette.len() / b.entry <= 256 => "P",
            false => return Err("unsupported BMP palette size"),
        };
        at = from + b.palette.len();
    }
    if b.offset == 0 {
        b.offset = at;
    }
    Ok(b)
}

/// Pillow's RLE4 / RLE8 reader: one index per byte, `len` of them.
fn bmp_rle(d: &[u8], mut at: usize, w: usize, len: usize, rle4: bool) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::new();
    out.try_reserve_exact(len + 512).map_err(|_| "out of memory")?;
    let mut x = 0;
    while out.len() < len {
        let (Some(&n), Some(&byte)) = (d.get(at), d.get(at + 1)) else { break };
        at += 2;
        if n > 0 {
            let count = (n as usize).min(w.saturating_sub(x));
            for i in 0..count {
                out.push(match (rle4, i % 2) {
                    (false, _) => byte,
                    (true, 0) => byte >> 4,
                    (true, _) => byte & 15,
                });
            }
            x += count;
        } else if byte == 0 {
            out.resize(out.len().next_multiple_of(w), 0);
            x = 0;
        } else if byte == 1 {
            break;
        } else if byte == 2 {
            let (Some(&right), Some(&up)) = (d.get(at), d.get(at + 1)) else { break };
            at += 2;
            let skip = (right as usize + up as usize * w).min(len - out.len());
            out.resize(out.len() + skip, 0);
            x = out.len() % w;
        } else {
            let bytes = if rle4 { byte as usize / 2 } else { byte as usize };
            let read = &d[at.min(d.len())..(at + bytes).min(d.len())];
            at += read.len();
            if rle4 {
                out.extend(read.iter().flat_map(|&v| [v >> 4, v & 15]));
            } else {
                out.extend_from_slice(read);
            }
            if read.len() < bytes {
                break;
            }
            x += byte as usize;
            at += at % 2;
        }
    }
    if out.len() < len {
        return Err(TRUNCATED.into());
    }
    Ok(out)
}

fn bmp(d: &[u8]) -> Result<Rgb, String> {
    let b = bmp_open(d)?;
    let (w, h) = (b.w as usize, b.h as usize);
    let indexed = matches!(b.mode, "1" | "L" | "P");
    let index_bits = match b.mode {
        "1" => 1,
        "L" => 8,
        _ => b.bits as usize,
    };
    let rle = match b.compression {
        1 | 2 if b.mode == "L" || b.mode == "P" => Some(bmp_rle(d, b.offset, w, w * h, b.compression == 2)?),
        1 | 2 => return Err("unsupported BMP compression".into()),
        _ => None,
    };
    let stride = (w * b.bits as usize).div_ceil(32) * 4;
    let line = if indexed { (w * index_bits).div_ceil(8) } else { w * b.bits as usize / 8 };
    if rle.is_none() {
        if line > stride {
            return Err("unsupported BMP layout".into());
        }
        // The last row needs no padding. Checked before the picture takes memory.
        if (b.offset as u64) + (h as u64 - 1) * stride as u64 + line as u64 > d.len() as u64 {
            return Err(TRUNCATED.into());
        }
    }
    let mut out = Rgb::new(b.w, b.h)?;
    for row in 0..h {
        let y = if b.top_down { row } else { h - 1 - row };
        let to = &mut out.data[y * w * 3..][..w * 3];
        let from = match &rle {
            Some(v) => &v[row * w..][..w],
            None => &d[b.offset + row * stride..][..line],
        };
        for (x, p) in to.chunks_exact_mut(3).enumerate() {
            if indexed {
                let i = if rle.is_some() {
                    from[x]
                } else {
                    let bit = x * index_bits;
                    from[bit / 8] >> (8 - index_bits - bit % 8) & (0xFF >> (8 - index_bits))
                };
                match b.mode {
                    "1" => p.fill(i * 255),
                    "L" => p.fill(i),
                    // Whole entries only: a palette the file cuts short has no partial one.
                    _ => match b.palette.get(i as usize * b.entry..(i as usize + 1) * b.entry) {
                        Some(c) => p.copy_from_slice(&[c[2], c[1], c[0]]),
                        None => p.fill(0),
                    },
                }
            } else if b.bits == 16 {
                let v = u16::from_le_bytes([from[x * 2], from[x * 2 + 1]]) as u32;
                let (r, g, gmax) = if b.mode == "BGR;16" { (v >> 11, v >> 5 & 63, 63) } else { (v >> 10 & 31, v >> 5 & 31, 31) };
                p.copy_from_slice(&[(r * 255 / 31) as u8, (g * 255 / gmax) as u8, ((v & 31) * 255 / 31) as u8]);
            } else {
                let px = &from[x * (b.bits as usize / 8)..];
                let mut c = [0, 0, 0, 255];
                for (k, name) in b.mode.bytes().enumerate() {
                    match name {
                        b'R' => c[0] = px[k],
                        b'G' => c[1] = px[k],
                        b'B' => c[2] = px[k],
                        b'A' => c[3] = px[k],
                        _ => {}
                    }
                }
                p.copy_from_slice(&[over_white(c[0], c[3]), over_white(c[1], c[3]), over_white(c[2], c[3])]);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- orientation

/// The orientation tag of an EXIF block: `None` without the tag, `Some(1)` for a value that turns nothing.
fn exif_orientation(mut d: &[u8]) -> Option<u32> {
    while let Some(rest) = d.strip_prefix(b"Exif\0\0") {
        d = rest;
    }
    let big = match d.get(..4)? {
        b"II*\0" | b"II\0*" => false,
        b"MM\0*" | b"MM*\0" => true,
        // A block Pillow cannot read turns nothing, and keeps it from looking at XMP.
        _ => return Some(1),
    };
    let u16_at = |i| if big { be16(d, i) } else { le16(d, i) };
    let u32_at = |i| if big { be32(d, i) } else { le32(d, i) };
    // A header too short to name the directory: as unreadable.
    let Some(ifd) = u32_at(4).map(|v| v as usize) else { return Some(1) };
    let mut found = None;
    for i in 0..u16_at(ifd)? as usize {
        let at = ifd.checked_add(2 + i * 12)?;
        // Pillow stops at an entry or a value the block cuts short, and keeps what it has.
        if d.get(at..at.checked_add(12)?).is_none() {
            break;
        }
        let (tag, kind, count) = (u16_at(at)?, u16_at(at + 2)?, u32_at(at + 4)?);
        let unit: u64 = match kind {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 | 16 => 8,
            _ => continue,
        };
        let size = unit * count as u64;
        let value_at = if size > 4 { u32_at(at + 8)? as usize } else { at + 8 };
        if size > 4 && (value_at as u64 + size) > d.len() as u64 {
            break;
        }
        if tag != 0x0112 || count == 0 {
            continue;
        }
        let pair = || Some((u32_at(value_at)?, u32_at(value_at + 4)?));
        let wide = || pair().map(|(a, b)| if big { (a as u64) << 32 | b as u64 } else { (b as u64) << 32 | a as u64 });
        // A number that is a whole one counts as that number; bytes and text turn nothing.
        let whole = |v: f64| if v.fract() == 0.0 && (0.0..=8.0).contains(&v) { v as u32 } else { 1 };
        let value = match kind {
            6 => d.get(value_at).map(|&v| v as u32),
            3 | 8 => u16_at(value_at),
            4 | 9 | 13 => u32_at(value_at),
            5 | 10 => pair().map(|(n, m)| if m != 0 && n % m == 0 { n / m } else { 1 }),
            11 => u32_at(value_at).map(|v| whole(f32::from_bits(v) as f64)),
            12 => wide().map(|v| whole(f64::from_bits(v))),
            16 => wide().map(|v| v.min(9) as u32),
            _ => Some(1),
        };
        found = value.or(found);
    }
    found
}

fn xmp_orientation(x: &[u8]) -> Option<u32> {
    let tag = b"tiff:Orientation";
    x.windows(tag.len()).enumerate().filter(|(_, w)| w == tag).find_map(|(i, _)| {
        let rest = &x[i + tag.len()..];
        let digit = rest.strip_prefix(b"=\"").or_else(|| rest.strip_prefix(b">"))?.first()?;
        digit.is_ascii_digit().then(|| (digit - b'0') as u32)
    })
}

/// A PNG text chunk's keyword, its text, and whether that is a zlib stream.
fn png_text<'a>(kind: &[u8], d: &'a [u8]) -> Option<(&'a [u8], &'a [u8], bool)> {
    let zero = d.iter().position(|&c| c == 0)?;
    let (key, mut rest) = (&d[..zero], &d[zero + 1..]);
    match kind {
        b"tEXt" => Some((key, rest, false)),
        b"zTXt" if rest.first() == Some(&0) => Some((key, &rest[1..], true)),
        b"iTXt" => {
            let packed = match rest.get(..2)? {
                [0, _] => false,
                [1, 0] => true,
                _ => return None,
            };
            rest = &rest[2..];
            for _ in 0..2 {
                rest = &rest[rest.iter().position(|&c| c == 0)? + 1..];
            }
            Some((key, rest, packed))
        }
        _ => None,
    }
}

/// EXIF Orientation, else XMP's, found where Pillow looks for them.
fn orientation(d: &[u8], kind: Kind) -> u32 {
    let (mut exif, mut xmp): (Cow<[u8]>, Option<Cow<[u8]>>) = (Cow::default(), None);
    match kind {
        Kind::Jpeg => {
            let j = jpeg_walk(d);
            (exif, xmp) = (j.exif.into(), j.xmp.map(Cow::from));
        }
        Kind::Png => {
            // The last chunk of each name; only those are unpacked.
            let (mut block, mut packet, mut profile) = (None, None, None);
            for (kind, body) in png_chunks(d) {
                if kind == b"eXIf" {
                    block = Some((body, false));
                }
                match png_text(kind, body) {
                    Some((b"exif", v, packed)) => block = Some((v, packed)),
                    Some((b"XML:com.adobe.xmp", v, packed)) => packet = Some((v, packed)),
                    Some((b"Raw profile type exif", v, packed)) => profile = Some((v, packed)),
                    _ => {}
                }
            }
            let open = |(v, packed): (_, bool)| if packed { inflate(v).unwrap_or_default().into() } else { Cow::from(v) };
            exif = block.map(open).unwrap_or_default();
            xmp = packet.map(open);
            if exif.is_empty() {
                // ImageMagick's form: three lines, then hex.
                let profile: Cow<[u8]> = profile.map(open).unwrap_or_default();
                let hex: Vec<u8> = profile.split(|&c| c == b'\n').skip(3).flatten().copied().collect();
                exif = hex
                    .chunks_exact(2)
                    .filter_map(|p| u8::from_str_radix(std::str::from_utf8(p).ok()?, 16).ok())
                    .collect::<Vec<u8>>()
                    .into();
            }
        }
        Kind::Webp => {
            // As libwebp: the first chunk within the file's named size, and only one the flags promise.
            if d.get(12..16) == Some(b"VP8X") {
                let flags = d.get(20).copied().unwrap_or(0);
                let end = le32(d, 4).map_or(0, |n| (n as usize).saturating_add(8).min(d.len()));
                for (kind, body, _) in riff_chunks(d.get(12..end).unwrap_or_default()) {
                    match kind {
                        b"EXIF" if flags & 8 != 0 && exif.is_empty() => exif = body.into(),
                        b"XMP " if flags & 4 != 0 && xmp.is_none() => xmp = Some(body.into()),
                        _ => {}
                    }
                }
            }
        }
        Kind::Gif | Kind::Bmp => {}
    }
    exif_orientation(&exif).or_else(|| xmp.and_then(|x| xmp_orientation(&x))).unwrap_or(1)
}

fn turn_upright(src: Rgb, orientation: u32) -> Rgb {
    if !(2..=8).contains(&orientation) {
        return src;
    }
    let (w, h) = (src.w as usize, src.h as usize);
    let (nw, nh) = if orientation >= 5 { (h, w) } else { (w, h) };
    let mut out = vec![0; src.data.len()];
    for y in 0..nh {
        for x in 0..nw {
            let (sx, sy) = match orientation {
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                _ => (w - 1 - y, x),
            };
            out[(y * nw + x) * 3..][..3].copy_from_slice(&src.data[(sy * w + sx) * 3..][..3]);
        }
    }
    Rgb { w: nw as u32, h: nh as u32, data: out }
}

// ---------------------------------------------------------------- resize

/// Pillow's Lanczos resampling in its fixed point for 8-bit pictures (`src/libImaging/Resample.c`).
const PRECISION: u32 = 32 - 8 - 2;

struct Axis {
    input: usize,
    scale: f64,
    filterscale: f64,
    /// Most weights one output position has.
    size: usize,
}

impl Axis {
    fn new(input: usize, output: usize) -> Axis {
        let scale = input as f64 / output as f64;
        let filterscale = scale.max(1.0);
        Axis { input, scale, filterscale, size: (3.0 * filterscale).ceil() as usize * 2 + 1 }
    }

    /// The weights of output position `i` (replacing `k`) and the first input position they apply to.
    fn weights(&self, i: usize, k: &mut Vec<i32>) -> usize {
        fn sinc(x: f64) -> f64 {
            if x == 0.0 {
                return 1.0;
            }
            let x = x * std::f64::consts::PI;
            x.sin() / x
        }
        let lanczos = |x: f64| if (-3.0..3.0).contains(&x) { sinc(x) * sinc(x / 3.0) } else { 0.0 };
        let support = 3.0 * self.filterscale;
        let center = (i as f64 + 0.5) * self.scale;
        let step = 1.0 / self.filterscale;
        let min = ((center - support + 0.5) as i64).max(0) as usize;
        let max = ((center + support + 0.5) as usize).min(self.input);
        let weights: Vec<f64> = (min..max).map(|x| lanczos((x as f64 - center + 0.5) * step)).collect();
        let sum: f64 = weights.iter().fold(0.0, |a, w| a + w);
        k.clear();
        k.extend(weights.iter().map(|&w| {
            let w = if sum != 0.0 { w / sum } else { w };
            let v = w * (1 << PRECISION) as f64;
            (if w < 0.0 { -0.5 + v } else { 0.5 + v }) as i32
        }));
        min
    }
}

fn clip(v: i32) -> u8 {
    (v >> PRECISION).clamp(0, 255) as u8
}

/// One output pixel of the horizontal pass.
fn across(row: &[u8], min: usize, k: &[i32], out: &mut [u8]) {
    let mut sum = [1 << (PRECISION - 1); 3];
    for (p, &w) in row[min * 3..].chunks_exact(3).zip(k) {
        for c in 0..3 {
            sum[c] += p[c] as i32 * w;
        }
    }
    out.copy_from_slice(&sum.map(clip));
}

/// The vertical pass: `rows(i)` is row `i` of the horizontal pass, asked for in rising order of the first one needed.
fn down<'a>(input: usize, out_h: usize, line: usize, out: &mut [u8], mut rows: impl FnMut(usize, &mut [i32], i32) + 'a) {
    let axis = Axis::new(input, out_h);
    let mut k = Vec::new();
    let mut sum = vec![0i32; line];
    for (i, to) in out.chunks_exact_mut(line).enumerate() {
        let min = axis.weights(i, &mut k);
        sum.fill(1 << (PRECISION - 1));
        for (j, &w) in k.iter().enumerate() {
            rows(min + j, &mut sum, w);
        }
        for (o, &s) in to.iter_mut().zip(&sum) {
            *o = clip(s);
        }
    }
}

fn add(sum: &mut [i32], row: &[u8], w: i32) {
    for (s, &p) in sum.iter_mut().zip(row) {
        *s += p as i32 * w;
    }
}

fn resize(src: &Rgb, nw: u32, nh: u32) -> Vec<u8> {
    let (w, h) = (src.w as usize, src.h as usize);
    let (nw, nh) = (nw as usize, nh as usize);
    let line = nw * 3;
    let mut out = vec![0; line * nh];
    let across_axis = Axis::new(w, nw);
    let mut k = Vec::new();
    let table_of = |k: &mut Vec<i32>| (0..nw).map(|x| (across_axis.weights(x, k), k.clone())).collect::<Vec<_>>();
    // Pillow 12 shrinks a very tall picture's height first; the rounding shows it.
    if w != nw && nh < h && h > 100 * w {
        let mut short = vec![0; w * 3 * nh];
        down(h, nh, w * 3, &mut short, |y, sum, weight| add(sum, &src.data[y * w * 3..][..w * 3], weight));
        let table = table_of(&mut k);
        for (row, to) in short.chunks_exact(w * 3).zip(out.chunks_exact_mut(line)) {
            for (o, (min, k)) in to.chunks_exact_mut(3).zip(&table) {
                across(row, *min, k, o);
            }
        }
        return out;
    }
    // A table of the horizontal weights, unless the picture is so wide (and so has so few rows) that the table would
    // be large: then every row is made first, column by column.
    let wide = w != nw && nw * across_axis.size > 1 << 23;
    let mut table = Vec::new();
    let mut whole = Vec::new();
    if wide {
        whole = vec![0; line * h];
        for x in 0..nw {
            let min = across_axis.weights(x, &mut k);
            for y in 0..h {
                across(&src.data[y * w * 3..][..w * 3], min, &k, &mut whole[y * line + x * 3..][..3]);
            }
        }
    } else if w != nw {
        table = table_of(&mut k);
    }
    let make = |y: usize, to: &mut [u8]| {
        let row = &src.data[y * w * 3..][..w * 3];
        for (o, (min, k)) in to.chunks_exact_mut(3).zip(&table) {
            across(row, *min, k, o);
        }
    };
    if h == nh {
        for (y, to) in out.chunks_exact_mut(line).enumerate() {
            match (wide, w == nw) {
                (true, _) => to.copy_from_slice(&whole[y * line..][..line]),
                (_, true) => to.copy_from_slice(&src.data[y * line..][..line]),
                _ => make(y, to),
            }
        }
    } else if wide || w == nw {
        let rows = if wide { &whole } else { &src.data };
        down(h, nh, line, &mut out, |y, sum, weight| add(sum, &rows[y * line..][..line], weight));
    } else {
        // Only the rows one output row reads are kept.
        let size = Axis::new(h, nh).size.min(h);
        let mut ring = vec![0; size * line];
        let mut held = vec![usize::MAX; size];
        down(h, nh, line, &mut out, |y, sum, weight| {
            let slot = y % size;
            let to = &mut ring[slot * line..][..line];
            if held[slot] != y {
                make(y, to);
                held[slot] = y;
            }
            add(sum, to, weight);
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn known(bytes: usize) -> Known {
        Known { pixels: 1, picture: Picture { rgb: Arc::new(vec![0; bytes]), w: 1, h: 1, span: 1, key: Default::default() } }
    }

    #[test]
    fn the_cache_stays_under_its_cap_and_drops_the_longest_unused() {
        let id = |n| (Key128(n, 0), 9);
        let mut c = Cache::new(100);
        c.put(id(1), known(40));
        c.put(id(2), known(40));
        assert!(c.get(&id(1)).is_some());
        c.put(id(3), known(40));
        assert!(c.get(&id(2)).is_none() && c.get(&id(1)).is_some() && c.get(&id(3)).is_some());
        assert_eq!(c.bytes, 80);
        // the same one again counts once, one over the cap is not kept and pushes nothing out
        c.put(id(3), known(40));
        c.put(id(4), known(101));
        assert_eq!((c.bytes, c.map.len()), (80, 2));
        c.cap = 0;
        c.trim();
        assert_eq!((c.bytes, c.map.len()), (0, 0));
    }
}
