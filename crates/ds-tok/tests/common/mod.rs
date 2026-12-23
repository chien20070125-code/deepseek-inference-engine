//! Test helpers: fixture readers (the formats are those read here) and a tiny private GGUF
//! header reader for the #[ignore] tests that use the real model files.
//!
//! Only the DeepSeek vocabulary is shipped as a fixture (1.9 MB). The two Qwen vocabularies (248,320 tokens,
//! 247,587 merges each) would not fit the 3 MB fixture budget, so the tests that need them read the GGUF header.
#![allow(dead_code)]

use ds_tok::{byte_to_char, Tokenizer, TokenizerConfig};
use std::fs;
use std::io::{Read, Seek, SeekFrom};

pub fn fixture(name: &str) -> Vec<u8> {
    let p = format!("{}/fixtures/{}", env!("CARGO_MANIFEST_DIR"), name);
    fs::read(&p).unwrap_or_else(|e| panic!("cannot read fixture {p}: {e}"))
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        s
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn u24(&mut self) -> u32 {
        let t = self.take(3);
        t[0] as u32 | (t[1] as u32) << 8 | (t[2] as u32) << 16
    }
    fn leb(&mut self) -> usize {
        let mut v = 0usize;
        let mut s = 0;
        loop {
            let b = self.u8();
            v |= ((b & 0x7F) as usize) << s;
            if b & 0x80 == 0 {
                return v;
            }
            s += 7;
        }
    }
}

/// A vocabulary in the form the constructor takes it.
pub struct Vocab {
    pub tokens: Vec<Vec<u8>>,
    pub types: Vec<i32>,
    pub merge_ids: Vec<(u32, u32)>,
    pub cfg: TokenizerConfig,
}

impl Vocab {
    pub fn tokenizer(&self) -> Tokenizer {
        Tokenizer::from_merge_ids(&self.tokens, &self.types, &self.merge_ids, &self.cfg).expect("vocabulary builds")
    }
}

fn json_field<'a>(j: &'a str, key: &str) -> &'a str {
    let k = format!("\"{key}\": ");
    let i = j.find(&k).unwrap_or_else(|| panic!("no {key} in {j}")) + k.len();
    let rest = &j[i..];
    let end = rest.find(|c| c == ',' || c == '}').unwrap();
    rest[..end].trim().trim_matches('"')
}

/// Load a `.dstk` fixture.
pub fn load_dstk(name: &str) -> Vocab {
    let data = fixture(name);
    let mut c = Cur { b: &data, p: 0 };
    assert_eq!(c.take(4), b"DSTK");
    assert_eq!(c.u32(), 1);
    let jl = c.u32() as usize;
    let j = std::str::from_utf8(c.take(jl)).unwrap().to_string();
    let n = c.u32() as usize;
    let mut stored: Vec<Vec<u8>> = Vec::with_capacity(n);
    for _ in 0..n {
        let l = c.leb();
        stored.push(c.take(l).to_vec());
    }
    let flags = c.take(n).to_vec();
    let mut tokens = Vec::with_capacity(n);
    let mut types = Vec::with_capacity(n);
    for (b, f) in stored.into_iter().zip(flags) {
        types.push((f & 0x7F) as i32);
        if f & 0x80 != 0 {
            tokens.push(b); // literal text
        } else {
            let mut s = String::new();
            for x in b {
                s.push(byte_to_char(x));
            }
            tokens.push(s.into_bytes());
        }
    }
    let nm = c.u32() as usize;
    let mut merge_ids = Vec::with_capacity(nm);
    for _ in 0..nm {
        let l = c.u24();
        let r = c.u24();
        merge_ids.push((l, r));
    }
    assert_eq!(c.p, data.len());
    let opt = |k: &str| {
        let v = json_field(&j, k);
        if v == "null" {
            None
        } else {
            Some(v.parse::<u32>().unwrap())
        }
    };
    let mut cfg = TokenizerConfig::new(json_field(&j, "pre"));
    cfg.bos_id = opt("bos");
    cfg.eos_id = opt("eos");
    cfg.pad_id = opt("pad");
    cfg.add_bos = json_field(&j, "add_bos") == "true";
    cfg.add_eos = json_field(&j, "add_eos") == "true";
    Vocab { tokens, types, merge_ids, cfg }
}

/// Cases of an ids file: (parse_special, text, ids).
pub fn load_ids(name: &str) -> Vec<(bool, String, Vec<u32>)> {
    let data = fixture(name);
    let mut c = Cur { b: &data, p: 0 };
    assert_eq!(c.take(4), b"DSGD");
    assert_eq!(c.u32(), 1);
    assert_eq!(c.u32(), 1);
    let n = c.u32() as usize;
    let mut v = Vec::new();
    for _ in 0..n {
        let flags = c.u8();
        let tl = c.u32() as usize;
        let text = String::from_utf8(c.take(tl).to_vec()).unwrap();
        let ni = c.u32() as usize;
        let ids = (0..ni).map(|_| c.u24()).collect();
        v.push((flags & 1 != 0, text, ids));
    }
    assert_eq!(c.p, data.len());
    v
}

/// Cases of a pieces file: (text, byte length of every piece).
pub fn load_pieces(name: &str) -> Vec<(String, Vec<usize>)> {
    let data = fixture(name);
    let mut c = Cur { b: &data, p: 0 };
    assert_eq!(c.take(4), b"DSGD");
    assert_eq!(c.u32(), 1);
    assert_eq!(c.u32(), 2);
    let n = c.u32() as usize;
    let mut v = Vec::new();
    for _ in 0..n {
        let tl = c.u32() as usize;
        let text = String::from_utf8(c.take(tl).to_vec()).unwrap();
        let np = c.u32() as usize;
        let lens = (0..np).map(|_| c.leb()).collect();
        v.push((text, lens));
    }
    assert_eq!(c.p, data.len());
    v
}

// ------------------------------------------------------------------------------- GGUF header (private)

/// A model file named by an environment variable.
pub fn gguf(var: &str) -> String {
    std::env::var(var).unwrap_or_else(|_| panic!("set {var} to the first GGUF file of that model"))
}

struct Rd<R: Read + Seek>(R);

impl<R: Read + Seek> Rd<R> {
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        self.0.read_exact(&mut v).expect("GGUF header is truncated");
        v
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.bytes(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.bytes(8).try_into().unwrap())
    }
    fn string(&mut self) -> String {
        let n = self.u64() as usize;
        String::from_utf8(self.bytes(n)).unwrap()
    }
}

/// The tokenizer metadata of a GGUF file, read from the header only.
#[derive(Default)]
pub struct GgufTok {
    pub tokens: Vec<Vec<u8>>,
    pub types: Vec<i32>,
    pub merges: Vec<String>,
    pub pre: String,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub pad: Option<u32>,
    pub add_bos: bool,
    pub add_eos: bool,
}

impl GgufTok {
    pub fn tokenizer(&self) -> Tokenizer {
        let mut cfg = TokenizerConfig::new(&self.pre);
        cfg.bos_id = self.bos;
        cfg.eos_id = self.eos;
        cfg.pad_id = self.pad;
        cfg.add_bos = self.add_bos;
        cfg.add_eos = self.add_eos;
        Tokenizer::new(&self.tokens, &self.types, &self.merges, &cfg).expect("GGUF vocabulary builds")
    }
}

fn skip_value<R: Read + Seek>(r: &mut Rd<R>, t: u32) {
    match t {
        0 | 1 | 7 => {
            r.0.seek(SeekFrom::Current(1)).unwrap();
        }
        2 | 3 => {
            r.0.seek(SeekFrom::Current(2)).unwrap();
        }
        4..=6 => {
            r.0.seek(SeekFrom::Current(4)).unwrap();
        }
        10..=12 => {
            r.0.seek(SeekFrom::Current(8)).unwrap();
        }
        8 => {
            let n = r.u64();
            r.0.seek(SeekFrom::Current(n as i64)).unwrap();
        }
        9 => {
            let et = r.u32();
            let n = r.u64();
            for _ in 0..n {
                skip_value(r, et);
            }
        }
        _ => panic!("unknown GGUF value type {t}"),
    }
}

/// Read `tokenizer.ggml.*` from a GGUF header (version 3).
pub fn read_gguf_tokenizer(path: &str) -> GgufTok {
    let f = fs::File::open(path).unwrap_or_else(|e| panic!("cannot open {path}: {e}"));
    let mut r = Rd(std::io::BufReader::with_capacity(1 << 20, f));
    assert_eq!(r.bytes(4), b"GGUF");
    let _version = r.u32();
    let _n_tensors = r.u64();
    let n_kv = r.u64();
    let mut out = GgufTok::default();
    for _ in 0..n_kv {
        let key = r.string();
        let t = r.u32();
        match key.as_str() {
            "tokenizer.ggml.tokens" | "tokenizer.ggml.merges" => {
                assert_eq!(t, 9);
                assert_eq!(r.u32(), 8);
                let n = r.u64() as usize;
                let mut v: Vec<Vec<u8>> = Vec::with_capacity(n);
                for _ in 0..n {
                    let l = r.u64() as usize;
                    v.push(r.bytes(l));
                }
                if key.ends_with("tokens") {
                    out.tokens = v;
                } else {
                    out.merges = v.into_iter().map(|b| String::from_utf8(b).unwrap()).collect();
                }
            }
            "tokenizer.ggml.token_type" => {
                assert_eq!(t, 9);
                assert_eq!(r.u32(), 5); // i32
                let n = r.u64() as usize;
                let raw = r.bytes(n * 4);
                out.types = raw.chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
            }
            "tokenizer.ggml.pre" => {
                assert_eq!(t, 8);
                out.pre = r.string();
            }
            "tokenizer.ggml.bos_token_id" => {
                out.bos = Some(r.u32());
            }
            "tokenizer.ggml.eos_token_id" => {
                out.eos = Some(r.u32());
            }
            "tokenizer.ggml.padding_token_id" => {
                out.pad = Some(r.u32());
            }
            "tokenizer.ggml.add_bos_token" => {
                out.add_bos = r.bytes(1)[0] != 0;
            }
            "tokenizer.ggml.add_eos_token" => {
                out.add_eos = r.bytes(1)[0] != 0;
            }
            _ => skip_value(&mut r, t),
        }
    }
    out
}

/// Build the tokenizer text used for the speed tests: English prose, Chinese, code and numbers, about `n` bytes.
pub fn mixed_text(n: usize) -> String {
    let chunks = [
        "The quick brown fox jumps over the lazy dog, and it's 12345 times faster than we'd expected.\n",
        "今天天气不错，我们一起去公园散步吧！这是一段用来测试速度的中文文本，包含标点符号。\n",
        "fn main() {\n    let x = vec![1, 2, 3];\n    println!(\"{:?}\", x.iter().map(|v| v * 2).collect::<Vec<_>>());\n}\n",
        "def f(a, b):\n\treturn a + b  # add\n\n",
        "日本語のテキスト、カタカナ、ひらがな。 Привет, мир! 😀🚀\n",
        "   indented    text   with   runs   of   spaces\n\n\n",
    ];
    let mut s = String::with_capacity(n + 200);
    let mut i = 0;
    while s.len() < n {
        s.push_str(chunks[i % chunks.len()]);
        i += 1;
    }
    s
}
