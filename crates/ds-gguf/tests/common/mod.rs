//! Builder for synthetic GGUF files used by the tests (written independently of the reader).
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

pub enum V {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    S(&'static str),
    ArrU32(Vec<u32>),
    ArrF32(Vec<f32>),
    ArrBool(Vec<bool>),
    ArrS(Vec<Vec<u8>>),
    /// raw bytes: (value type code, payload)
    Raw(u32, Vec<u8>),
}

pub struct T {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32,
    pub data: Vec<u8>,
}

pub fn t(name: &str, dims: &[u64], ty: u32, data: Vec<u8>) -> T {
    T { name: name.to_string(), dims: dims.to_vec(), ty, data }
}

/// Deterministic test pattern, byte i of seed s.
pub fn pattern(seed: u8, n: usize) -> Vec<u8> {
    (0..n).map(|i| ((i * 7 + 3 + seed as usize * 13) % 251) as u8).collect()
}

fn s(out: &mut Vec<u8>, x: &[u8]) {
    out.extend_from_slice(&(x.len() as u64).to_le_bytes());
    out.extend_from_slice(x);
}

fn code(out: &mut Vec<u8>, c: u32) {
    out.extend_from_slice(&c.to_le_bytes());
}

fn val(out: &mut Vec<u8>, v: &V) {
    match v {
        V::U8(x) => {
            code(out, 0);
            out.push(*x)
        }
        V::I8(x) => {
            code(out, 1);
            out.push(*x as u8)
        }
        V::U16(x) => {
            code(out, 2);
            out.extend_from_slice(&x.to_le_bytes())
        }
        V::I16(x) => {
            code(out, 3);
            out.extend_from_slice(&x.to_le_bytes())
        }
        V::U32(x) => {
            code(out, 4);
            out.extend_from_slice(&x.to_le_bytes())
        }
        V::I32(x) => {
            code(out, 5);
            out.extend_from_slice(&x.to_le_bytes())
        }
        V::F32(x) => {
            code(out, 6);
            out.extend_from_slice(&x.to_le_bytes())
        }
        V::Bool(x) => {
            code(out, 7);
            out.push(*x as u8)
        }
        V::S(x) => {
            code(out, 8);
            s(out, x.as_bytes())
        }
        V::U64(x) => {
            code(out, 10);
            out.extend_from_slice(&x.to_le_bytes())
        }
        V::I64(x) => {
            code(out, 11);
            out.extend_from_slice(&x.to_le_bytes())
        }
        V::F64(x) => {
            code(out, 12);
            out.extend_from_slice(&x.to_le_bytes())
        }
        V::ArrU32(a) => {
            code(out, 9);
            code(out, 4);
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for x in a {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        V::ArrF32(a) => {
            code(out, 9);
            code(out, 6);
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for x in a {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        V::ArrBool(a) => {
            code(out, 9);
            code(out, 7);
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for x in a {
                out.push(*x as u8);
            }
        }
        V::ArrS(a) => {
            code(out, 9);
            code(out, 8);
            out.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for x in a {
                s(out, x);
            }
        }
        V::Raw(c, p) => {
            code(out, *c);
            out.extend_from_slice(p);
        }
    }
}

pub fn align_up(x: usize, a: usize) -> usize {
    (x + a - 1) / a * a
}

/// Raw array payload: element type code and 64-bit length, no elements.
pub fn raw_array(elem: u32, len: u64) -> V {
    let mut p = elem.to_le_bytes().to_vec();
    p.extend_from_slice(&len.to_le_bytes());
    V::Raw(9, p)
}

/// Build a GGUF v3 file. Tensor offsets are packed with `align`; the data area starts at the
/// aligned end of the header. No padding after the last tensor.
pub fn build(kvs: &[(&str, V)], tensors: &[T], align: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        s(&mut out, k.as_bytes());
        val(&mut out, v);
    }
    let mut rel = 0usize;
    let mut rels = Vec::new();
    for t in tensors {
        s(&mut out, t.name.as_bytes());
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ty.to_le_bytes());
        out.extend_from_slice(&(rel as u64).to_le_bytes());
        rels.push(rel);
        rel = align_up(rel + t.data.len(), align);
    }
    let start = align_up(out.len(), align);
    out.resize(start, 0);
    for (i, t) in tensors.iter().enumerate() {
        out.resize(start + rels[i], 0);
        out.extend_from_slice(&t.data);
    }
    out
}

/// A temporary directory removed on drop.
pub struct Tmp(pub PathBuf);
static N: AtomicUsize = AtomicUsize::new(0);

impl Tmp {
    pub fn new() -> Tmp {
        let p = std::env::temp_dir().join(format!("ds-gguf-test-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
        std::fs::create_dir_all(&p).unwrap();
        Tmp(p)
    }
    pub fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }
    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The two-shard fixture with the payload of every tensor.
pub struct Fixture {
    pub a: Vec<u8>,
    pub b: Vec<u8>,
    pub tok: Vec<u8>,
    pub up: Vec<u8>,
    pub down: Vec<u8>,
    pub iq: Vec<u8>,
    pub weird: Vec<u8>,
    pub tail: Vec<u8>,
    /// Bytes of shard A that precede the tensor data area (header, aligned).
    pub a_data_start: usize,
}

pub fn fixture() -> Fixture {
    let tok = pattern(1, 48); // F32 4x3
    let up = pattern(2, 816); // Q8_0 64x3x4: 2 blocks * 34 = 68 B/row, 12 rows
    let iq = pattern(3, 396); // IQ2_XXS 256x2x3: 66 B/row, 6 rows
    let weird = pattern(4, 10); // unknown type 77, dims [10]
    let down = pattern(5, 68); // MXFP4 (39) 32x2x2: 17 B/row, 4 rows
    let tail = pattern(6, 8); // I64 [1]
    let a = build(
        &[
            ("general.architecture", V::S("synth")),
            ("general.alignment", V::U32(64)),
            ("split.no", V::U16(0)),
            ("split.count", V::U16(2)),
            ("split.tensors.count", V::I32(6)),
            ("synth.u8", V::U8(200)),
            ("synth.i8", V::I8(-5)),
            ("synth.u16", V::U16(65000)),
            ("synth.i16", V::I16(-30000)),
            ("synth.u32", V::U32(4_000_000_000)),
            ("synth.i32", V::I32(-2_000_000_000)),
            ("synth.u64", V::U64(u64::MAX - 1)),
            ("synth.i64", V::I64(i64::MIN + 1)),
            ("synth.f32", V::F32(1.5)),
            ("synth.f64", V::F64(-2.25)),
            ("synth.bool", V::Bool(true)),
            ("synth.str", V::S("h\u{e9}llo \u{4e16}\u{754c}")),
            ("synth.arr_u32", V::ArrU32(vec![1, 2, 3, 4_000_000_000])),
            ("synth.arr_f32", V::ArrF32(vec![0.5, -1.0])),
            ("synth.arr_bool", V::ArrBool(vec![true, false, true])),
            ("synth.empty", V::ArrU32(vec![])),
            (
                "tokenizer.ggml.tokens",
                V::ArrS(vec![b"<bos>".to_vec(), b"".to_vec(), "\u{4e16}".as_bytes().to_vec(), vec![0xff, 0xfe, b'x']]),
            ),
            ("synth.after", V::U32(7)),
        ],
        &[
            t("token_embd.weight", &[4, 3], 0, tok.clone()),
            t("blk.0.ffn_up_exps.weight", &[64, 3, 4], 8, up.clone()),
        ],
        64,
    );
    let a_data_start = a.len() - 816 - 64;
    let b = build(
        &[("split.no", V::U16(1)), ("split.count", V::U16(2)), ("split.tensors.count", V::I32(6))],
        &[
            t("blk.1.ffn_up_exps.weight", &[256, 2, 3], 16, iq.clone()),
            t("weird.tensor", &[10], 77, weird.clone()),
            t("blk.0.ffn_down_exps.weight", &[32, 2, 2], 39, down.clone()),
            t("tail.i64", &[1], 27, tail.clone()),
        ],
        32,
    );
    Fixture { a, b, tok, up, down, iq, weird, tail, a_data_start }
}
