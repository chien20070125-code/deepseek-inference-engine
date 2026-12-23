//! The trunk's large dense matrices in 4 bits instead of the 5 (Q5_K) of the model file: a window reads them all, so a fifth less of them is a twentieth less time a
//! token. [`Engine::make_dense`](crate::Engine::make_dense) rounds them by what they see while texts are read in bulk ([`ds_quant::refit`]) and writes them to a
//! file of their own; [`Dense::open`] finds them again when an engine loads its layers.
//!
//! The file: `DSRSDNS1`, then for each matrix the length of its name (u32), the name, its ggml type (u32), its bytes (u64), and those.

use ds_cuda::DevBuf;
use ds_cuda::layer::Tensor;
use ds_cuda::read::ReadWs;
use ds_quant::refit::{refit, Moments};
use ds_quant::QuantFormat;
use ds_ref::Model;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const MAGIC: &[u8; 8] = b"DSRSDNS1";
/// Columns, and groups with inputs of their own, of the products whose second moments the reader collects, and the matrices that see them. Not `engram_kv`: its
/// inputs, rows of the table, do not hang together, so it cannot be rounded better than plainly, and that changes the text more than all the others.
const SEEN: [(usize, usize, &[&str]); 5] = [
    (1280, 1, &["attn_q_b.weight"]),
    (4096, 8, &["attn_output_a.weight"]),
    (8192, 1, &["attn_output_b.weight"]),
    (5120, 1, &["ffn_gate_shexp.weight", "ffn_up_shexp.weight"]),
    (2304, 1, &["ffn_down_shexp.weight"]),
];
/// Share of the mean second moment that is added to each.
const DAMP: f32 = 0.01;

/// Matrices of a file, by name.
#[derive(Debug)]
pub struct Dense {
    file: Mutex<File>,
    at: HashMap<String, (u32, u64, usize)>,
}

impl Dense {
    pub fn open(path: &Path) -> Result<Dense, String> {
        let e = |e: std::io::Error| format!("{}: {e}", path.display());
        let mut f = File::open(path).map_err(e)?;
        let end = f.metadata().map_err(e)?.len();
        let mut m = [0u8; 8];
        f.read_exact(&mut m).map_err(e)?;
        if &m != MAGIC {
            return Err(format!("{}: not a file of dense matrices", path.display()));
        }
        let (mut at, mut p) = (HashMap::new(), 8u64);
        while p < end {
            let mut four = [0u8; 4];
            f.seek(SeekFrom::Start(p)).and_then(|_| f.read_exact(&mut four)).map_err(e)?;
            let mut name = vec![0u8; (u32::from_le_bytes(four) as usize).min(256)];
            let mut rest = [0u8; 12];
            f.read_exact(&mut name).and_then(|_| f.read_exact(&mut rest)).map_err(e)?;
            let (ty, len) = (u32::from_le_bytes(rest[..4].try_into().unwrap()), u64::from_le_bytes(rest[4..].try_into().unwrap()));
            let from = p + 4 + name.len() as u64 + 12;
            if from + len > end {
                return Err(format!("{}: the file is cut off", path.display()));
            }
            at.insert(String::from_utf8_lossy(&name).into_owned(), (ty, from, len as usize));
            p = from + len;
        }
        Ok(Dense { file: Mutex::new(f), at })
    }

    /// The matrix `name`, if the file has it.
    pub fn get(&self, name: &str) -> Result<Option<Tensor>, String> {
        let Some(&(fmt, from, len)) = self.at.get(name) else { return Ok(None) };
        let mut bytes = vec![0u8; len];
        let mut f = self.file.lock().unwrap();
        f.seek(SeekFrom::Start(from)).and_then(|_| f.read_exact(&mut bytes)).map_err(|e| format!("{name}: {e}"))?;
        Ok(Some(Tensor { fmt, bytes }))
    }
}

/// Collects what the matrices of some layers see while texts are read, and rounds the matrices by it after the last text.
pub(crate) struct Maker {
    mem: DevBuf,
    state: Mutex<State>,
    /// Of each of [`SEEN`].
    bits: [u32; 5],
}

struct State {
    out: Out,
    /// The layers it collects for now, and the second moments of each, all parts one after another.
    layers: Range<usize>,
    sums: Vec<Vec<f32>>,
    /// The layer that comes next, and whether this is the last text.
    next: usize,
    last: bool,
}

/// What to do with rounded matrices.
pub(crate) enum Out {
    /// Write them.
    File(File),
    /// Do not make any, but say how good those of this file are for these texts.
    Test(Arc<Dense>),
}

/// The end of a read whose other layers nobody wants.
pub(crate) const ENOUGH: &str = "the layers that were wanted have seen the text";

impl Maker {
    pub fn new(out: Option<&Path>, test: Option<Arc<Dense>>, bits: [u32; 5]) -> Result<Maker, String> {
        let out = match (out, test) {
            (_, Some(d)) => Out::Test(d),
            (Some(p), None) => {
                let mut f = File::create(p).map_err(|e| format!("{}: {e}", p.display()))?;
                f.write_all(MAGIC).map_err(|e| e.to_string())?;
                Out::File(f)
            }
            (None, None) => return Err("no file".into()),
        };
        let bytes = SEEN.iter().map(|(k, n, _)| k * k * n * 4).sum();
        let state = State { out, layers: 0..0, sums: Vec::new(), next: 0, last: false };
        Ok(Maker { mem: DevBuf::new(bytes).map_err(|e| e.to_string())?, state: Mutex::new(state), bits })
    }

    /// A text will be read now, for `layers`.
    pub fn text(&self, layers: Range<usize>, first: bool, last: bool) {
        let mut s = self.state.lock().unwrap();
        if first {
            s.sums = layers.clone().map(|_| Vec::new()).collect();
        }
        (s.next, s.layers, s.last) = (0, layers, last);
    }

    /// Where the parts of the second moments lie, and their bytes.
    fn parts() -> [(usize, usize); 5] {
        let mut at = 0;
        SEEN.map(|(k, n, _)| {
            let p = (at, k * k * n * 4);
            at += p.1;
            p
        })
    }

    /// Before the rows of a block go through layer `l`.
    pub fn begin(&self, l: usize, ws: &ReadWs) -> Result<(), String> {
        if !self.state.lock().unwrap().layers.contains(&l) {
            return Ok(());
        }
        self.mem.upload(0, &vec![0u8; self.mem.len()]).map_err(|e| e.to_string())?;
        // SAFETY: the parts of `mem`, which outlives the read.
        unsafe { ws.moments(Some(Self::parts().map(|p| self.mem.at(p.0).cast()))) };
        Ok(())
    }

    /// The rows have gone through layer `l`. [`ENOUGH`] is the error after the last layer that is wanted.
    pub fn end(&self, host: &Model, l: usize, ws: &ReadWs) -> Result<(), String> {
        // SAFETY: takes the addresses back.
        unsafe { ws.moments(None) };
        let s = &mut *self.state.lock().unwrap();
        if s.next != l {
            return Err("the text was not read in one block".into());
        }
        s.next += 1;
        if s.layers.contains(&l) {
            let i = l - s.layers.start;
            let mut h = vec![0f32; self.mem.len() / 4];
            self.mem.download(0, &mut h).map_err(|e| e.to_string())?;
            if s.sums[i].is_empty() {
                s.sums[i] = h;
            } else {
                s.sums[i].iter_mut().zip(&h).for_each(|(a, b)| *a += b);
            }
            if s.last {
                let h = std::mem::take(&mut s.sums[i]);
                self.round(host, l, &h, &mut s.out)?;
            }
        }
        if l + 1 == s.layers.end { Err(ENOUGH.into()) } else { Ok(()) }
    }

    fn round(&self, host: &Model, l: usize, h: &[f32], out: &mut Out) -> Result<(), String> {
        let t0 = Instant::now();
        let mut said = Vec::new();
        for (((k, n, names), (at, len)), &bits) in SEEN.iter().zip(Self::parts()).zip(&self.bits) {
            // there are kernels for 4 bits; fewer go into the 5 of Q5_K, to see what they do to the text
            let to = if bits == 4 { QuantFormat::Q4K } else { QuantFormat::Q5K };
            let groups = h[at / 4..][..len / 4].chunks_exact(k * k);
            let moments = groups.map(|h| Moments::new(h.to_vec(), *k, DAMP)).collect::<Result<Vec<_>, _>>().map_err(|e| format!("blk.{l}.{}: {e}", names[0]))?;
            for name in *names {
                let name = format!("blk.{l}.{name}");
                let t = host.set.require_tensor(&name).map_err(|e| e.to_string())?;
                if t.ty.id() != QuantFormat::Q5K.ggml_type() {
                    return Err(format!("{name} is not in Q5_K"));
                }
                let old = host.set.read_tensor(t).map_err(|e| e.to_string())?;
                let part = old.len() / n;
                match out {
                    Out::File(f) => {
                        let new = old.chunks(part).zip(&moments).map(|(b, m)| refit(bits, b, *k, to, Some(m))).collect::<Result<Vec<_>, _>>()?.concat();
                        put(f, &name, to.ggml_type(), &new).map_err(|e| e.to_string())?;
                    }
                    Out::Test(d) => {
                        let Some(new) = d.get(&name)? else { continue };
                        let to = QuantFormat::from_ggml_type(new.fmt).map_err(|e| e.to_string())?;
                        let plain = refit(4, &old, *k, QuantFormat::Q4K, None)?;
                        let e = |m: &[u8], f| old.chunks(part).zip(m.chunks(m.len() / n)).zip(&moments).map(|((o, r), h)| h.error(o, r, f, 61)).sum::<f64>() / *n as f64;
                        said.push(format!("{} {:.5} (plainly rounded {:.5})", &name[name.rfind("attn").or(name.rfind("ffn")).unwrap_or(0)..], e(&new.bytes, to), e(&plain, QuantFormat::Q4K)));
                    }
                }
            }
        }
        match out {
            Out::File(_) => eprintln!("layer {l}: rounded in {:.1} s", t0.elapsed().as_secs_f64()),
            Out::Test(_) => println!("layer {l}: mean square error of the products, as a share of theirs: {}", said.join(", ")),
        }
        Ok(())
    }
}

fn put(f: &mut File, name: &str, ty: u32, b: &[u8]) -> std::io::Result<()> {
    f.write_all(&(name.len() as u32).to_le_bytes())?;
    f.write_all(name.as_bytes())?;
    f.write_all(&ty.to_le_bytes())?;
    f.write_all(&(b.len() as u64).to_le_bytes())?;
    f.write_all(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_gives_back_what_was_put_in() {
        let p = std::env::temp_dir().join(format!("dsrs-dense-{}", std::process::id()));
        let mut f = File::create(&p).unwrap();
        f.write_all(MAGIC).unwrap();
        for (name, n) in [("blk.0.a", 3usize), ("blk.10.b", 70_000)] {
            put(&mut f, name, 12, &vec![n as u8; n]).unwrap();
        }
        drop(f);
        let d = Dense::open(&p).unwrap();
        let t = d.get("blk.10.b").unwrap().unwrap();
        assert_eq!((t.fmt, t.bytes), (12, vec![70_000usize as u8; 70_000]));
        assert_eq!(d.get("blk.0.a").unwrap().unwrap().bytes, vec![3; 3]);
        assert!(d.get("blk.0.b").unwrap().is_none());
        drop(d);
        let b = std::fs::read(&p).unwrap();
        std::fs::write(&p, &b[..b.len() - 1]).unwrap();
        assert!(Dense::open(&p).is_err());
        std::fs::write(&p, b"DSRSDNS0").unwrap();
        assert!(Dense::open(&p).is_err());
        let _ = std::fs::remove_file(&p);
    }
}
