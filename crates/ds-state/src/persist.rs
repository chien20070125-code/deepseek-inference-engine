//! Write-behind persistence: one file per block (`<key>.blk`), written to `<key>.blk.tmp` then renamed.
//! A file carries the identity, the key, the parent key, the units, the KV segments, the restore points
//! and a trailing hash of everything before it. On load a file with a wrong identity, a bad hash, a
//! truncated body, a key that does not follow from its parent, or a missing parent is a miss.

use crate::key::{hash_bytes, Key128};
use crate::page::{Blob, KvPage, PageCodec};
use crate::store::*;
use crate::unit::{chain_key, Unit};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

const MAGIC: &[u8; 8] = b"DSST0001";

enum Job {
    Write(PathBuf, Vec<u8>),
    Delete(PathBuf),
    Barrier(Sender<()>),
    Stop,
}

pub struct Writer {
    tx: Sender<Job>,
    handle: Option<JoinHandle<()>>,
    pub errors: Arc<AtomicU64>,
}

impl Writer {
    pub fn start() -> Writer {
        let (tx, rx) = channel::<Job>();
        let errors = Arc::new(AtomicU64::new(0));
        let e2 = errors.clone();
        let handle = std::thread::spawn(move || {
            while let Ok(job) = rx.recv() {
                match job {
                    Job::Write(path, bytes) => {
                        let tmp = PathBuf::from(format!("{}.tmp", path.display()));
                        if std::fs::write(&tmp, &bytes).and_then(|_| std::fs::rename(&tmp, &path)).is_err() {
                            e2.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Job::Delete(path) => {
                        let _ = std::fs::remove_file(&path);
                    }
                    Job::Barrier(ack) => {
                        let _ = ack.send(());
                    }
                    Job::Stop => break,
                }
            }
        });
        Writer { tx, handle: Some(handle), errors }
    }
    pub fn write(&self, path: PathBuf, bytes: Vec<u8>) {
        let _ = self.tx.send(Job::Write(path, bytes));
    }
    pub fn delete(&self, path: PathBuf) {
        let _ = self.tx.send(Job::Delete(path));
    }
    pub fn sync(&self) {
        let (a, b) = channel();
        if self.tx.send(Job::Barrier(a)).is_ok() {
            let _ = b.recv();
        }
    }
}
impl Drop for Writer {
    fn drop(&mut self) {
        let _ = self.tx.send(Job::Stop);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct Raw {
    identity: Key128,
    key: Key128,
    parent: Key128,
    start: usize,
    wall: u64,
    units: Vec<Unit>,
    segs: Vec<(usize, usize, Arc<dyn KvPage>)>,
    points: Vec<(usize, PointKind, Arc<dyn Blob>)>,
}

#[derive(Debug, PartialEq)]
pub(crate) enum Bad {
    Corrupt,
}

pub(crate) struct Rd<'a>(pub(crate) &'a [u8], pub(crate) usize);
impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Bad> {
        if self.1 + n > self.0.len() {
            return Err(Bad::Corrupt);
        }
        let s = &self.0[self.1..self.1 + n];
        self.1 += n;
        Ok(s)
    }
    pub(crate) fn u8(&mut self) -> Result<u8, Bad> {
        Ok(self.take(1)?[0])
    }
    pub(crate) fn u32(&mut self) -> Result<u32, Bad> {
        let mut x = [0u8; 4];
        x.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(x))
    }
    pub(crate) fn u64(&mut self) -> Result<u64, Bad> {
        let mut x = [0u8; 8];
        x.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(x))
    }
    pub(crate) fn key(&mut self) -> Result<Key128, Bad> {
        Ok(Key128::from_bytes(self.take(16)?))
    }
    /// What [`put_unit`] wrote.
    pub(crate) fn unit(&mut self) -> Result<Unit, Bad> {
        Ok(match self.u8()? {
            0 => Unit::Tok(self.u32()?),
            1 => {
                let idx = self.u32()?;
                Unit::Pic { key: self.key()?, idx }
            }
            _ => return Err(Bad::Corrupt),
        })
    }
}

pub(crate) fn put_unit(b: &mut Vec<u8>, u: &Unit) {
    match u {
        Unit::Tok(t) => {
            b.push(0);
            b.extend_from_slice(&t.to_le_bytes());
        }
        Unit::Pic { key, idx } => {
            b.push(1);
            b.extend_from_slice(&idx.to_le_bytes());
            b.extend_from_slice(&key.to_bytes());
        }
    }
}

fn decode_file(bytes: &[u8], codec: &dyn PageCodec) -> Result<Raw, Bad> {
    if bytes.len() < MAGIC.len() + 16 {
        return Err(Bad::Corrupt);
    }
    let (body, tail) = bytes.split_at(bytes.len() - 16);
    if hash_bytes(body) != Key128::from_bytes(tail) {
        return Err(Bad::Corrupt);
    }
    let mut r = Rd(body, 0);
    if r.take(8)? != MAGIC {
        return Err(Bad::Corrupt);
    }
    let identity = r.key()?;
    let key = r.key()?;
    let parent = r.key()?;
    let start = r.u64()? as usize;
    let wall = r.u64()?;
    let nu = r.u32()? as usize;
    let mut units = Vec::with_capacity(nu.min(1 << 16));
    for _ in 0..nu {
        units.push(r.unit()?);
    }
    let ns = r.u32()? as usize;
    let mut segs = Vec::new();
    for _ in 0..ns {
        let from = r.u32()? as usize;
        let to = r.u32()? as usize;
        let len = r.u32()? as usize;
        let b = r.take(len)?;
        if to <= from {
            return Err(Bad::Corrupt);
        }
        let page = codec.decode_page(to - from, b).ok_or(Bad::Corrupt)?;
        segs.push((from, to, page));
    }
    let np = r.u32()? as usize;
    let mut points = Vec::new();
    for _ in 0..np {
        let off = r.u32()? as usize;
        let kind = match r.u8()? {
            0 => PointKind::M,
            1 => PointKind::F,
            _ => return Err(Bad::Corrupt),
        };
        let len = r.u32()? as usize;
        let b = r.take(len)?;
        points.push((off, kind, codec.decode_blob(b).ok_or(Bad::Corrupt)?));
    }
    if r.1 != body.len() {
        return Err(Bad::Corrupt);
    }
    Ok(Raw { identity, key, parent, start, wall, units, segs, points })
}

#[derive(Default, Debug, Clone)]
pub struct LoadReport {
    pub files: u64,
    pub loaded: u64,
    pub corrupt: u64,
    pub identity_mismatch: u64,
    pub orphans: u64,
    pub tmp_removed: u64,
    pub expired: u64,
    pub bytes: u64,
}

impl Store {
    fn node_file(&self, id: NodeId) -> Option<PathBuf> {
        self.cfg.dir.as_ref().map(|d| d.join(format!("{}.blk", self.n(id).key.hex())))
    }

    fn encode_node(&self, id: NodeId) -> Vec<u8> {
        let nd = self.n(id);
        let mut b = Vec::with_capacity(nd.bytes() as usize + 256);
        b.extend_from_slice(MAGIC);
        b.extend_from_slice(&self.cfg.identity.key().to_bytes());
        b.extend_from_slice(&nd.key.to_bytes());
        b.extend_from_slice(&self.n(nd.parent.unwrap()).key.to_bytes());
        b.extend_from_slice(&(nd.start as u64).to_le_bytes());
        b.extend_from_slice(&nd.wall.to_le_bytes());
        b.extend_from_slice(&(nd.units.len() as u32).to_le_bytes());
        nd.units.iter().for_each(|u| put_unit(&mut b, u));
        b.extend_from_slice(&(nd.segs.len() as u32).to_le_bytes());
        let mut tmp = Vec::new();
        for s in &nd.segs {
            tmp.clear();
            s.page.encode(&mut tmp);
            b.extend_from_slice(&(s.from as u32).to_le_bytes());
            b.extend_from_slice(&(s.to as u32).to_le_bytes());
            b.extend_from_slice(&(tmp.len() as u32).to_le_bytes());
            b.extend_from_slice(&tmp);
        }
        b.extend_from_slice(&(nd.points.len() as u32).to_le_bytes());
        for (off, p) in &nd.points {
            tmp.clear();
            p.page.encode(&mut tmp);
            b.extend_from_slice(&(*off as u32).to_le_bytes());
            b.push(if p.kind == PointKind::M { 0 } else { 1 });
            b.extend_from_slice(&(tmp.len() as u32).to_le_bytes());
            b.extend_from_slice(&tmp);
        }
        let h = hash_bytes(&b);
        b.extend_from_slice(&h.to_bytes());
        b
    }

    /// Queue every changed block for writing (write-behind). Does nothing without a directory.
    pub fn flush_dirty(&mut self) {
        let ids: Vec<NodeId> = std::mem::take(&mut self.dirty).into_iter().collect();
        if self.writer.is_none() {
            return;
        }
        for id in ids {
            if self.nodes.get(id as usize).map_or(true, |n| n.is_none()) {
                continue;
            }
            let bytes = self.encode_node(id);
            let path = self.node_file(id).unwrap();
            let old = self.n(id).disk_bytes;
            self.nm(id).disk_bytes = bytes.len() as u64;
            self.disk_bytes = self.disk_bytes + bytes.len() as u64 - old;
            self.stats.disk_written += bytes.len() as u64;
            self.stats.files_written += 1;
            self.writer.as_ref().unwrap().write(path, bytes);
        }
        self.enforce_caps();
    }

    /// Call now and then: flush what is still dirty after `flush_idle_s` without activity.
    pub fn idle_tick(&mut self, now: f64) {
        if !self.dirty.is_empty() && now - self.last_activity >= self.cfg.flush_idle_s {
            self.flush_dirty();
        }
    }

    /// Wait until everything queued has reached the disk.
    pub fn sync(&mut self) {
        self.flush_dirty();
        if let Some(w) = &self.writer {
            w.sync();
        }
    }

    /// Wait for the writer thread without queueing anything new.
    pub fn wait_writer(&self) {
        if let Some(w) = &self.writer {
            w.sync();
        }
    }

    pub fn write_errors(&self) -> u64 {
        self.writer.as_ref().map_or(0, |w| w.errors.load(Ordering::Relaxed))
    }

    /// Open a store on `cfg.dir`, loading what is valid there. Anything that does not match (identity,
    /// hash, chain) is skipped and counted, never loaded.
    pub fn open(cfg: StoreConfig, codec: Arc<dyn PageCodec>, now: f64) -> Result<(Store, LoadReport), StateError> {
        let dir = cfg.dir.clone().ok_or_else(|| StateError::Io("no dir".into()))?;
        std::fs::create_dir_all(&dir).map_err(|e| StateError::Io(e.to_string()))?;
        let delete = cfg.delete_stale;
        let ident = cfg.identity.key();
        let mut st = Store::with_codec(cfg, codec.clone());
        let mut rep = LoadReport::default();
        let mut raws: Vec<(Raw, u64, PathBuf)> = Vec::new();
        let rd = std::fs::read_dir(&dir).map_err(|e| StateError::Io(e.to_string()))?;
        for ent in rd.flatten() {
            let path = ent.path();
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("").to_string();
            if name.ends_with(".blk.tmp") {
                let _ = std::fs::remove_file(&path);
                rep.tmp_removed += 1;
                continue;
            }
            if !name.ends_with(".blk") {
                continue;
            }
            rep.files += 1;
            let bytes = match std::fs::read(&path) {
                Ok(b) => b,
                Err(_) => {
                    rep.corrupt += 1;
                    continue;
                }
            };
            match decode_file(&bytes, codec.as_ref()) {
                Err(_) => {
                    rep.corrupt += 1;
                    if delete {
                        let _ = std::fs::remove_file(&path);
                    }
                }
                Ok(raw) => {
                    if raw.identity != ident {
                        rep.identity_mismatch += 1;
                        if delete {
                            let _ = std::fs::remove_file(&path);
                        }
                    } else {
                        raws.push((raw, bytes.len() as u64, path));
                    }
                }
            }
        }
        raws.sort_by_key(|(r, _, _)| (r.start, r.wall));
        let block = st.cfg.block;
        let mut order = 0u64;
        let mut accepted: Vec<(Key128, PathBuf)> = Vec::new();
        for (raw, size, path) in raws {
            let parent = match st.by_key.get(&raw.parent) {
                Some(&p) => p,
                None => {
                    rep.orphans += 1;
                    if delete {
                        let _ = std::fs::remove_file(&path);
                    }
                    continue;
                }
            };
            let pn = st.n(parent);
            let mut ok = (parent == ROOT || pn.units.len() == block)
                && raw.start == pn.start + pn.units.len()
                && !raw.units.is_empty()
                && raw.units.len() <= block
                && chain_key(pn.key, &raw.units) == raw.key;
            // segments must tile [0, len) exactly
            let mut at = 0usize;
            for (f, t, p) in &raw.segs {
                if *f != at || *t > raw.units.len() || p.rows() != t - f {
                    ok = false;
                }
                at = *t;
            }
            if at != raw.units.len() {
                ok = false;
            }
            if raw.points.iter().any(|(o, _, _)| *o == 0 || *o > raw.units.len()) {
                ok = false;
            }
            if !ok || st.by_key.contains_key(&raw.key) {
                rep.corrupt += 1;
                if delete {
                    let _ = std::fs::remove_file(&path);
                }
                continue;
            }
            let segs: Vec<Seg> = raw.segs.into_iter().map(|(from, to, page)| Seg { from, to, page }).collect();
            let points: BTreeMap<usize, Point> = raw.points.into_iter().map(|(o, kind, page)| (o, Point { kind, page })).collect();
            let id = st.insert_node(parent, raw.units, segs, points, raw.wall as f64);
            order += 1;
            let nd = st.nm(id);
            nd.wall = raw.wall;
            nd.last_used = order;
            nd.disk_bytes = size;
            st.disk_bytes += size;
            st.dirty.remove(&id);
            accepted.push((raw.key, path));
            rep.loaded += 1;
            rep.bytes += size;
        }
        st.dirty.clear();
        st.tick = order + 1;
        let before = st.node_count() as u64;
        st.expire(now);
        rep.expired = before - st.node_count() as u64;
        st.stats.loaded_nodes = rep.loaded;
        st.stats.skipped_corrupt = rep.corrupt;
        st.stats.skipped_identity = rep.identity_mismatch;
        st.stats.skipped_orphan = rep.orphans;
        st.stats.tmp_removed = rep.tmp_removed;
        st.writer = Some(Writer::start());
        // files of nodes dropped by expiry / dominance during load
        for (k, p) in accepted {
            if !st.by_key.contains_key(&k) {
                let _ = std::fs::remove_file(p);
            }
        }
        st.enforce_caps();
        Ok((st, rep))
    }
}
