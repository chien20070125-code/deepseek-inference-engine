//! `gpu-generate --score-ids <texts> --dump-taps <folder>`: for every position of the texts what the drafter gets from the trunk and what the trunk says about the next token, in files for the training of a
//! drafter (plain little-endian arrays; `index.json` says what is where). `--check-taps <folder>`: the texts of such a folder once more in windows, as replies are written.

use crate::gencli::Text;
use ds_core::json::{Json, Style};
use ds_engine::whole::{Block, Left, TOP};
use ds_engine::Engine;
use std::cell::RefCell;
use std::collections::{HashSet, VecDeque};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::sync_channel;
use std::time::Instant;

const D: usize = 5120;
const TAPS: usize = 3;
/// So many texts are looked at for one that still fits into a block.
const AHEAD: usize = 64;

/// Name, first row, rows and head of a text in a shard.
type Entry = (String, usize, usize, usize);

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: numbers without padding.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), std::mem::size_of_val(v)) }
}

/// Numbers and folders of the finished shards.
fn shards(dir: &Path) -> Result<Vec<(usize, PathBuf)>, String> {
    let list = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut v: Vec<_> = list.filter_map(|e| e.ok().map(|e| e.path())).filter_map(|p| Some((p.file_name()?.to_str()?.strip_prefix("shard-")?.parse().ok()?, p))).collect();
    v.sort();
    Ok(v)
}

fn index(shard: &Path) -> Result<Vec<Entry>, String> {
    let bad = |e: String| format!("{}: {e}", shard.join("index.json").display());
    let j = Json::parse(&std::fs::read_to_string(shard.join("index.json")).map_err(|e| bad(e.to_string()))?).map_err(|e| bad(e.to_string()))?;
    let n = |t: &Json, k: &str| t.get(k)?.as_i64().map(|v| v as usize);
    let entry = |t: &Json| Some((t.get("name")?.as_str()?.to_string(), n(t, "at")?, n(t, "rows")?, n(t, "head")?));
    j.get("texts").and_then(Json::as_arr).and_then(|a| a.iter().map(entry).collect()).ok_or_else(|| bad("no list of texts".into()))
}

/// One shard: first beside its place, so that a stop leaves nothing half finished there.
fn write(dir: &Path, no: usize, l: &Left, texts: &[(String, usize)], model: &str, how: &str) -> Result<usize, String> {
    let (part, place) = (dir.join(format!("shard-{no:05}.part")), dir.join(format!("shard-{no:05}")));
    let e = |e: std::io::Error| format!("{}: {e}", part.display());
    if part.exists() {
        std::fs::remove_dir_all(&part).map_err(e)?;
    }
    std::fs::create_dir_all(&part).map_err(e)?;
    let of = l.block.texts();
    let file = |name: &str, fill: &dyn Fn(&mut dyn Write) -> std::io::Result<()>| {
        let mut f = BufWriter::with_capacity(4 << 20, File::create(part.join(name)).map_err(e)?);
        fill(&mut f).and_then(|_| f.flush()).map_err(e)
    };
    let rows = |f: &mut dyn FnMut(usize) -> std::io::Result<()>| of.iter().flat_map(|t| t.clone()).try_for_each(f);
    file("taps.f16", &|f| rows(&mut |r| (0..TAPS).try_for_each(|k| f.write_all(bytes(l.rows.part(k, r..r + 1).0)))))?;
    file("scale.f32", &|f| rows(&mut |r| (0..TAPS).try_for_each(|k| f.write_all(bytes(l.rows.part(k, r..r + 1).1)))))?;
    file("tokens.u32", &|f| of.iter().try_for_each(|t| f.write_all(bytes(&l.block.tokens()[t.clone()]))))?;
    file("top_id.u32", &|f| of.iter().try_for_each(|t| f.write_all(bytes(&l.likely.id[t.start * TOP..t.end * TOP]))))?;
    file("top_logit.f32", &|f| of.iter().try_for_each(|t| f.write_all(bytes(&l.likely.logit[t.start * TOP..t.end * TOP]))))?;
    file("lse.f32", &|f| of.iter().try_for_each(|t| f.write_all(bytes(&l.likely.all[t.clone()]))))?;
    let mut n = 0;
    let int = |v: usize| Json::uint(v as u64);
    let texts: Vec<Json> = texts
        .iter()
        .zip(of)
        .map(|((name, head), t)| {
            let j = Json::obj([("name", Json::str(name.as_str())), ("at", int(n)), ("rows", int(t.len())), ("head", int(*head))]);
            n += t.len();
            j
        })
        .collect();
    let j = Json::obj([
        ("format", int(1)),
        ("rows", int(n)),
        ("dim", int(D)),
        ("tap_layers", Json::arr([37, 38, 39].map(int))),
        ("top", int(TOP)),
        ("vocab", int(l.vocab)),
        ("model", Json::str(model)),
        ("how", Json::str(how)),
        ("texts", Json::Arr(texts)),
    ]);
    std::fs::write(part.join("index.json"), j.dump(Style::Python)).map_err(e)?;
    std::fs::rename(&part, &place).map_err(e)?;
    Ok(n)
}

/// The texts that are not in a finished shard of `dir` yet, a shard for each block; one that is longer than a block is cut. `seconds`: no new block after so long (0: until there are no more texts).
pub(crate) fn dump(eng: &mut Engine, dir: &Path, texts: &[Text], seconds: u64, model: &str, how: &str) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let have = shards(dir)?;
    let mut names = HashSet::new();
    for (_, p) in &have {
        names.extend(index(p)?.into_iter().map(|t| t.0));
    }
    let old = names.len();
    let most = eng.read_block.min(eng.max_pos()) & !1;
    let mut todo: VecDeque<&Text> = texts.iter().filter(|t| !names.contains(&t.name)).collect();
    todo.iter().filter(|t| t.ids.len() > most).for_each(|t| println!("TAPS {}: only the first {most} of its {} tokens (--read-block, --ctx)", t.name, t.ids.len()));
    if let Some(t) = todo.iter().find(|t| !names.insert(t.name.clone())) {
        return Err(format!("{}: two texts of this name", t.name));
    }
    println!("TAPS {} texts, {} tokens; {old} more are in {} finished shards", todo.len(), todo.iter().map(|t| t.ids.len()).sum::<usize>(), have.len());
    let first = have.last().map_or(0, |s| s.0 + 1);
    let t0 = Instant::now();
    let under_way: RefCell<VecDeque<Vec<(String, usize)>>> = RefCell::default();
    let mut next = || {
        let (mut b, mut of, mut i) = (Block::default(), Vec::new(), 0);
        while (seconds == 0 || t0.elapsed().as_secs() < seconds) && i < todo.len().min(AHEAD) {
            if b.add(&todo[i].ids[..todo[i].ids.len().min(most)], most) {
                of.extend(todo.remove(i).map(|t| (t.name.clone(), t.head)));
            } else {
                i += 1;
            }
        }
        (!of.is_empty()).then(|| {
            under_way.borrow_mut().push_back(of);
            b
        })
    };
    let (tx, rx) = sync_channel::<(usize, Left, Vec<(String, usize)>)>(1);
    let rows = std::thread::scope(|s| {
        let writer = s.spawn(move || {
            let mut rows = 0;
            for (no, left, of) in rx {
                let n = write(dir, no, &left, &of, model, how)?;
                rows += n;
                println!("SHARD {no}: {} texts, {n} tokens; {rows} after {:.1} s", of.len(), t0.elapsed().as_secs_f64());
            }
            Ok::<_, String>(rows)
        });
        let mut no = first;
        let r = eng.whole(&mut next, &mut |left| {
            let of = under_way.borrow_mut().pop_front().unwrap_or_default();
            no += 1;
            tx.send((no - 1, left, of)).map_err(|_| "the shards cannot be written".into())
        });
        drop(tx);
        let rows = writer.join().map_err(|_| "the thread that writes shards has ended")??;
        r.map(|_| rows)
    })?;
    let took = t0.elapsed().as_secs_f64();
    println!("TAPS {rows} tokens in {took:.1} s = {:.0} tokens/s; {} texts are left", rows as f64 / took, todo.len());
    Ok(())
}

/// What is known of the positions of a text: as a shard has it.
struct Seen {
    taps: [Vec<f32>; TAPS],
    id: Vec<u32>,
    logit: Vec<f32>,
    all: Vec<f32>,
}

fn load<T: Copy + Default>(shard: &Path, name: &str, at: usize, n: usize) -> Result<Vec<T>, String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut v = vec![T::default(); n];
    // SAFETY: any bytes are numbers of these types.
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), n * size_of::<T>()) };
    let mut f = File::open(shard.join(name)).map_err(|e| format!("{name}: {e}"))?;
    f.seek(SeekFrom::Start((at * size_of::<T>()) as u64)).and_then(|_| f.read_exact(b)).map_err(|e| format!("{name}: {e}"))?;
    Ok(v)
}

/// ln(sum of exp) of the logits of a position.
fn lse(l: &[f32]) -> f64 {
    let top = l.iter().copied().fold(f32::MIN, f32::max);
    top as f64 + l.iter().map(|&x| ((x - top) as f64).exp()).sum::<f64>().ln()
}

/// How far two views of the same positions are apart.
#[derive(Default)]
struct Apart {
    /// Relative error of the taps, of each row from the second one on.
    taps: [Vec<f64>; TAPS],
    first: [f64; TAPS],
    /// The best token is the same; ln p of the token that follows, difference; half the sum of the differences of all probabilities (those outside the 64 as one); KL divergence.
    same: usize,
    next: Vec<f64>,
    tv: Vec<f64>,
    kl: Vec<f64>,
    /// First drafts that are the same, all of them that are, and how often each is what the text has.
    drafts: [usize; 5],
}

impl Apart {
    fn add(&mut self, o: Apart) {
        self.taps.iter_mut().zip(o.taps).for_each(|(a, b)| a.extend(b));
        self.first = std::array::from_fn(|k| self.first[k].max(o.first[k]));
        self.same += o.same;
        self.next.extend(o.next);
        self.tv.extend(o.tv);
        self.kl.extend(o.kl);
        self.drafts.iter_mut().zip(o.drafts).for_each(|(a, b)| *a += b);
    }

    fn show(&self, what: &str) {
        let q = |v: &[f64], p: f64| {
            let mut v = v.to_vec();
            v.sort_by(f64::total_cmp);
            v.get(((v.len().max(1) - 1) as f64 * p) as usize).copied().unwrap_or(f64::NAN)
        };
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        let rms = |v: &[f64]| mean(&v.iter().map(|x| x * x).collect::<Vec<_>>()).sqrt();
        let n = self.tv.len();
        let each = |f: &dyn Fn(usize) -> f64| (0..TAPS).map(|k| format!("{:.4}", f(k))).collect::<Vec<_>>().join(" ");
        println!("{what}: {n} positions");
        println!("  taps of layers 37, 38, 39, relative error of a row: median {}, 95 % below {}; row 0: {}", each(&|k| q(&self.taps[k], 0.5)), each(&|k| q(&self.taps[k], 0.95)), each(&|k| self.first[k]));
        println!(
            "  next token: the same best one in {:.2} %; ln p of the one that follows {:+.4} on average, rms {:.4}; share of the probability that lies elsewhere: mean {:.4}, median {:.4}, 95 % below {:.4}; KL {:.5} nats",
            100.0 * self.same as f64 / n as f64, mean(&self.next), rms(&self.next), mean(&self.tv), q(&self.tv, 0.5), q(&self.tv, 0.95), mean(&self.kl)
        );
        if self.drafts[4] > 0 {
            let share = |i: usize| 100.0 * self.drafts[i] as f64 / self.drafts[4] as f64;
            println!("  drafter, {} positions: the first draft is the same in {:.2} %, all five in {:.2} %; the first one is the text's next token in {:.2} %, with the taps of windows of one row in {:.2} %", self.drafts[4], share(0), share(1), share(2), share(3));
        }
    }
}

/// The texts of the shards in `dir` against windows of one row, and against those the same texts in windows of `window` rows: so far are two exact ways apart. With a drafter also what it writes with the taps.
pub(crate) fn check(eng: &mut Engine, dir: &Path, window: usize, draft: bool) -> Result<(), String> {
    let mut total = [Apart::default(), Apart::default()];
    for (_, shard) in shards(dir)? {
        for (name, at, n, head) in index(&shard)? {
            let ids: Vec<u32> = load(&shard, "tokens.u32", at, n)?;
            let (values, scale): (Vec<u16>, Vec<f32>) = (load(&shard, "taps.f16", at * TAPS * D, n * TAPS * D)?, load(&shard, "scale.f32", at * TAPS, n * TAPS)?);
            let tap = |k: usize| (0..n).flat_map(|r| values[(r * TAPS + k) * D..][..D].iter().map(|&v| ds_quant::fp::f16_to_f32(v) * scale[r * TAPS + k]).collect::<Vec<_>>()).collect();
            let dumped = Seen { taps: std::array::from_fn(tap), id: load(&shard, "top_id.u32", at * TOP, n * TOP)?, logit: load(&shard, "top_logit.f32", at * TOP, n * TOP)?, all: load(&shard, "lse.f32", at, n)? };
            let mut other = Seen { taps: Default::default(), id: Vec::new(), logit: Vec::new(), all: Vec::new() };
            other.taps = eng.in_windows(&ids, window, &mut |_, l| {
                let mut best: Vec<u32> = (0..l.len() as u32).collect();
                let order = |a: &u32, b: &u32| l[*b as usize].total_cmp(&l[*a as usize]).then(a.cmp(b));
                best.select_nth_unstable_by(TOP - 1, order);
                best.truncate(TOP);
                best.sort_by(order);
                other.logit.extend(best.iter().map(|&i| l[i as usize]));
                other.id.extend(best);
                other.all.push(lse(l) as f32);
            })?;
            let seen = [dumped, other];
            let mut apart = [Apart::default(), Apart::default()];
            let taps = eng.in_windows(&ids, 1, &mut |p, l| {
                let all = lse(l);
                let best = (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a))).unwrap_or(0) as u32;
                for (s, a) in seen.iter().zip(&mut apart) {
                    let (id, logit) = (&s.id[p * TOP..][..TOP], &s.logit[p * TOP..][..TOP]);
                    a.same += (id[0] == best) as usize;
                    let (mut tv, mut kl, mut rest) = (0.0, 0.0, [1.0, 1.0]);
                    for (&i, &x) in id.iter().zip(logit) {
                        let (mine, its) = ((l[i as usize] as f64 - all).exp(), (x as f64 - s.all[p] as f64).exp());
                        tv += (mine - its).abs() / 2.0;
                        kl += mine * (mine / its).ln();
                        rest = [rest[0] - mine, rest[1] - its];
                    }
                    let [mine, its] = rest.map(|r| r.max(1e-9));
                    a.tv.push(tv + (mine - its).abs() / 2.0);
                    a.kl.push(kl + mine * (mine / its).ln());
                    if let Some(k) = ids.get(p + 1).and_then(|t| id.iter().position(|i| i == t)) {
                        a.next.push(logit[k] as f64 - s.all[p] as f64 - (l[id[k] as usize] as f64 - all));
                    }
                }
            })?;
            for (s, a) in seen.iter().zip(&mut apart) {
                for k in 0..TAPS {
                    for (p, (x, y)) in s.taps[k].chunks(D).zip(taps[k].chunks(D)).enumerate() {
                        let sum = |f: &dyn Fn(usize) -> f64| (0..D).map(f).sum::<f64>();
                        let e = (sum(&|i| (x[i] as f64 - y[i] as f64).powi(2)) / sum(&|i| (y[i] as f64).powi(2))).sqrt();
                        if p == 0 { a.first[k] = e } else { a.taps[k].push(e) }
                    }
                }
            }
            if draft {
                let real = eng.drafts(&ids, &taps)?;
                for (s, a) in seen.iter().zip(&mut apart) {
                    // the draft behind position p is of the token at p + 1
                    let its = eng.drafts(&ids, &s.taps)?;
                    for (p, (x, y)) in (1..).zip(its.iter().zip(&real)).filter(|(p, _)| p + 1 >= head && p + 1 < n) {
                        let (d, r) = (x.tokens.first(), y.tokens.first());
                        for (i, yes) in [d == r, x.tokens == y.tokens, d == Some(&ids[p + 1]), r == Some(&ids[p + 1]), true].into_iter().enumerate() {
                            a.drafts[i] += yes as usize;
                        }
                    }
                }
            }
            apart.iter().zip(["shard", "windows"]).for_each(|(a, w)| a.show(&format!("CHECK {name}, {w}")));
            total.iter_mut().zip(apart).for_each(|(t, a)| t.add(a));
        }
    }
    total[0].show("CHECK all, the shards against windows of one row");
    total[1].show(&format!("CHECK all, windows of {window} rows against windows of one row"));
    Ok(())
}
