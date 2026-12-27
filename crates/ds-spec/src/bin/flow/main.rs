//! How fast the rules for drafts and guesses write a single reply, and the best thresholds for given times and chances: tools/flow/README.md.

mod chances;
mod seen;
mod sim;
mod times;

use chances::Place;
use ds_sample::rng::Xoshiro256StarStar;
use ds_spec::Config;
use seen::Seen;
use sim::simulate;
use std::sync::atomic::{AtomicUsize, Ordering};
use times::{mean, Times};

const USAGE: &str = "flow <folder with zh.chances, en.chances, co.chances> <times.txt> [options]     the best thresholds for these
  --here then:now, --there then:now   two tables of the graph alone, ms for windows of 1, 2, .. rows as 2.9/3.9/-/6.0: every window here, or at the worker, takes so much
                                      longer or less than when times.txt was made
  --link a/b/c                        ms of the link there and back
  --draft ms, --beside x, --slow ms   a draft alone; how many times longer one takes beside the layers here, and what it takes from them
  --logs <folder>                     times from the logs of a run with DSRS_LOG=1 (<kind>.err and <kind>.worker.txt) instead
  --warm n                            replies at the beginning of a log that do not count (4)
  --save                              write these times to times.txt
  --choose-by <folder>                the thresholds are chosen by the chances from there, and scored by the others: what a gain is worth on replies it was not chosen by
flow pack <file> <records of dsrs gpu-generate --chances ..>     several records as one file of chances";

const KINDS: [(&str, &str); 3] = [("zh", "Chinese"), ("en", "English"), ("co", "code")];

/// The thresholds until 2026-12-27, with which the logs of times.txt were written.
fn old() -> Config {
    Config { conf_min: 0.5, cum_min: 0.4, max_drafts: 3, skip_below: 0.75, cool_down: true, guess_rows: 3, guess_min: 0.2, guess_floor: 0.5, guess_cum: 0.4, solo: false, ..Config::default() }
}

/// A kind of text.
struct Kind {
    t: Times,
    text: Vec<Vec<Place>>,
}

impl Kind {
    /// `seeds`: for 3,600 positions, fewer for more.
    fn write(&self, text: &[Vec<Place>], c: &Config, seeds: u64) -> Seen {
        let n = self.text.iter().map(|r| r.len() as u64).sum::<u64>().max(1);
        simulate(&self.t, text, *c, (seeds * 3600 / n).max(2))
    }
    fn rate(&self, c: &Config, seeds: u64) -> f64 {
        self.write(&self.text, c, seeds).rate()
    }
    /// What `c` gives more than `than`, in %, and how far that may be off because the replies are these and not others (one after the other left out).
    fn gain(&self, c: &Config, than: &Config) -> (f64, f64) {
        let one = |c: &Config| -> Vec<Seen> { self.text.chunks(1).map(|r| self.write(r, c, 200)).collect() };
        let (a, b, n) = (one(than), one(c), self.text.len());
        let of = |v: &[Seen], but: usize| { let mut s = Seen::default(); v.iter().enumerate().filter(|x| x.0 != but).for_each(|x| s.add(x.1)); s.rate() };
        let g = |but: usize| 100.0 * (of(&b, but) / of(&a, but) - 1.0);
        let without: Vec<f64> = (0..n).map(g).collect();
        let m = mean(&without);
        (g(n), ((n as f64 - 1.0) / n as f64 * without.iter().map(|x| (x - m) * (x - m)).sum::<f64>()).sqrt())
    }
}

/// `f` of every case, on 8 threads.
fn many<T: Sync, R: Send>(v: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let work = || std::iter::from_fn(|| v.get(next.load(Ordering::Relaxed)).and_then(|_| { let i = next.fetch_add(1, Ordering::Relaxed); v.get(i).map(|x| (i, f(x))) })).collect::<Vec<_>>();
    let mut all: Vec<(usize, R)> = std::thread::scope(|s| (0..8).map(|_| s.spawn(work)).collect::<Vec<_>>().into_iter().flat_map(|h| h.join().unwrap()).collect());
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

/// For `--rule`.
fn written(c: &Config) -> String {
    format!(
        "conf={:.2},cum={:.2},max={},skip={:.2},cool={},rows={},gmin={:.2},gfloor={:.2},gcum={:.2},solo={}",
        c.conf_min, c.cum_min, c.max_drafts, c.skip_below, c.cool_down, c.guess_rows, c.guess_min, c.guess_floor, c.guess_cum, c.solo
    )
}

/// The thresholds that are best on average, by trying changes at random; `score`: how good, with so many seeds.
fn thresholds(from: Config, score: &(dyn Fn(&Config, u64) -> f64 + Sync)) -> Config {
    let found = many(&(1..=8).collect::<Vec<u64>>(), |&seed| {
        let mut r = Xoshiro256StarStar::new(seed);
        let mut u = move || (r.next_u64() >> 11) as f32 / (1u64 << 53) as f32;
        let mut c = from;
        let mut best = score(&c, 10);
        const N: usize = 250;
        for i in 0..N {
            let mut x = c;
            let size = 0.5 * (1.0 - i as f32 / N as f32) + 0.05;
            for _ in 0..1 + (u() * 2.0) as usize {
                let d = size * (u() + u() - 1.0);
                let by = |v: &mut f32| *v = (*v + d).clamp(0.0, 1.01);
                match (u() * 9.0) as usize {
                    0 => by(&mut x.conf_min),
                    1 => by(&mut x.cum_min),
                    2 => by(&mut x.skip_below),
                    3 => by(&mut x.guess_min),
                    4 => by(&mut x.guess_floor),
                    5 => by(&mut x.guess_cum),
                    6 => x.max_drafts = 1 + (u() * 4.0) as usize,
                    7 => x.guess_rows = 1 + (u() * 5.0) as usize,
                    _ => x.cool_down = !x.cool_down,
                }
            }
            let s = score(&x, 10);
            if s >= best {
                (c, best) = (x, s);
            }
        }
        (score(&c, 60), c)
    });
    found.into_iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap().1
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.first().is_some_and(|x| x == "pack") && a.len() > 2 {
        let replies: Vec<Vec<Place>> = a[2..].iter().flat_map(|f| chances::load(f)).collect();
        println!("{}: {} replies, {} positions", a[1], replies.len(), replies.iter().map(|r| r.len()).sum::<usize>());
        return std::fs::write(&a[1], chances::pack(&replies)).unwrap_or_else(|e| panic!("{}: {e}", a[1]));
    }
    let [dir, file, ..] = &a[..] else {
        eprintln!("{USAGE}");
        std::process::exit(2);
    };
    let get = |k: &str| a.iter().position(|x| x == k).map(|i| a.get(i + 1).unwrap_or_else(|| panic!("{k} needs a value")).as_str());
    let number = |k: &str| get(k).map(|x| x.parse::<f64>().unwrap_or_else(|_| panic!("{k}: a number")));
    let warm = number("--warm").unwrap_or(4.0) as usize;
    let mut all: Vec<(Kind, Seen)> = KINDS
        .iter()
        .map(|(k, _)| {
            let (t, seen) = get("--logs").map_or_else(|| times::open(file, k), |d| times::read(&format!("{d}/{k}.err"), &format!("{d}/{k}.worker.txt"), warm));
            (Kind { t, text: chances::load(&format!("{dir}/{k}.chances")) }, seen)
        })
        .collect();
    if a.iter().any(|x| x == "--save") {
        times::save(file, &KINDS.iter().zip(&all).map(|(k, x)| (k.0, &x.0.t, &x.1)).collect::<Vec<_>>());
    }
    println!("the logs, and the rules they were written with (before 2026-12-27) on these chances; alike only if the chances are of the same prompts");
    for ((k, s), (_, name)) in all.iter().zip(KINDS) {
        println!("{name:<8} measured:  {}\n{:<8} simulated: {}", s.line(), "", k.write(&k.text, &old(), 100).line());
    }
    for (k, _) in &mut all {
        let t = &mut k.t;
        get("--link").iter().for_each(|l| t.link = times::table(l));
        number("--draft").iter().for_each(|x| t.draft = *x);
        number("--beside").iter().for_each(|x| t.beside = *x);
        number("--slow").iter().for_each(|x| t.slow = vec![x / (t.draft * t.beside); times::ROWS]);
        get("--here").iter().for_each(|s| times::shift(&mut t.here, s));
        get("--there").iter().for_each(|s| times::shift(&mut t.there, s));
    }
    let kinds: Vec<Kind> = all.into_iter().map(|x| x.0).collect();
    let by: Vec<Kind> = kinds.iter().zip(KINDS).map(|(k, (n, _))| Kind { t: k.t.clone(), text: get("--choose-by").map_or_else(|| k.text.clone(), |d| chances::load(&format!("{d}/{n}.chances"))) }).collect();
    let table = |f: &dyn Fn(&Times) -> &Vec<Vec<f64>>| (0..5).map(|n| format!("{:.2}", mean(&kinds.iter().map(|k| mean(&f(&k.t)[n])).collect::<Vec<_>>()))).collect::<Vec<_>>().join(" / ");
    println!("\nwindows of 1 to 5 rows, ms on average: here {}, at the worker {}", table(&|t| &t.here), table(&|t| &t.there));

    let now = Config::default();
    println!("{:<44}{}", "", KINDS.iter().map(|k| format!("{:>16}", k.1)).collect::<String>());
    println!("{:<44}{}", "the present rules, tokens a second", many(&kinds, |k| k.rate(&now, 200)).iter().map(|x| format!("{x:>16.1}")).collect::<String>());
    let say = |what: &str, c: &Config| {
        let g = many(&kinds, |k| k.gain(c, &now));
        println!("{what:<44}{}   mean {:+.1} %\n    --rule \"{}\"", g.iter().map(|(g, e)| format!("{g:>+8.1} +- {e:.1} %")).collect::<String>(), mean(&g.iter().map(|x| x.0).collect::<Vec<_>>()), written(c));
    };
    say("before 2026-12-27", &old());
    let base: Vec<f64> = by.iter().map(|k| k.rate(&now, 200)).collect();
    let score = |c: &Config, seeds: u64| mean(&by.iter().zip(&base).map(|(k, b)| k.rate(c, seeds) / b).collect::<Vec<_>>());
    for (solo, how) in [(false, "the best thresholds, drafts beside the trunk"), (true, "the best thresholds, solo drafts")] {
        say(how, &thresholds(Config { solo, ..now }, &score));
    }
}
