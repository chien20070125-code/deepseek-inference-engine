//! Milliseconds of the parts of a round: from the logs of the engine, and as a file.

use crate::seen::Seen;
use std::collections::HashMap;

/// Rows of a window that are known of.
pub const ROWS: usize = 8;
/// Each list of cases is kept as so many equally likely ones.
const CASES: usize = 40;

/// Windows by rows, from 1 on.
#[derive(Clone, Default, Debug, PartialEq)]
pub struct Times {
    /// The layers here, as if no draft was made beside them, and those of the worker: cases in rising order, all equally likely.
    pub here: Vec<Vec<f64>>,
    pub there: Vec<Vec<f64>>,
    /// The link there and back.
    pub link: Vec<f64>,
    /// ms that a draft takes from the layers here, for every ms beside them.
    pub slow: Vec<f64>,
    /// From the end of the layers here until the window is handed over.
    pub send: f64,
    /// From a check to the next window, if the trunk is idle.
    pub start: f64,
    /// Between two windows at the worker.
    pub turn: f64,
    /// From the worker's answer to the check.
    pub check: f64,
    /// All logits for a choice: how often in a round, and how long.
    pub all: [f64; 2],
    /// From the check until a draft runs; the draft alone; as many times longer beside the trunk.
    pub seed: f64,
    pub draft: f64,
    pub beside: f64,
}

pub fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn mid(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

/// The number behind `key` in a line.
fn after(s: &str, key: &str) -> Option<f64> {
    let s = &s[s.find(key)? + key.len()..];
    s.split(|c: char| !(c.is_ascii_digit() || c == '.')).find(|x| !x.is_empty())?.parse().ok()
}

/// The lines of a log with DSRS_LOG=1: ms, and what happened.
fn events(file: &str) -> Vec<(f64, String)> {
    let s = String::from_utf8_lossy(&std::fs::read(file).unwrap_or_else(|e| panic!("{file}: {e}"))).into_owned();
    s.lines().filter_map(|l| l.strip_prefix("LOG ")?.split_once(' ').and_then(|(t, w)| Some((t.parse().ok()?, w.trim().to_string())))).collect()
}

/// Lists by the rows of a window.
type ByRows<T> = Vec<Vec<T>>;

/// What the logs of the main program and of the worker say about the replies that were written alone, without the first `warm` of them.
pub fn read(main: &str, worker: &str, warm: usize) -> (Times, Seen) {
    let ev = events(main);
    let (mut here, mut there, mut link): (ByRows<(f64, f64, f64)>, ByRows<f64>, ByRows<f64>) = (vec![vec![]; ROWS], vec![vec![]; ROWS], vec![vec![]; ROWS]);
    let (mut send, mut start, mut check, mut all, mut seed, mut alone, mut beside) = (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    let (mut seen, mut from, mut replies) = (Seen::default(), 0, 0);
    for end in ev.iter().enumerate().filter(|(_, e)| e.1.starts_with("reply of seat")).map(|x| x.0) {
        let part = &ev[std::mem::replace(&mut from, end + 1)..end];
        let mut seats = part.iter().filter_map(|e| e.1.strip_prefix("draft for seat "));
        let one = seats.next().map_or(false, |a| seats.all(|b| b == a));
        replies += (one && part.len() > 100) as usize;
        if !one || part.len() <= 100 || replies <= warm {
            continue;
        }
        // windows here: start, end, rows, ms of experts on the CPU; drafts: start, end
        let (mut runs, mut drafts): (Vec<(f64, f64, usize, f64)>, Vec<(f64, f64)>) = (vec![], vec![]);
        let (mut run, mut cpu, mut draft, mut got, mut checked, mut rows) = ((0.0, 1), 0.0, None, None, None, HashMap::new());
        let (mut begun, mut to_seed) = (None, None);
        for (t, w) in part {
            let t = *t;
            if let Some(x) = w.strip_prefix("window at ") {
                run = (t, after(x, "of").unwrap() as usize);
                begun.get_or_insert(t);
                start.extend(checked.take().map(|c| t - c));
            } else if w.starts_with("graph") {
                cpu = after(w, "experts here").unwrap_or(0.0);
            } else if w == "done" {
                runs.push((run.0, t, run.1, cpu));
            } else if let Some(x) = w.strip_prefix("sent ") {
                rows.insert(x.parse::<usize>().unwrap(), run.1);
                send.push(t - runs.last().unwrap().1);
            } else if w.starts_with("got ") {
                if let Some(&n) = rows.get(&(after(w, "got").unwrap() as usize)) {
                    there[n - 1].push(after(w, "worker").unwrap());
                    link[n - 1].push(after(w, "link").unwrap());
                }
                got = Some(t - after(w, ", here").unwrap());
            } else if w.starts_with("all logits") {
                all.push(after(w, ": ").unwrap());
            } else if let Some(x) = w.strip_prefix("checked: ") {
                let right = w.ends_with("right");
                seen.round(t, after(x, "").unwrap() as usize, right);
                check.extend(got.take().map(|g| t - g));
                (checked, to_seed) = ((!right).then_some(t), Some(t));
            } else if w.starts_with("draft for") {
                draft = Some(t);
                seed.extend(to_seed.take().map(|c| t - c));
            } else if w.starts_with("drafted") {
                drafts.extend(draft.take().map(|d| (d, t)));
                checked = None; // the next window may have waited for it
            }
        }
        seen.end(begun.unwrap());
        let over = |a: (f64, f64), b: (f64, f64)| (a.1.min(b.1) - a.0.max(b.0)).max(0.0);
        for d in &drafts {
            let o: f64 = runs.iter().map(|r| over(*d, (r.0, r.1))).sum();
            if o < 0.02 { alone.push(d.1 - d.0) } else if o > 0.98 * (d.1 - d.0) { beside.push(d.1 - d.0) }
        }
        for r in &runs {
            here[r.2 - 1].push((r.1 - r.0, r.3, drafts.iter().map(|d| over(*d, (r.0, r.1))).sum()));
        }
    }
    // what a draft takes from the trunk: by the medians without the experts that the CPU computed
    let slow: Vec<Option<f64>> = here
        .iter()
        .map(|v| {
            let of = |f: &dyn Fn(f64) -> bool| v.iter().filter(|x| f(x.2)).map(|x| x.0 - x.1).collect::<Vec<_>>();
            let (without, with) = (of(&|o| o < 0.1), of(&|o| o > 1.0));
            let long = mean(&v.iter().filter(|x| x.2 > 1.0).map(|x| x.2).collect::<Vec<_>>());
            (without.len().min(with.len()) >= 20).then(|| ((mid(&with) - mid(&without)) / long).max(0.0))
        })
        .collect();
    let known = mean(&slow.iter().flatten().copied().collect::<Vec<_>>());
    let slow: Vec<f64> = slow.into_iter().map(|s| s.unwrap_or(known)).collect();
    let here = here.iter().zip(&slow).map(|(v, s)| v.iter().map(|(ms, _, o)| ms - s * o).collect()).collect();
    // the worker's own log: from the end of a window's layers until the next one starts, if that was waiting
    let (mut turn, mut last) = (vec![], None);
    for (t, w) in events(worker) {
        if w.ends_with(": run") {
            last = Some(t);
        } else if w.contains("rows, here for") {
            turn.extend(last.take().filter(|_| after(&w, "here for").unwrap() > 0.3).map(|l| t - l));
        }
    }
    // (once in a while a message takes many times as long)
    let usual = |v: &Vec<f64>| if v.is_empty() { vec![] } else { vec![mean(&v.iter().copied().filter(|x| *x < 3.0 * mid(v)).collect::<Vec<_>>())] };
    let t = Times {
        here: cases(here),
        there: cases(there),
        link: grown(link.iter().map(usual).collect()).iter().map(|v| v[0]).collect(),
        slow,
        send: mean(&send),
        start: mid(&start),
        turn: mid(&turn),
        check: mid(&check),
        all: [all.len() as f64 / seen.rounds.max(1) as f64, mean(&all)],
        seed: mid(&seed),
        draft: mean(&alone),
        beside: mean(&beside) / mean(&alone),
    };
    (t, seen)
}

/// Every list as [`CASES`] means of its parts, in rising order.
fn cases(mut v: ByRows<f64>) -> ByRows<f64> {
    for v in v.iter_mut().filter(|v| v.len() >= 20) {
        v.sort_by(f64::total_cmp);
        let n = v.len();
        *v = (0..CASES).map(|i| (i * n / CASES, ((i + 1) * n / CASES).max(i * n / CASES + 1))).map(|(a, b)| mean(&v[a..b])).collect();
    }
    grown(v)
}

/// Rows of which there are too few cases get those of the ones before, longer by the last step known.
fn grown(mut v: ByRows<f64>) -> ByRows<f64> {
    for n in 1..v.len() {
        if v[n].is_empty() || (v[n].len() > 1 && v[n].len() < 20) {
            let step = if n > 1 { mean(&v[n - 1]) - mean(&v[n - 2]) } else { 1.0 };
            v[n] = v[n - 1].iter().map(|x| x + step).collect();
        }
    }
    v
}

/// Numbers for windows of 1, 2, .. rows, as 3.4/4.6/-/7: `-` is not known, and lies on a line between the others.
pub fn table(s: &str) -> Vec<f64> {
    let known: Vec<(usize, f64)> = s.split('/').enumerate().filter_map(|(i, x)| Some((i, x.trim().parse().ok()?))).collect();
    let at = |i: usize| {
        let k = known.iter().rposition(|x| x.0 <= i).unwrap_or(0).min(known.len().saturating_sub(2));
        let (a, b) = (known[k], known.get(k + 1).copied().unwrap_or((known[k].0 + 1, known[k].1)));
        a.1 + (b.1 - a.1) * (i as f64 - a.0 as f64) / (b.0 - a.0) as f64
    };
    (0..ROWS).map(at).collect()
}

/// `then:now`, two tables of the same measurement: every window takes so much longer or less.
pub fn shift(v: &mut [Vec<f64>], s: &str) {
    let (then, now) = s.split_once(':').expect("two tables, then:now");
    v.iter_mut().zip(table(then).iter().zip(table(now))).for_each(|(v, (a, b))| v.iter_mut().for_each(|x| *x += b - a));
}

const HEAD: &str = "# ms, from the logs of replies written alone (flow .. --logs .. --save): <kind> here|there <rows>: 40 equally likely cases; link and slow by rows; then
# send, start, turn, check, how often all logits are asked for in a round and how long that takes, seed, draft, how many times longer it takes beside the trunk;
# measured: tokens, rounds, right guesses, ms, ms and number of rounds behind a wrong guess and behind a right one\n";

pub fn save(file: &str, kinds: &[(&str, &Times, &Seen)]) {
    let line = |v: &[f64]| v.iter().map(|x| format!(" {}", (x * 1e4).round() / 1e4)).collect::<String>();
    let mut s = HEAD.to_string();
    for (k, t, seen) in kinds {
        for (what, v) in [("here", &t.here), ("there", &t.there)] {
            // rows that no window had are a guess: of these only the first
            let known = 1 + (1..ROWS).take_while(|&n| v[n].iter().zip(&v[n - 1]).any(|(a, b)| (a - b - v[n][0] + v[n - 1][0]).abs() > 1e-9)).count();
            (0..(known + 1).min(ROWS)).for_each(|n| s += &format!("{k} {what} {}{}\n", n + 1, line(&v[n])));
        }
        s += &format!("{k} link{}\n{k} slow{}\n", line(&t.link), line(&t.slow));
        s += &format!("{k} rest{}\n", line(&[t.send, t.start, t.turn, t.check, t.all[0], t.all[1], t.seed, t.draft, t.beside]));
        let [(a, n), (b, m)] = seen.behind;
        s += &format!("{k} measured{}\n", line(&[seen.tokens as f64, seen.rounds as f64, seen.hits as f64, seen.total, a, n as f64, b, m as f64]));
    }
    std::fs::write(file, s).unwrap_or_else(|e| panic!("{file}: {e}"));
}

pub fn open(file: &str, kind: &str) -> (Times, Seen) {
    let text = std::fs::read_to_string(file).unwrap_or_else(|e| panic!("{file}: {e}"));
    let (mut t, mut seen) = (Times { here: vec![vec![]; ROWS], there: vec![vec![]; ROWS], ..Default::default() }, Seen::default());
    for l in text.lines() {
        let mut w = l.split_whitespace();
        if w.next() != Some(kind) {
            continue;
        }
        let what = w.next().unwrap_or("");
        let v: Vec<f64> = w.map(|x| x.parse().unwrap_or_else(|_| panic!("{file}: {l}"))).collect();
        match what {
            "here" => t.here[v[0] as usize - 1] = v[1..].to_vec(),
            "there" => t.there[v[0] as usize - 1] = v[1..].to_vec(),
            "link" => t.link = v,
            "slow" => t.slow = v,
            "rest" => (t.send, t.start, t.turn, t.check, t.all, t.seed, t.draft, t.beside) = (v[0], v[1], v[2], v[3], [v[4], v[5]], v[6], v[7], v[8]),
            "measured" => (seen.tokens, seen.rounds, seen.hits, seen.total, seen.behind) = (v[0] as usize, v[1] as usize, v[2] as usize, v[3], [(v[4], v[5] as usize), (v[6], v[7] as usize)]),
            _ => panic!("{file}: {l}"),
        }
    }
    assert!(!t.link.is_empty(), "{file}: nothing about {kind}");
    (t.here, t.there) = (grown(t.here), grown(t.there));
    (t, seen)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_and_shifts() {
        assert_eq!(table("1/2/-/6"), [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]);
        assert_eq!(table("3"), [3.0; 8]);
        let mut v = vec![vec![1.0, 2.0], vec![3.0]];
        shift(&mut v, "1/2:0.5/2.5");
        assert_eq!(v, [vec![0.5, 1.5], vec![3.5]]);
    }

    #[test]
    fn a_log_of_one_reply() {
        let d = std::env::temp_dir().join(format!("flow-{}", std::process::id()));
        let (main, worker, out) = (d.with_extension("main"), d.with_extension("worker"), d.with_extension("times"));
        // twenty-five rounds of 8 ms, each: a draft begins, a window of a row here (3 ms, 0.5 of them experts), the worker (4 ms), the check
        let mut log = String::from("LOG 0.000 draft for seat 0\n");
        for i in 0..25 {
            let t = 8.0 * i as f64;
            for (at, what) in [(0.2, "window at 7 of 1 rows".to_string()), (1.5, "drafted for seat 0".into()), (3.1, "  graph 2.9 ms, launch 0.01, Engram 0.05, 2 experts here 0.500, copies 0.01".into()), (3.2, "  done".into()),
                               (3.3, format!("  sent {i}")), (7.6, format!("got {i}: worker 4.000 ms, link 0.300, waited there 0.010, here 0.000")), (7.9, "checked: 2 tokens, guess wrong".into()), (7.95, "draft for seat 0".into())] {
                log += &format!("LOG {:.3} {what}\n", t + at);
            }
        }
        std::fs::write(&main, log + "LOG 200.000 reply of seat 0 ends: Counts\n").unwrap();
        std::fs::write(&worker, "LOG 1.0 RUN 1: run\nLOG 1.2 RUN 2: 1 rows, here for 0.500 ms\n").unwrap();
        let f = |p: &std::path::PathBuf| p.to_str().unwrap().to_string();
        let (t, seen) = read(&f(&main), &f(&worker), 0);
        assert_eq!((seen.tokens, seen.rounds, seen.hits, seen.behind[0].1), (50, 25, 0, 24));
        assert!((seen.total - (199.9 - 0.2)).abs() < 1e-6 && (mean(&t.here[0]) - 3.0).abs() < 1e-6 && (mean(&t.there[0]) - 4.0).abs() < 1e-6);
        assert!((t.link[0] - 0.3).abs() < 1e-6 && (t.start - 0.3).abs() < 1e-6 && (t.check - 0.3).abs() < 1e-6 && (t.send - 0.1).abs() < 1e-6 && (t.turn - 0.2).abs() < 1e-6 && (t.seed - 0.05).abs() < 1e-6);
        save(&f(&out), &[("zh", &t, &seen)]);
        let (u, again) = open(&f(&out), "zh");
        assert_eq!((again.tokens, again.rounds), (50, 25));
        assert!((0..ROWS).all(|n| (mean(&t.here[n]) - mean(&u.here[n])).abs() < 1e-3 && (t.link[n] - u.link[n]).abs() < 1e-3));
        [main, worker, out].iter().for_each(|p| std::fs::remove_file(p).unwrap());
    }
}
