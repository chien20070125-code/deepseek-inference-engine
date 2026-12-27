//! `dsrs bench-xs`: the experts of a window, each read once (kernels/xs.cu), against a group of matrices for every row, with made-up weights and picks.
use crate::k1cli::{die, header, med3, ok, opt, opt_list, opt_num};
use ds_cuda::xs::{bench, How, Step};
use ds_cuda::{synth, DevBuf, WFmt};

const D: usize = 5120;
const FF: usize = 2304;

const USAGE: &str = "dsrs bench-xs --fmt <gate and up>/<down>,.. [--fe 2304] [--t 1,2,3,4] [--distinct 6,10,14,18] [--pool-mb 1500] [--floor GB/s] [--reps 20] [--check]
  the experts' step of 24 layers behind each other in a graph, for windows of --t rows that want --distinct experts; --fe 1280 and 1024: the halves of two cards";

struct Case {
    name: String,
    steps: Vec<Step>,
    /// Bytes of all experts that the rows want, and of the different ones.
    bytes: (f64, f64),
}

fn x_rows(t: usize) -> Vec<f32> {
    let mut r = synth::Rng::new(5);
    (0..t * D).map(|_| r.unit()).collect()
}

fn run_case(c: &Case, t: usize, per: f64, reps: usize, floor: f64, checked: bool) {
    let x = x_rows(t);
    let us = |what: i32, how: How| med3(|| ok(bench(&c.steps, t, what, how, reps, &x, None))) * 1e3 / per;
    let (g0, s0, d0, a0) = (us(1, How::Rows), us(2, How::Rows), us(4, How::Rows), us(7, How::Rows));
    print!("{} | rows {g0:.1} + {s0:.1} + {d0:.1} = {a0:.1} us (floor {:.1})", c.name, c.bytes.0 / per / floor / 1e3);
    if t <= ds_cuda::xs::ROWS {
        let (g1, d1, a1) = (us(1, How::Once), us(4, How::Once), us(5, How::Once));
        let (g2, d2) = (us(1, How::Copies), us(4, How::Copies));
        print!(" | once {g1:.1} + {d1:.1} = {a1:.1} (floor {:.1}; copies alone {g2:.1} + {d2:.1}) | {:.2} of the time", c.bytes.1 / per / floor / 1e3, a1 / a0);
    }
    println!();
    if checked && t <= ds_cuda::xs::ROWS {
        let last = &c.steps[c.steps.len() - 1..];
        let (mut a, mut b) = (vec![0f32; t * 6 * D], vec![0f32; t * 6 * D]);
        ok(bench(last, t, 7, How::Rows, 0, &x, Some(&mut a)));
        ok(bench(last, t, 5, How::Once, 0, &x, Some(&mut b)));
        let mut worst = 0f64;
        for (i, (a, b)) in a.chunks(D).zip(b.chunks(D)).enumerate().filter(|(i, _)| !last[0].blob[i / 6][i % 6].is_null()) {
            let (dd, rr) = a.iter().zip(b).fold((0f64, 0f64), |s, (a, b)| (s.0 + ((a - b) as f64).powi(2), s.1 + (*a as f64).powi(2)));
            let e = (dd / rr).sqrt();
            if !(e < 1e-3) {
                println!("  row {} expert {}: {e:.2e} off, {:?} for {:?}", i / 6, i % 6, &b[..4], &a[..4]);
            }
            worst = if e.is_nan() { f64::NAN } else { worst.max(e) };
        }
        println!("  the last step's results are at most {worst:.2e} off (relative L2 of an expert's output)");
    }
}

fn made_up(args: &[String], ts: &[usize], floor: f64, reps: usize) {
    let fe: usize = opt_num(args, "--fe", FF);
    for f in opt(args, "--fmt").unwrap().split(',') {
        let (a, b) = f.split_once('/').unwrap_or_else(|| die("--fmt a/b"));
        let [fg, fd] = [a, b].map(|n| WFmt::from_name(n).unwrap_or_else(|| die("unknown format")));
        let (gu, dn) = (fe * fg.row_bytes(D), D * fd.row_bytes(fe));
        let blob = 2 * gu + dn;
        let n = (opt_num(args, "--pool-mb", 1500.0f64) * 1e6 / blob as f64).ceil() as usize;
        let pool = ok(DevBuf::new(n * blob));
        let four: Vec<Vec<u8>> = (0..4u64).map(|s| [synth::matrix(fg, fe, D, 11 + s), synth::matrix(fg, fe, D, 31 + s), synth::matrix(fd, D, fe, 51 + s)].concat()).collect();
        for i in 0..n {
            ok(pool.upload(i * blob, &four[i % 4]));
        }
        for &t in ts {
            let list: Vec<usize> = match opt(args, "--distinct") {
                Some(_) => opt_list(args, "--distinct", ""),
                None => match t { 1 => vec![6], 2 => vec![9, 12], 3 => vec![13, 18], _ => vec![16, 24] },
            };
            for u in list.into_iter().filter(|&u| u >= 6 && u <= 6 * t) {
                let steps_n = 24;
                let steps: Vec<Step> = (0..steps_n).map(|i| {
                    let mut s = Step { fmt_gu: fg.id(), fmt_down: fd.id(), fe: fe as i32, up_off: gu as u32, down_off: 2 * gu as u32, pad: 0, blob: [[std::ptr::null(); 6]; 8] };
                    // row r has experts from r (u - 6) / (t - 1) on: all u are wanted, and neighbours share some
                    for r in 0..t {
                        let from = if t > 1 { r * (u - 6) / (t - 1) } else { 0 };
                        for k in 0..6 {
                            s.blob[r][k] = pool.at((i * u + from + (k * 5 + r) % 6) % n * blob) as *const _;
                        }
                    }
                    s
                }).collect();
                let c = Case { name: format!("{f} {fe} units, {t} rows, {u} experts"), steps, bytes: ((steps_n * t * 6 * blob) as f64, (steps_n * u * blob) as f64) };
                run_case(&c, t, steps_n as f64, reps, floor, args.iter().any(|a| a == "--check"));
            }
        }
    }
}

pub fn run(args: &[String]) {
    if args.is_empty() || args.iter().any(|a| a == "--help") {
        println!("{USAGE}");
        return;
    }
    header("bench-xs");
    let (ts, floor, reps) = (opt_list::<usize>(args, "--t", "1,2,3,4"), opt_num(args, "--floor", 1696.6f64), opt_num(args, "--reps", 20usize));
    made_up(args, &ts, floor, reps);
}
