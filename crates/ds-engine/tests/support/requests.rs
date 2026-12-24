//! Requests through `Sessions`, one after the other on one seat, as a chat client sends them. In the exact mode the logits behind every
//! prompt must be, bit by bit, those of an engine that reads the prompt from its first token. Used by tests of ds-engine and ds-cli.

use ds_engine::sessions::{units_from_tokens, Files, How, Open, Sessions};
use ds_engine::Engine;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Rows of a block of the bulk reads. Their last bits depend on how the rows are cut, so all prompts read in bulk have a multiple of it.
const BLOCK: usize = 2048;
const LONG: usize = 3 * BLOCK;

/// A prompt, how many of its tokens came by a bulk read, and the logits behind it.
struct Asked {
    what: &'static str,
    prompt: Vec<u32>,
    bulk: usize,
    logits: Vec<f32>,
    /// Its last bits are others than after reading everything.
    near: bool,
}

struct Client<'a> {
    e: &'a mut Engine,
    s: Sessions,
    asked: Vec<Asked>,
}

impl Client<'_> {
    /// Send a prompt; the reply is `reply`. Returns the whole conversation.
    fn ask(&mut self, what: &'static str, prompt: Vec<u32>, reply: &[u32], bulk: usize, want: (How, usize)) -> Vec<u32> {
        let units = units_from_tokens(&prompt);
        let t0 = Instant::now();
        let o: Open = self.s.open(self.e, &units, &prompt).unwrap();
        let t1 = Instant::now();
        let logits = self.s.read(self.e, &o, &units, &prompt).unwrap_or_else(|e| panic!("{what}: {e}"));
        println!("{what}: {} tokens, {:?} at {}; open {:.3} s, read {:.3} s", prompt.len(), o.how, o.pos, (t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64());
        assert_eq!((o.how, o.pos), want, "{what}");
        let all = [&prompt[..], reply].concat();
        if !reply.is_empty() {
            self.e.feed(o.seat, reply, 8).unwrap();
        }
        let t2 = Instant::now();
        self.s.close(self.e, o.seat, &units_from_tokens(&all)).unwrap();
        self.s.store().check_invariants().unwrap();
        println!("    close {:.3} s; {:.1} MB stored", t2.elapsed().as_secs_f64(), self.s.store().ram_bytes() as f64 / 1e6);
        self.asked.push(Asked { what, prompt, bulk, logits, near: false });
        all
    }

    /// Every prompt again, from its first token.
    fn check(self) {
        let e = self.e;
        e.reset();
        e.read_from = usize::MAX;
        let (mut have, mut bulk) = (Vec::new(), 0);
        for a in &self.asked {
            if a.bulk != bulk || a.prompt.len() <= have.len() || !a.prompt.starts_with(&have) || a.bulk == a.prompt.len() {
                e.truncate(0, 0).unwrap();
                have.clear();
            }
            let mut logits = Vec::new();
            if have.is_empty() && a.bulk > 0 {
                logits = e.read(0, &a.prompt[..a.bulk]).unwrap();
            }
            let at = e.pos(0);
            if at < a.prompt.len() {
                logits = e.feed(0, &a.prompt[at..], 8).unwrap();
            }
            let apart = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            let far = apart(&logits, &a.logits);
            println!("{}: largest difference of a logit {far:e}", a.what);
            if a.near {
                // no further away than the same read cut in another way
                e.truncate(0, 0).unwrap();
                e.read_block = BLOCK / 2;
                let mut other = e.read(0, &a.prompt[..a.bulk]).unwrap();
                if a.bulk < a.prompt.len() {
                    other = e.feed(0, &a.prompt[a.bulk..], 8).unwrap();
                }
                e.read_block = BLOCK;
                let limit = apart(&logits, &other);
                println!("    in blocks of {}: {limit:e}", BLOCK / 2);
                assert!(far > 0.0 && far < 2.0 * limit, "{}: {far} from the logits after reading everything, {limit} between two ways to read", a.what);
            } else {
                assert!(logits == a.logits, "{}: other logits than after reading everything", a.what);
            }
            // (after the other way to read, the next prompt starts anew)
            (have, bulk) = (a.prompt.clone(), if a.near { usize::MAX } else { a.bulk });
        }
    }
}

/// A long prompt that is read step by step in one seat, while short ones come and go in the other one, and that is interrupted for another
/// long one. Every prompt must get the logits that it gets alone. For an engine with two seats.
pub fn beside(e: &mut Engine, long: &[u32], other: &[u32]) {
    let wait = Duration::from_millis(5);
    e.reset();
    e.read_from = BLOCK;
    e.read_block = BLOCK;
    let s = Sessions::new(e, 2 << 30);
    let mut c = Client { e, s, asked: Vec::new() };
    let part = |a: usize, n: usize| &long[a..a + n];
    let a = part(0, LONG).to_vec();
    let units = units_from_tokens(&a);
    let mut o = c.s.open(c.e, &units, &a).unwrap();
    assert!(c.s.begin(c.e, &o, &units, &a, LONG).unwrap().is_none(), "a read in bulk goes on step by step");
    let steps = |c: &mut Client, n: usize| (0..n).for_each(|_| assert!(c.s.step(c.e, wait).unwrap().is_none()));
    // nothing else is read in bulk meanwhile
    assert!(c.e.begin_read(1, part(0, 9)).is_err() && c.s.pause(c.e).unwrap().is_none());

    steps(&mut c, 3);
    let b = c.ask("a short prompt beside the long one", other[..61].to_vec(), &other[100..130], 0, (How::New, 0));
    steps(&mut c, 1);
    let b = c.ask("its next turn", [&b, &other[130..150]].concat(), &other[150..153], 0, (How::Seat, 91));
    // one that would be read in bulk if it were alone
    c.e.read_from = 48;
    c.ask("a prompt of 200 tokens beside the long one", part(7400, 200).to_vec(), &[], 0, (How::New, 0));
    c.e.read_from = BLOCK;
    // the long one is interrupted between two blocks, with its first one done
    let mut n = 0;
    let at = loop {
        if let Some(at) = c.s.pause(c.e).unwrap() {
            break at;
        }
        steps(&mut c, 1);
        n += 1;
        assert!(n < 100);
    };
    assert_eq!((at, c.e.pos(o.seat)), (BLOCK, BLOCK));
    o.pos = at;
    // another long one is read as a whole, in the other seat
    c.ask("a second long prompt, while the first one waits", part(500, BLOCK).to_vec(), part(7000, 5), BLOCK, (How::New, 0));
    // the first one goes on, with a short one in between that comes from the store
    assert!(c.s.begin(c.e, &o, &units, &a, LONG).unwrap().is_none());
    steps(&mut c, 7);
    c.ask("the short conversation again", [&b, part(7100, 11)].concat(), &[], 0, (How::State, 114));
    let logits = loop {
        if let Some(l) = c.s.step(c.e, wait).unwrap() {
            break l;
        }
        assert!(c.s.pause(c.e).unwrap().is_none(), "too near the end to be interrupted");
    };
    let reply = part(7200, 13);
    c.e.feed(o.seat, reply, 8).unwrap();
    let all = [&a[..], reply].concat();
    c.s.close(c.e, o.seat, &units_from_tokens(&all)).unwrap();
    c.asked.push(Asked { what: "the long prompt in two reads", prompt: a.clone(), bulk: LONG, logits, near: false });

    // its rows and states are its own: it goes on from the store when its seat has lost it
    let u = units_from_tokens(part(5000, 40));
    let (p, q) = (c.s.open(c.e, &u, part(5000, 40)).unwrap(), c.s.open(c.e, &units, &a).unwrap());
    assert_eq!((p.pos, q.how, q.seat), (0, How::Seat, o.seat));
    c.s.give_up(c.e, p.seat).unwrap();
    c.s.give_up(c.e, q.seat).unwrap();
    c.ask("the long conversation goes on", [&all, part(7300, 30)].concat(), &[], LONG, (How::State, LONG + 12));

    // one that is given up on its way: the block that was read is kept
    let z = part(1700, LONG).to_vec();
    let units = units_from_tokens(&z);
    let o = c.s.open(c.e, &units, &z).unwrap();
    assert!(c.s.begin(c.e, &o, &units, &z, LONG).unwrap().is_none());
    let mut n = 0;
    while c.e.read_reached() < o.pos + BLOCK + BLOCK / 3 {
        steps(&mut c, 1);
        n += 1;
        assert!(n < 200);
    }
    c.s.stop(c.e).unwrap();
    println!("given up at about {}", c.e.pos(o.seat));
    c.ask("a short prompt right after that", other[200..222].to_vec(), &[], 0, (How::New, 0));
    c.ask("the prompt that was given up, again", z, &[], LONG, (How::State, BLOCK));

    // one that is given up in its first block: nothing is lost but that, and nothing is left of it
    let z = part(900, LONG).to_vec();
    let units = units_from_tokens(&z);
    let o = c.s.open(c.e, &units, &z).unwrap();
    assert!(c.s.begin(c.e, &o, &units, &z, LONG).unwrap().is_none());
    assert_eq!(c.e.read_begun(), Some((BLOCK, 0.0)));
    steps(&mut c, 3);
    let (rows, done) = c.e.read_begun().unwrap();
    assert!(rows == BLOCK && done > 0.0 && done < 0.2, "{done} is done after 3 layers");
    let t0 = Instant::now();
    c.s.stop(c.e).unwrap();
    println!("given up in its first block, in {:.3} s", t0.elapsed().as_secs_f64());
    c.ask("another prompt in bulk right after that", part(3000, BLOCK).to_vec(), &[], BLOCK, (How::New, 0));
    c.ask("the prompt that was given up at its start, again", z, &[], LONG, (How::New, 0));
    println!("{:?}", c.s.store().stats);
    c.check();
}

/// Conversations that part soon behind a state that a bulk read left on its way. Such a state lacks the window rows of the later layers, so it is of use only with some thousand
/// tokens behind it: the read up to the fork has to begin at an earlier one. `long`: a text of 8,000 tokens or more.
pub fn forks(e: &mut Engine, long: &[u32]) {
    e.reset();
    e.read_from = BLOCK;
    e.read_block = BLOCK;
    let s = Sessions::new(e, 2 << 30);
    let mut c = Client { e, s, asked: Vec::new() };
    let fork = 2 * BLOCK + 1000;
    let same = &long[1500..1500 + fork];
    // ways to go on that begin with tokens of their own
    let mut tails: Vec<usize> = Vec::new();
    for i in 0..60 {
        if long[i] != long[1500 + fork] && tails.iter().all(|&t| long[t] != long[i]) {
            tails.push(i);
        }
    }
    let with = |k: usize| [same, &long[tails[k]..tails[k] + BLOCK]].concat();
    c.ask("a long prompt", long[1500..1500 + LONG].to_vec(), &[], LONG, (How::New, 0));
    c.ask("a short one", long[5000..5040].to_vec(), &[], 0, (How::New, 0));
    let n = fork + BLOCK;
    c.ask("a second conversation with its beginning", with(0), &[], n, (How::State, 2 * BLOCK));
    c.ask("another short one", long[6000..6040].to_vec(), &[], 0, (How::New, 0));
    c.ask("a third one, up to the fork from an earlier state", with(1), &[], n, (How::State, BLOCK));
    c.ask("one more short one", long[6100..6140].to_vec(), &[], 0, (How::New, 0));
    c.ask("a fourth one, from the fork", with(2), &[], n, (How::State, fork));
    c.asked.iter_mut().filter(|a| a.bulk == n).for_each(|a| a.near = true);
    println!("{:?}", c.s.store().stats);
    c.check();
}

/// Conversations that are kept on the disk go on after a restart, which drops the [`Sessions`] and empties the seats, as if there had been none.
/// `folder`: where they are kept. `restart` ends the worker and starts another one, if there is one.
pub fn restart(e: &mut Engine, long: &[u32], folder: &dyn Fn(&Engine) -> Arc<dyn Files>, restart: &mut dyn FnMut()) {
    let id = Default::default();
    e.reset();
    e.read_from = BLOCK;
    e.read_block = BLOCK;
    let keep = |e: &mut Engine| {
        let mut s = Sessions::new(e, 2 << 30);
        println!("{}", s.keep_on_disk(folder(e), id, 4 << 30).unwrap());
        s
    };
    let mut again = |c: &mut Client| {
        // the old one first: what it has queued is written when it is gone
        c.s = Sessions::new(c.e, 2 << 30);
        c.e.reset();
        restart();
        c.s = keep(c.e);
    };
    let s = keep(e);
    let mut c = Client { e, s, asked: Vec::new() };
    let part = |a: usize, n: usize| &long[a..a + n];
    let x = c.ask("a long prompt", part(1500, LONG).to_vec(), part(7000, 11), LONG, (How::New, 0));
    let a = part(0, 61).to_vec();
    c.ask("a short conversation", a.clone(), part(1000, 250), 0, (How::New, 0));
    again(&mut c);
    let y = c.ask("the long one goes on after a restart", [&x, part(7100, 30)].concat(), &[], LONG, (How::State, LONG + 10));
    c.ask("the short one without its reply", [&a, part(3000, 33)].concat(), &[], 0, (How::State, 48));
    again(&mut c);
    // (it had no reply: the state is the one before its end)
    c.ask("the long one after a second restart", [&y, part(7200, 9)].concat(), &[], LONG, (How::State, LONG + 32));
    c.check();
}

/// `long`: a text of 8,000 tokens or more; `other`: one of 200 or more. `restart` ends the worker and starts another one, if there is one. `link`: there is.
pub fn run(e: &mut Engine, long: &[u32], other: &[u32], restart: &mut dyn FnMut(), link: bool) {
    e.reset();
    e.read_from = BLOCK;
    e.read_block = BLOCK;
    let s = Sessions::new(e, 2 << 30);
    let mut c = Client { e, s, asked: Vec::new() };
    let part = |a: usize, n: usize| &long[a..a + n];

    // a short conversation, read in windows
    let a = part(0, 61).to_vec();
    let first = c.ask("a new conversation", a.clone(), part(1000, 250), 0, (How::New, 0));
    let second = c.ask("its next turn", [&first, part(2000, 21)].concat(), part(2100, 7), 0, (How::Seat, 311));
    // the window rows of the first prompt are overwritten by now
    c.ask("the first turn without its reply", [&a, part(3000, 33)].concat(), &[], 0, (How::State, 48));
    let b = c.ask("another conversation", other[..101].to_vec(), part(3100, 4), 0, (How::New, 0));
    c.ask("the first conversation goes on", [&second, part(4000, 15)].concat(), &[], 0, (How::State, 338));
    restart();
    c.ask("the other one goes on, after a restart of the worker", [&b, part(4100, 9)].concat(), &[], 0, (How::State, 104));
    c.ask("the same prompt again", [&b, part(4100, 9)].concat(), &[], 0, (How::Seat, 113));

    // a long one, read in bulk
    let t0 = Instant::now();
    let x = c.ask("a long prompt", part(1500, LONG).to_vec(), part(7000, 11), LONG, (How::New, 0));
    let took = t0.elapsed();
    let mut y = part(1500, LONG).to_vec();
    y[3000] = 1234;
    c.ask("the long prompt with another token in the middle", y, &[], LONG, (How::State, BLOCK));
    // the seat holds the rows up to the changed token as this prompt made them, and an expert that got other rows with them may have
    // rounded otherwise: with a third conversation in the seat all rows of the next request come from the store
    c.ask("a short one", part(5000, 40).to_vec(), &[], 0, (How::New, 0));
    c.ask("the long conversation goes on", [&x, part(7100, 30)].concat(), &[], LONG, (How::State, LONG + 10));

    // several conversations with the same beginning: the third one leaves a state where they part, and the others go on from there
    let same = part(1500, 2 * BLOCK);
    let with = |tail: usize| [same, &other[tail..tail + 40]].concat();
    assert!(other[110] != other[120] && other[110] != other[130] && other[120] != other[130] && [110, 120, 130].iter().all(|&i| other[i] != long[1500 + 2 * BLOCK]));
    c.ask("a second conversation with the beginning of the long one", with(110), &[], 2 * BLOCK + 40, (How::New, 0));
    c.ask("another short one takes its seat", part(6000, 40).to_vec(), &[], 0, (How::New, 0));
    c.ask("a third one", with(120), &[], 2 * BLOCK, (How::New, 0));
    c.ask("one more short one", part(6100, 40).to_vec(), &[], 0, (How::New, 0));
    c.ask("a fourth one", with(130), &[], 2 * BLOCK, (How::State, 2 * BLOCK));
    // The compressed rows of layer 20 that it finds are those of the long prompt, and a part of them was made here then, which the worker made for the third one from streams in fp16.
    c.asked.last_mut().unwrap().near = link;

    // a read that is cancelled in its second or third block, and comes again
    let z = long[500..500 + LONG].to_vec();
    let units = units_from_tokens(&z);
    let o = c.s.open(c.e, &units, &z).unwrap();
    let cancel = c.e.cancel_handle();
    let timer = std::thread::spawn(move || {
        std::thread::sleep(took.mul_f32(0.6).max(Duration::from_millis(100)));
        cancel.store(true, SeqCst);
    });
    let err = c.s.read(c.e, &o, &units, &z).unwrap_err();
    timer.join().unwrap();
    println!("cancelled: {err}; the seat holds {} positions", c.e.pos(o.seat));
    assert_eq!((o.how, err.as_str()), (How::New, ds_engine::remote::CANCELLED));
    c.ask("the cancelled prompt again", z, &[], LONG, (How::State, BLOCK));
    println!("{:?}", c.s.store().stats);
    c.check();
}
