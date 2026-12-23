//! Conversations taken out of VRAM and put back (state.rs, sessions.rs), on the whole model. Needs the model files (env DSRS_GGUF,
//! default the 1214 folder) and the RTX 5090:
//!   cargo test -p ds-engine --release --offline --test gpu_state -- --ignored --nocapture --test-threads 1

use ds_engine::sessions::{Keep, Local};
use ds_engine::state::{SourceRef, State};
use ds_engine::{Engine, EngineOpts};
use std::sync::Arc;

mod support;
#[path = "support/requests.rs"]
mod requests;
use support::{load, tokens};

/// English and Chinese.
fn texts(e: &Engine) -> [Vec<u32>; 2] {
    let doc: String = include_str!("../../ds-ref/src/model.rs").chars().skip(1000).take(26_000).collect();
    let t = [tokens(e, &doc), tokens(e, include_str!("data/passage_zh.txt"))];
    println!("texts of {} and {} tokens", t[0].len(), t[1].len());
    t
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn a_state_comes_back_as_it_was() {
    let mut e = load(EngineOpts { seats: 2, draft: true, ..support::exact() });
    let [en, zh] = texts(&e);
    let (n, pos) = (301, 288);
    let ids = &en[..n];
    let end = e.feed(0, ids, 8).unwrap();
    let (sources, state) = e.save(0, 0..n, pos, None).unwrap();
    let views: Vec<SourceRef> = sources.iter().map(|s| s.view()).collect();
    println!("rows of layers {:?}, a state of {} + {} bytes", views.iter().map(|s| (s.layer, s.len())).collect::<Vec<_>>(), state.here.len(), state.drafter.len());
    assert_eq!(views.iter().map(|s| (s.layer, s.len())).collect::<Vec<_>>(), [(2, 150), (8, 150), (14, 150), (20, 301)]);
    assert!(state.here.len() == 40 * 128 * 528 && state.drafter.len() == 3 * 128 * 1024 && state.worker.is_empty());
    assert!(state.here.chunks(528).chain(state.drafter.chunks(1024)).all(|r| r.iter().any(|&b| b != 0)), "a row of zeros");

    // into an empty seat, a used one, and the one it came from
    e.feed(1, &zh[..150], 8).unwrap();
    e.feed(0, &en[1000..1200], 8).unwrap();
    for (what, seat, same) in [("another conversation's seat", 1, 0), ("its own seat", 0, n), ("the seat it was put in before", 1, n)] {
        e.put_back(seat, ids, same, &views, &state).unwrap();
        assert_eq!(e.pos(seat), pos);
        let again = e.save(seat, 0..pos, pos, None).unwrap();
        assert!(again.1 == state, "{what}: another state");
        for (a, b) in again.0.iter().zip(&views) {
            assert!(a.view() == b.part(0..a.view().len()), "{what}: other rows of layer {}", a.layer);
        }
        // no further back than the state, and on from there as before
        assert!(e.holds(seat, pos) && !e.holds(seat, pos - 1) && !e.holds(seat, pos - 2) && e.truncate(seat, pos - 1).is_err());
        assert!(e.feed(seat, &ids[pos..], 8).unwrap() == end, "{what}: other logits");
        assert!(e.holds(seat, pos + 1) && e.holds(seat, n));
        println!("{what}: the same rows and logits");
    }
    // what does not fit is refused, and the seat is empty then
    let short = [views[0], views[1], views[2], views[3].part(0..200)];
    let bad = State { here: state.here[528..].to_vec(), ..state.clone() };
    for (views, state) in [(&short[..], &state), (&views[..], &bad)] {
        println!("refused: {}", e.put_back(0, ids, 0, views, state).unwrap_err());
        assert_eq!(e.pos(0), 0);
    }
    assert!(e.save(1, 0..n + 1, 0, None).is_err() && e.save(1, 0..n, 7, None).is_err());
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn prompts_beside_a_long_read() {
    let mut e = load(EngineOpts { max_pos: 8192, seats: 2, ..support::exact() });
    let [en, zh] = texts(&e);
    requests::beside(&mut e, &en, &zh);
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn conversations_part_soon_behind_a_state() {
    let mut e = load(EngineOpts { max_pos: 8192, ..support::exact() });
    let [en, _] = texts(&e);
    requests::forks(&mut e, &en);
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn conversations_go_on_as_if_read_from_the_start() {
    let mut e = load(EngineOpts { max_pos: 8192, ..support::exact() });
    let [en, zh] = texts(&e);
    requests::run(&mut e, &en, &zh, &mut || {}, false);
}

#[test]
#[ignore = "needs the model files and the RTX 5090"]
fn conversations_go_on_after_a_restart() {
    let mut e = load(EngineOpts { max_pos: 8192, seats: 2, ..support::exact() });
    let [en, _] = texts(&e);
    let dir = std::env::temp_dir().join(format!("dsrs-gpu-keep-{}", std::process::id()));
    requests::restart(&mut e, &en, &|_| Arc::new(Local::new(&dir)), &mut || {});
    Keep::forget(&dir).unwrap();
    std::fs::remove_dir(&dir).unwrap();
}
