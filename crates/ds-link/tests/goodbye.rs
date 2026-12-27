//! In a file of its own: its many threads would disturb tests that go by round trips.

use ds_link::testutil::*;
use ds_link::*;
use std::thread;
use std::time::{Duration, Instant};

/// A connection that is closed while something comes in is reset, and what the other side had not read yet is lost, the goodbye with it.
#[test]
fn a_goodbye_right_after_a_window_is_heard() {
    let one = |i: usize| {
        let (_dir, key) = create_tempdir_key();
        let cfg = test_config(key);
        let l = Listener::bind(&[loopback0()], cfg.clone()).unwrap();
        let path = PathSpec::new("p", l.local_addrs()[0], true);
        let c = thread::spawn(move || Link::connect(vec![path], cfg).unwrap());
        let server = l.accept(Duration::from_secs(5)).unwrap();
        let w = thread::spawn(move || loop {
            match server.recv_timeout(Duration::from_millis(250)) {
                Ok(m) => drop(server.reply_run(&m, &RunOkRef { window: 0, fmt: RowFmt::F32, vals_per_row: 4, rows: &[1.0; 4], tap_fmt: RowFmt::F16, taps: &[], more: &[] }).unwrap()),
                Err(LinkError::Timeout) => {}
                Err(_) => return,
            }
        });
        let client = c.join().unwrap();
        for window in 0..3 {
            client.send_run(1, &RunRef { window, spec: false, p0: 0, tokens: &[7], fmt: RowFmt::F32, vals_per_row: 4, rows: &[1.0; 4], pre_per_row: 0, pre: &[] }).unwrap();
            client.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        client.close();
        let t0 = Instant::now();
        while !w.is_finished() {
            assert!(t0.elapsed() < Duration::from_secs(3), "link {i}: the worker did not hear of the end");
            thread::sleep(Duration::from_millis(2));
        }
        w.join().unwrap();
    };
    // more threads at work than there are processors
    thread::scope(|s| (0..32).for_each(|k| drop(s.spawn(move || (0..10).for_each(|i| one(10 * k + i))))));
}
