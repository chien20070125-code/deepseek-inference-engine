//! Test and benchmark helpers: a fault-injecting TCP forwarder (the "simulated path"),
//! temp key files, default configs. Loopback only: every socket here binds 127.0.0.1 port 0.

use crate::hs::Identity;
use crate::link::LinkConfig;
use crate::util::{create_key_file, load_key, os_random, Key};
use std::io::{Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub fn loopback0() -> SocketAddr {
    "127.0.0.1:0".parse().unwrap()
}

/// A fresh empty folder under the system temp dir (removed by `TempDir::drop`).
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        let mut b = [0u8; 6];
        os_random(&mut b).unwrap();
        let name: String = b.iter().map(|x| format!("{x:02x}")).collect();
        let p = std::env::temp_dir().join(format!("ds-link-{tag}-{name}"));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Random key written to a file in `dir` and read back through `load_key` (the real path).
pub fn make_key(dir: &TempDir, name: &str) -> Key {
    let p = dir.0.join(name);
    create_key_file(&p).unwrap();
    load_key(&p).unwrap()
}

pub fn test_identity() -> Identity {
    Identity { model_id: crate::sha256::sha256(b"ds-link test model"), settings: 0x5151 }
}

pub fn test_config(key: Key) -> LinkConfig {
    LinkConfig::new(key, test_identity())
}

struct Ctl {
    down: AtomicBool,
    blackhole_c2s: AtomicBool,
    blackhole_s2c: AtomicBool,
    delay_us: AtomicU64,
    cut_c2s: AtomicI64,
    cut_s2c: AtomicI64,
    flip_c2s: AtomicI64,
    stall: AtomicBool,
    stop: AtomicBool,
    conns: Mutex<Vec<TcpStream>>,
    forwarded_c2s: AtomicU64,
}

/// Forwards `127.0.0.1:<port>` to `target`, with switches for faults.
pub struct Proxy {
    pub addr: SocketAddr,
    ctl: Arc<Ctl>,
    accept: Option<JoinHandle<()>>,
}

impl Proxy {
    pub fn start(target: SocketAddr) -> Proxy {
        let l = TcpListener::bind(loopback0()).unwrap();
        l.set_nonblocking(true).unwrap();
        let addr = l.local_addr().unwrap();
        let ctl = Arc::new(Ctl {
            down: AtomicBool::new(false),
            blackhole_c2s: AtomicBool::new(false),
            blackhole_s2c: AtomicBool::new(false),
            delay_us: AtomicU64::new(0),
            cut_c2s: AtomicI64::new(-1),
            cut_s2c: AtomicI64::new(-1),
            flip_c2s: AtomicI64::new(-1),
            stall: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            conns: Mutex::new(Vec::new()),
            forwarded_c2s: AtomicU64::new(0),
        });
        let c = ctl.clone();
        let accept = thread::spawn(move || {
            while !c.stop.load(SeqCst) {
                match l.accept() {
                    Ok((client, _)) => {
                        if c.down.load(SeqCst) {
                            continue; // dropped: the client sees a reset / EOF
                        }
                        let Ok(server) = TcpStream::connect_timeout(&target, Duration::from_secs(2)) else { continue };
                        let _ = client.set_nonblocking(false);
                        let _ = (client.set_nodelay(true), server.set_nodelay(true));
                        {
                            let mut g = c.conns.lock().unwrap();
                            g.push(client.try_clone().unwrap());
                            g.push(server.try_clone().unwrap());
                        }
                        for (from, to, c2s) in [
                            (client.try_clone().unwrap(), server.try_clone().unwrap(), true),
                            (server, client, false),
                        ] {
                            let c = c.clone();
                            thread::spawn(move || pump(from, to, c2s, c));
                        }
                    }
                    Err(_) => thread::sleep(Duration::from_millis(2)),
                }
            }
        });
        Proxy { addr, ctl, accept: Some(accept) }
    }

    /// Kill every open connection now.
    pub fn kill_all(&self) {
        for s in self.ctl.conns.lock().unwrap().drain(..) {
            let _ = s.shutdown(Shutdown::Both);
        }
    }

    /// Refuse new connections and kill the open ones (a cable pulled); `false` plugs it back.
    pub fn set_down(&self, down: bool) {
        self.ctl.down.store(down, SeqCst);
        if down {
            self.kill_all();
        }
    }

    /// Swallow everything the client sends without closing (a silent black hole).
    pub fn set_blackhole_c2s(&self, on: bool) {
        self.ctl.blackhole_c2s.store(on, SeqCst);
    }

    /// Swallow everything the server sends without closing.
    pub fn set_blackhole_s2c(&self, on: bool) {
        self.ctl.blackhole_s2c.store(on, SeqCst);
    }

    /// Review hook: stop READING from both sides (the sockets stay open and accept bytes until
    /// the kernel buffers are full, then the senders block): a path that stalls instead of dropping.
    pub fn set_stall(&self, on: bool) {
        self.ctl.stall.store(on, SeqCst);
    }

    /// Forward only the next `n` bytes client -> server, then kill the connection (mid-frame cut).
    pub fn cut_c2s_after(&self, n: i64) {
        self.ctl.cut_c2s.store(n, SeqCst);
    }

    pub fn cut_s2c_after(&self, n: i64) {
        self.ctl.cut_s2c.store(n, SeqCst);
    }

    /// Flip one bit of the byte at offset `n` (counted from now) in the client -> server stream, once.
    pub fn flip_c2s_at(&self, n: i64) {
        self.ctl.flip_c2s.store(n, SeqCst);
    }

    /// Delay every forwarded chunk (both directions) to make this path the slower one.
    pub fn set_delay(&self, d: Duration) {
        self.ctl.delay_us.store(d.as_micros() as u64, SeqCst);
    }

    pub fn bytes_c2s(&self) -> u64 {
        self.ctl.forwarded_c2s.load(SeqCst)
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        self.ctl.stop.store(true, SeqCst);
        self.kill_all();
        if let Some(h) = self.accept.take() {
            let _ = h.join();
        }
    }
}

fn pump(mut from: TcpStream, mut to: TcpStream, c2s: bool, c: Arc<Ctl>) {
    let mut buf = vec![0u8; 16 * 1024];
    loop {
        while c.stall.load(SeqCst) && !c.stop.load(SeqCst) {
            thread::sleep(Duration::from_millis(2));
        }
        let n = match from.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        if c.stop.load(SeqCst) {
            break;
        }
        let d = c.delay_us.load(SeqCst);
        if d > 0 {
            thread::sleep(Duration::from_micros(d));
        }
        if (c2s && c.blackhole_c2s.load(SeqCst)) || (!c2s && c.blackhole_s2c.load(SeqCst)) {
            continue;
        }
        let mut n = n;
        let mut kill_after = false;
        let cut = if c2s { &c.cut_c2s } else { &c.cut_s2c };
        let rem = cut.load(SeqCst);
        if rem >= 0 {
            if (n as i64) >= rem {
                n = rem as usize;
                kill_after = true;
                cut.store(-1, SeqCst);
            } else {
                cut.store(rem - n as i64, SeqCst);
            }
        }
        if c2s {
            let f = c.flip_c2s.load(SeqCst);
            if f >= 0 {
                if (n as i64) > f {
                    buf[f as usize] ^= 0x04;
                    c.flip_c2s.store(-1, SeqCst);
                } else {
                    c.flip_c2s.store(f - n as i64, SeqCst);
                }
            }
            c.forwarded_c2s.fetch_add(n as u64, SeqCst);
        }
        if n > 0 && to.write_all(&buf[..n]).is_err() {
            break;
        }
        if kill_after {
            break;
        }
    }
    let _ = from.shutdown(Shutdown::Both);
    let _ = to.shutdown(Shutdown::Both);
}

/// A temp folder holding a fresh random key file, and the key read back from it.
pub fn create_tempdir_key() -> (TempDir, Key) {
    let d = TempDir::new("key");
    let k = make_key(&d, "link.key");
    (d, k)
}
