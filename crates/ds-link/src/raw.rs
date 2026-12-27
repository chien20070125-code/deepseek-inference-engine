//! A bare protocol peer for tests: does the handshake, then lets the test write and
//! read single frames (for duplicate sequence numbers, out-of-order sequence numbers ...).

use crate::hs::{self, Identity};
use crate::util::Key;
use crate::wire::*;
use crate::Result;
use std::io::BufReader;
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

pub struct RawPeer {
    stream: TcpStream,
    rd: BufReader<TcpStream>,
    tx: Tagger,
    rx: Tagger,
    scratch: Vec<u8>,
    /// review hook: every byte this peer has written after the handshake (for replay tests)
    pub sent_log: Vec<u8>,
}

impl RawPeer {
    pub fn connect(addr: SocketAddr, key: &Key, id: Identity, session: u64, path: u8) -> Result<RawPeer> {
        let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
        s.set_nodelay(true)?;
        let est = hs::client_handshake(&mut s, key, id, session, path, 0, false, Duration::from_secs(5))?;
        s.set_read_timeout(Some(Duration::from_secs(5)))?;
        let rd = BufReader::new(s.try_clone()?);
        Ok(RawPeer { stream: s, rd, tx: est.tx, rx: est.rx, scratch: Vec::new(), sent_log: Vec::new() })
    }

    pub fn send(&mut self, hdr: Header, payload: &[u8]) -> std::io::Result<()> {
        let h = Header { len: payload.len() as u32, ..hdr };
        let mut framed = Vec::new();
        write_frame(&mut framed, &mut self.tx, &mut self.scratch, &h, payload)?;
        self.sent_log.extend_from_slice(&framed);
        use std::io::Write;
        self.stream.write_all(&framed)
    }

    /// Review hook: write exactly these bytes (a replayed frame, a lying header ...).
    pub fn send_bytes(&mut self, b: &[u8]) -> std::io::Result<()> {
        use std::io::Write;
        self.stream.write_all(b)
    }

    /// Review hook: tag the frame, write only its first `n` bytes, then close the connection.
    pub fn send_prefix_and_close(mut self, hdr: Header, payload: &[u8], n: usize) -> std::io::Result<()> {
        let h = Header { len: payload.len() as u32, ..hdr };
        let mut framed = Vec::new();
        write_frame(&mut framed, &mut self.tx, &mut self.scratch, &h, payload)?;
        use std::io::Write;
        self.stream.write_all(&framed[..n.min(framed.len())])?;
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
        Ok(())
    }

    /// Review hook: true once the other side has closed the connection.
    pub fn is_closed_by_peer(&mut self, wait: Duration) -> bool {
        let end = std::time::Instant::now() + wait;
        loop {
            let left = end.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return false;
            }
            match self.recv_timeout(left) {
                Ok(None) => return false,
                Ok(Some(_)) => continue,
                Err(_) => return true,
            }
        }
    }

    /// Wait up to `total` for the next non-ping frame. PINGs are answered on the way (so the
    /// worker's probes succeed). `Ok(None)` means nothing but pings arrived in time.
    pub fn recv_timeout(&mut self, total: Duration) -> std::result::Result<Option<Frame>, WireError> {
        let end = std::time::Instant::now() + total;
        loop {
            let left = end.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                return Ok(None);
            }
            self.stream.set_read_timeout(Some(left)).map_err(WireError::Io)?;
            match read_frame(&mut self.rd, &mut self.rx, 8 << 20) {
                Ok(f) if f.hdr.ty == T_PING => {
                    let h = Header { ty: T_PONG, ..f.hdr };
                    self.send(h, &f.payload).map_err(WireError::Io)?;
                }
                Ok(f) => return Ok(Some(f)),
                Err(WireError::Io(e)) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                    return Ok(None)
                }
                Err(e) => return Err(e),
            }
        }
    }
}
