//! HTTP/1.1 on std threads: requests, bodies, server-sent events, a client that goes away.

use std::collections::HashMap;
use std::io::{self, ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct Limits {
    /// Bytes of the request line and headers.
    pub max_head: usize,
    pub max_body: usize,
    /// Connections open at once; one more is answered 503.
    pub max_conns: usize,
    /// A kept connection with no next request.
    pub idle: Duration,
    /// The whole head, from its first byte.
    pub head: Duration,
    /// The whole body.
    pub body: Duration,
    /// No byte read, or one write blocked, for this long.
    pub stall: Duration,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            max_head: 64 << 10,
            max_body: 64 << 20,
            max_conns: 256,
            idle: Duration::from_secs(120),
            head: Duration::from_secs(30),
            body: Duration::from_secs(300),
            stall: Duration::from_secs(60),
        }
    }
}

/// How often a waiting read looks for a shutdown: on Windows `shutdown` does not wake a blocked `recv`.
const POLL: Duration = Duration::from_millis(100);
/// How long an unread body is read and dropped before the connection closes.
const LINGER: Duration = Duration::from_secs(5);
/// Most bytes of a next request taken off the socket while looking whether the client is still there.
const AHEAD: usize = 64 << 10;

pub struct Request {
    pub method: String,
    /// Path and query, as sent.
    pub target: String,
    pub http11: bool,
    /// Names in lower case.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    /// The first header of this name (lower case).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n == name).map(|(_, v)| v.as_str())
    }

    /// The path without the query and without a trailing `/`.
    pub fn path(&self) -> &str {
        self.target.split('?').next().unwrap_or("").trim_end_matches('/')
    }

    pub fn query(&self) -> &str {
        self.target.split_once('?').map_or("", |(_, q)| q)
    }
}

/// A whole response.
#[derive(Debug)]
pub struct Reply {
    pub status: u16,
    pub content_type: &'static str,
    pub headers: Vec<(&'static str, String)>,
    pub body: Vec<u8>,
}

impl Reply {
    pub fn new(status: u16, content_type: &'static str, body: impl Into<Vec<u8>>) -> Reply {
        Reply { status, content_type, headers: Vec::new(), body: body.into() }
    }
}

pub trait Handler: Send + Sync + 'static {
    /// Looks at the head before the body is read. `Some` = this is the answer; the body is not taken.
    fn check(&self, _req: &Request) -> Option<Reply> {
        None
    }
    fn handle(&self, req: Request, conn: &mut Conn);
    /// The answer to a request this layer refuses.
    fn refuse(&self, status: u16, message: &str) -> Reply;
}

fn reason(status: u16) -> &'static str {
    match status {
        100 => "Continue",
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        417 => "Expectation Failed",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "",
    }
}

fn head_text(status: u16, content_type: &str, headers: &[(&'static str, String)]) -> String {
    let mut h = format!("HTTP/1.1 {status} {}\r\n", reason(status));
    if !content_type.is_empty() {
        h += &format!("Content-Type: {content_type}\r\n");
    }
    for (n, v) in headers {
        // A value with a line end would start a header of its own.
        let v: String = v.chars().filter(|c| !matches!(c, '\r' | '\n')).collect();
        h += &format!("{n}: {v}\r\n");
    }
    h
}

/// The writing side of one request.
pub struct Conn {
    stream: TcpStream,
    stopping: Arc<AtomicBool>,
    http11: bool,
    keep: bool,
    started: bool,
    streaming: bool,
    broken: bool,
    /// What came in behind the request while its reply ran.
    ahead: Vec<u8>,
    /// Added to every response of this request.
    pub headers: Vec<(&'static str, String)>,
}

impl Conn {
    /// A response head has gone out.
    pub fn started(&self) -> bool {
        self.started
    }

    /// The server is shutting down: a running reply ends.
    pub fn stopping(&self) -> bool {
        self.stopping.load(Ordering::Relaxed)
    }

    fn write(&mut self, bytes: &[u8]) -> bool {
        if !self.broken && self.stream.write_all(bytes).is_err() {
            self.broken = true;
        }
        !self.broken
    }

    /// Sends a whole response; `false` = the client is not there.
    pub fn send(&mut self, reply: &Reply) -> bool {
        self.started = true;
        let all: Vec<_> = self.headers.iter().chain(&reply.headers).cloned().collect();
        let mut h = head_text(reply.status, reply.content_type, &all);
        if reply.status != 204 {
            h += &format!("Content-Length: {}\r\n", reply.body.len());
        }
        h += if self.keep && !self.stopping() { "Connection: keep-alive\r\n\r\n" } else { "Connection: close\r\n\r\n" };
        let mut all = h.into_bytes();
        all.extend_from_slice(&reply.body);
        self.write(&all)
    }

    /// Starts a server-sent event stream (chunked on HTTP/1.1, closed at the end on HTTP/1.0).
    pub fn start_events(&mut self) -> bool {
        self.started = true;
        self.streaming = true;
        let mut h = head_text(200, "text/event-stream", &self.headers);
        h += "Cache-Control: no-cache\r\nX-Accel-Buffering: no\r\n";
        if self.http11 {
            h += "Transfer-Encoding: chunked\r\n";
        } else {
            self.keep = false;
        }
        h += if self.keep { "Connection: keep-alive\r\n\r\n" } else { "Connection: close\r\n\r\n" };
        self.write(h.as_bytes())
    }

    /// One piece of the stream, sent at once.
    pub fn event(&mut self, bytes: &[u8]) -> bool {
        if !self.http11 {
            return self.write(bytes);
        }
        let mut all = format!("{:x}\r\n", bytes.len()).into_bytes();
        all.extend_from_slice(bytes);
        all.extend_from_slice(b"\r\n");
        self.write(&all)
    }

    pub fn end_events(&mut self) -> bool {
        self.streaming = false;
        if self.http11 {
            self.write(b"0\r\n\r\n")
        } else {
            !self.broken
        }
    }

    /// The client has closed its side or the connection failed. Does not wait.
    pub fn gone(&mut self) -> bool {
        if self.broken {
            return true;
        }
        if self.stream.set_nonblocking(true).is_err() {
            return true;
        }
        // Early bytes of a next request are taken and kept: a close behind them would never be seen.
        let mut tmp = [0u8; 4096];
        while self.ahead.len() < AHEAD {
            match self.stream.read(&mut tmp) {
                Ok(n) if n > 0 => self.ahead.extend_from_slice(&tmp[..n]),
                Ok(_) => {
                    self.broken = true;
                    break;
                }
                Err(e) => {
                    self.broken = !matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted);
                    break;
                }
            }
        }
        let _ = self.stream.set_nonblocking(false);
        self.broken
    }
}

struct Reader {
    stream: TcpStream,
    buf: Vec<u8>,
    pos: usize,
    stall: Duration,
    stopping: Arc<AtomicBool>,
}

/// Why a request could not be read; `None` = just close (the client left or said nothing).
struct Bad(Option<(u16, String)>);

fn bad(status: u16, message: impl Into<String>) -> Bad {
    Bad(Some((status, message.into())))
}

impl Reader {
    fn fill(&mut self, deadline: Instant) -> Result<(), Bad> {
        if self.pos > 0 && (self.pos == self.buf.len() || self.pos > 1 << 16) {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
        let until = deadline.min(Instant::now() + self.stall);
        let mut tmp = [0u8; 16 << 10];
        loop {
            if self.stopping.load(Ordering::Relaxed) {
                return Err(Bad(None));
            }
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(bad(408, "the request took too long to arrive"));
            }
            self.stream.set_read_timeout(Some(left.min(POLL))).map_err(|_| Bad(None))?;
            match self.stream.read(&mut tmp) {
                Ok(0) => return Err(Bad(None)),
                Ok(n) => {
                    self.buf.extend_from_slice(&tmp[..n]);
                    return Ok(());
                }
                Err(e) if matches!(e.kind(), ErrorKind::Interrupted | ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                Err(_) => return Err(Bad(None)),
            }
        }
    }

    /// The next line without its end, at most `max` bytes with it. `crlf`: a bare LF does not end a line.
    fn line(&mut self, max: usize, deadline: Instant, crlf: bool) -> Result<Option<Vec<u8>>, Bad> {
        let mut seen = 0;
        loop {
            let have = &self.buf[self.pos..];
            if let Some(i) = have[seen..].iter().position(|&c| c == b'\n') {
                let end = seen + i;
                if end + 1 > max {
                    return Ok(None);
                }
                let mut line = have[..end].to_vec();
                self.pos += end + 1;
                if line.last() == Some(&b'\r') {
                    line.pop();
                } else if crlf {
                    return Ok(None);
                }
                return Ok(Some(line));
            }
            seen = have.len();
            if seen >= max {
                return Ok(None);
            }
            self.fill(deadline)?;
        }
    }

    fn take(&mut self, n: usize, into: &mut Vec<u8>, deadline: Instant) -> Result<(), Bad> {
        let mut left = n;
        while left > 0 {
            if self.pos == self.buf.len() {
                self.fill(deadline)?;
            }
            let k = left.min(self.buf.len() - self.pos);
            into.extend_from_slice(&self.buf[self.pos..self.pos + k]);
            self.pos += k;
            left -= k;
        }
        Ok(())
    }

    fn head(&mut self, limits: &Limits) -> Result<Request, Bad> {
        if self.pos == self.buf.len() {
            // Between requests: a quiet or closed connection is not an error.
            let idle = std::mem::replace(&mut self.stall, limits.idle);
            let got = self.fill(Instant::now() + limits.idle);
            self.stall = idle;
            got.map_err(|_| Bad(None))?;
        }
        let deadline = Instant::now() + limits.head;
        let mut left = limits.max_head;
        let too_big = || bad(431, "the request line and headers are too large");
        let mut next = |r: &mut Reader| -> Result<String, Bad> {
            let line = r.line(left, deadline, false)?.ok_or_else(too_big)?;
            left = left.saturating_sub(line.len() + 2);
            // One byte, one character, as Python's http.server reads them.
            Ok(line.iter().map(|&b| b as char).collect())
        };
        let mut first = next(self)?;
        if first.is_empty() {
            first = next(self)?;
        }
        let mut words = first.split(' ');
        let (Some(method), Some(target), Some(version), None) = (words.next(), words.next(), words.next(), words.next()) else {
            return Err(bad(400, "malformed request line"));
        };
        let http11 = match version {
            "HTTP/1.1" => true,
            "HTTP/1.0" => false,
            v if v.starts_with("HTTP/") => return Err(bad(505, "only HTTP/1.x is served")),
            _ => return Err(bad(400, "malformed request line")),
        };
        let mut req = Request { method: method.to_string(), target: target.to_string(), http11, headers: Vec::new(), body: Vec::new() };
        loop {
            let line = next(self)?;
            if line.is_empty() {
                return Ok(req);
            }
            let Some((name, value)) = line.split_once(':') else {
                return Err(bad(400, "malformed header line"));
            };
            if name.is_empty() || !name.bytes().all(|c| c.is_ascii_graphic()) {
                return Err(bad(400, "malformed header line"));
            }
            req.headers.push((name.to_ascii_lowercase(), value.trim_matches([' ', '\t']).to_string()));
        }
    }

    /// Reads the body. Returns `true` when the connection must not be used again.
    fn body(&mut self, req: &mut Request, limits: &Limits, conn: &mut Conn) -> Result<bool, Bad> {
        let deadline = Instant::now() + limits.body;
        let too_big = || bad(413, format!("the request body is larger than {} MiB", limits.max_body >> 20));
        let te: Vec<&str> = req.headers.iter().filter(|h| h.0 == "transfer-encoding").map(|h| h.1.as_str()).collect();
        let chunked = match te.last() {
            None => false,
            Some(v) if v.rsplit(',').next().unwrap_or("").trim().eq_ignore_ascii_case("chunked") => true,
            Some(_) => return Err(bad(400, "Transfer-Encoding must end with chunked")),
        };
        let lengths: Vec<&str> = req.headers.iter().filter(|h| h.0 == "content-length").map(|h| h.1.as_str()).collect();
        let mut length = 0usize;
        if !chunked {
            if let Some(v) = lengths.first() {
                if lengths.iter().any(|x| x != v) || v.is_empty() || !v.bytes().all(|c| c.is_ascii_digit()) {
                    return Err(bad(400, "invalid Content-Length"));
                }
                length = v.parse().map_err(|_| too_big())?;
                if length > limits.max_body {
                    return Err(too_big());
                }
            }
        }
        if let Some(expect) = req.header("expect") {
            if !expect.eq_ignore_ascii_case("100-continue") {
                return Err(bad(417, "only Expect: 100-continue is known"));
            }
            if req.http11 && (chunked || length > 0) && !conn.write(b"HTTP/1.1 100 Continue\r\n\r\n") {
                return Err(Bad(None));
            }
        }
        if !chunked {
            req.body.reserve(length.min(1 << 20));
            self.take(length, &mut req.body, deadline)?;
            return Ok(false);
        }
        let broken = || bad(400, "malformed chunked request body");
        // EOF inside a chunked body is the client's mistake and gets an answer.
        let cut = |e: Bad| if e.0.is_none() { bad(400, "the chunked request body ended early") } else { e };
        loop {
            let line = self.line(1025, deadline, false).map_err(cut)?.ok_or_else(broken)?;
            let size = line.split(|&c| c == b';').next().unwrap_or(&[]).trim_ascii();
            let size = std::str::from_utf8(size)
                .ok()
                .filter(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_hexdigit()))
                .ok_or_else(|| bad(400, "malformed chunk size in the request body"))?;
            // Too many digits for usize is too large, not malformed.
            let size = usize::from_str_radix(size, 16).map_err(|_| too_big())?;
            if size == 0 {
                for _ in 0..64 {
                    let t = self.line(8193, deadline, true).map_err(cut)?;
                    match t {
                        Some(t) if t.is_empty() => return Ok(!lengths.is_empty()),
                        Some(_) => {}
                        None => return Err(bad(400, "malformed or incomplete chunked request trailers")),
                    }
                }
                return Err(bad(400, "too many chunked request trailers"));
            }
            if size > limits.max_body - req.body.len() {
                return Err(too_big());
            }
            self.take(size, &mut req.body, deadline).map_err(cut)?;
            let mut end = Vec::new();
            self.take(2, &mut end, deadline).map_err(cut)?;
            if end != b"\r\n" {
                return Err(broken());
            }
        }
    }
}

/// Closes so that the client gets the answer: a close with unread bytes sends a reset on some systems.
fn linger(mut stream: TcpStream) {
    let _ = stream.shutdown(Shutdown::Write);
    let end = Instant::now() + LINGER;
    let mut tmp = [0u8; 16 << 10];
    loop {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() || stream.set_read_timeout(Some(left.min(Duration::from_secs(1)))).is_err() {
            return;
        }
        if !matches!(stream.read(&mut tmp), Ok(n) if n > 0) {
            return;
        }
    }
}

fn connection(stream: TcpStream, handler: &dyn Handler, limits: &Limits, stopping: &Arc<AtomicBool>) -> io::Result<()> {
    stream.set_nodelay(true)?;
    stream.set_write_timeout(Some(limits.stall))?;
    let mut reader = Reader { stream: stream.try_clone()?, buf: Vec::new(), pos: 0, stall: limits.stall, stopping: stopping.clone() };
    let mut conn = Conn {
        stream,
        stopping: stopping.clone(),
        http11: true,
        keep: false,
        started: false,
        streaming: false,
        broken: false,
        ahead: Vec::new(),
        headers: Vec::new(),
    };
    while !stopping.load(Ordering::Relaxed) {
        (conn.started, conn.streaming, conn.keep) = (false, false, false);
        conn.headers.clear();
        let mut req = match reader.head(limits) {
            Ok(r) => r,
            Err(Bad(None)) => break,
            Err(Bad(Some((status, message)))) => {
                conn.send(&handler.refuse(status, &message));
                break;
            }
        };
        conn.http11 = req.http11;
        let close_asked = req.header("connection").is_some_and(|v| v.split(',').any(|t| t.trim().eq_ignore_ascii_case("close")));
        conn.keep = req.http11 && !close_asked;
        let early = catch_unwind(AssertUnwindSafe(|| handler.check(&req))).unwrap_or_else(|_| Some(handler.refuse(500, "internal error")));
        if let Some(reply) = early {
            // Any of the headers: with "Content-Length: 0" first and another behind it, the body would be read as a request.
            let has_body = req.headers.iter().any(|(n, v)| n == "transfer-encoding" || (n == "content-length" && v != "0"));
            conn.keep &= !has_body;
            conn.send(&reply);
            if conn.keep {
                continue;
            }
            break;
        }
        match reader.body(&mut req, limits, &mut conn) {
            Ok(close) => conn.keep &= !close,
            Err(Bad(None)) => break,
            Err(Bad(Some((status, message)))) => {
                conn.keep = false;
                conn.send(&handler.refuse(status, &message));
                break;
            }
        }
        if catch_unwind(AssertUnwindSafe(|| handler.handle(req, &mut conn))).is_err() {
            conn.keep = false;
            if !conn.started {
                conn.send(&handler.refuse(500, "internal error"));
            }
            break;
        }
        reader.buf.append(&mut conn.ahead);
        // A stream left without its last chunk must not be followed by another response.
        if !conn.keep || conn.broken || conn.streaming || !conn.started {
            break;
        }
    }
    if !conn.broken {
        linger(conn.stream);
    }
    Ok(())
}

type Open = Arc<Mutex<HashMap<u64, TcpStream>>>;

/// Removes a connection from the books even when its thread panics.
struct Seat {
    id: u64,
    open: Open,
    count: Arc<AtomicUsize>,
}

impl Drop for Seat {
    fn drop(&mut self) {
        self.open.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.id);
        self.count.fetch_sub(1, Ordering::SeqCst);
    }
}

/// A listening server. Dropping it shuts it down.
pub struct Server {
    addr: SocketAddr,
    stopping: Arc<AtomicBool>,
    open: Open,
    count: Arc<AtomicUsize>,
    accept: Option<thread::JoinHandle<()>>,
}

impl Server {
    pub fn start(addr: impl ToSocketAddrs, limits: Limits, handler: Arc<dyn Handler>) -> io::Result<Server> {
        let listener = TcpListener::bind(addr)?;
        let addr = listener.local_addr()?;
        let stopping = Arc::new(AtomicBool::new(false));
        let open: Open = Arc::default();
        let count = Arc::new(AtomicUsize::new(0));
        let (stop2, open2, count2) = (stopping.clone(), open.clone(), count.clone());
        let limits = Arc::new(limits);
        let accept = thread::Builder::new().name("http-accept".into()).spawn(move || {
            let mut id = 0u64;
            for stream in listener.incoming() {
                if stop2.load(Ordering::SeqCst) {
                    return;
                }
                let Ok(mut stream) = stream else {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                };
                if count2.load(Ordering::SeqCst) >= limits.max_conns {
                    let r = handler.refuse(503, "too many connections; retry later");
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
                    let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
                    let _ = stream.read(&mut [0u8; 4096]);
                    let head = format!(
                        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: {}\r\nContent-Length: {}\r\nRetry-After: 1\r\nConnection: close\r\n\r\n",
                        r.content_type,
                        r.body.len()
                    );
                    let _ = stream.write_all(&[head.as_bytes(), &r.body].concat());
                    let _ = stream.shutdown(Shutdown::Write);
                    continue;
                }
                id += 1;
                let Ok(copy) = stream.try_clone() else { continue };
                count2.fetch_add(1, Ordering::SeqCst);
                open2.lock().unwrap_or_else(|e| e.into_inner()).insert(id, copy);
                let seat = Seat { id, open: open2.clone(), count: count2.clone() };
                let (handler, limits, stopping) = (handler.clone(), limits.clone(), stop2.clone());
                // A thread that cannot be started drops the seat and the stream.
                let _ = thread::Builder::new().name("http".into()).spawn(move || {
                    let _seat = seat;
                    let _ = connection(stream, &*handler, &limits, &stopping);
                });
            }
        })?;
        Ok(Server { addr, stopping, open, count, accept: Some(accept) })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Connections open now.
    pub fn connections(&self) -> usize {
        self.count.load(Ordering::SeqCst)
    }

    /// Stops accepting, lets running replies end themselves, and cuts what is left after `wait`.
    pub fn shutdown(&mut self, wait: Duration) {
        let Some(accept) = self.accept.take() else { return };
        self.stopping.store(true, Ordering::SeqCst);
        // Wakes the blocked accept.
        let mut to = self.addr;
        if to.ip().is_unspecified() {
            to.set_ip(if to.is_ipv4() { [127, 0, 0, 1].into() } else { std::net::Ipv6Addr::LOCALHOST.into() });
        }
        // Tried again for a while: the system may have no client port free for a moment.
        for _ in 0..50 {
            if TcpStream::connect_timeout(&to, Duration::from_secs(1)).is_ok() {
                let _ = accept.join();
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        let end = Instant::now() + wait;
        while self.connections() > 0 && Instant::now() < end {
            thread::sleep(Duration::from_millis(5));
        }
        for s in self.open.lock().unwrap_or_else(|e| e.into_inner()).values() {
            let _ = s.shutdown(Shutdown::Both);
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.shutdown(Duration::from_secs(5));
    }
}
