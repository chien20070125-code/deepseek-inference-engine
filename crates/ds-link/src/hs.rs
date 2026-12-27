//! Handshake: hello (version, model identity, settings, session), mutual proof of
//! the pre-shared key (HMAC-SHA-256 over both hellos, each side contributes a
//! fresh 16-byte nonce), derivation of one tag key per direction.
//!
//! client -> HELLO | server -> HELLO_REPLY(hello, proof) or REFUSE(code) |
//! client -> AUTH(proof) | server -> READY. A wrong key ends with the client
//! seeing `AuthFailed` (server proof does not verify) or the server dropping the
//! connection without a word (client proof does not verify).

use crate::sha256::{ct_eq, hmac_sha256};
use crate::util::{os_random, Key};
use crate::wire::*;
use crate::{LinkError, Result};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

pub const PROTO_VERSION: u16 = 4;
const MAGIC: &[u8; 4] = b"DSLK";
pub const HELLO_LEN: usize = 76;
/// capability bit: rows may arrive as fp16
pub const CAP_F16: u32 = 1;
/// capability bit: the connection belongs to a session that has had others, so a server that does not know it must not begin a new one
pub const GOES_ON: u32 = 2;

/// What both PCs must agree on: the model (layout hash) and the settings fingerprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Identity {
    pub model_id: [u8; 32],
    pub settings: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum RefuseCode {
    Version = 1,
    Model = 2,
    Settings = 3,
    Role = 4,
    Busy = 5,
    Malformed = 6,
}

impl RefuseCode {
    fn from_u8(v: u8) -> RefuseCode {
        match v {
            1 => RefuseCode::Version,
            2 => RefuseCode::Model,
            3 => RefuseCode::Settings,
            4 => RefuseCode::Role,
            5 => RefuseCode::Busy,
            _ => RefuseCode::Malformed,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Hello {
    pub version: u16,
    /// 0 = client (main PC), 1 = server (worker)
    pub role: u8,
    pub path: u8,
    pub session: u64,
    pub id: Identity,
    pub caps: u32,
    pub nonce: [u8; 16],
}

impl Hello {
    pub fn to_bytes(&self) -> [u8; HELLO_LEN] {
        let mut b = [0u8; HELLO_LEN];
        b[0..4].copy_from_slice(MAGIC);
        b[4..6].copy_from_slice(&self.version.to_le_bytes());
        b[6] = self.role;
        b[7] = self.path;
        b[8..16].copy_from_slice(&self.session.to_le_bytes());
        b[16..48].copy_from_slice(&self.id.model_id);
        b[48..56].copy_from_slice(&self.id.settings.to_le_bytes());
        b[56..60].copy_from_slice(&self.caps.to_le_bytes());
        b[60..76].copy_from_slice(&self.nonce);
        b
    }
    pub fn from_bytes(b: &[u8]) -> Option<Hello> {
        if b.len() < HELLO_LEN || &b[0..4] != MAGIC {
            return None;
        }
        Some(Hello {
            version: u16::from_le_bytes([b[4], b[5]]),
            role: b[6],
            path: b[7],
            session: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            id: Identity {
                model_id: b[16..48].try_into().unwrap(),
                settings: u64::from_le_bytes(b[48..56].try_into().unwrap()),
            },
            caps: u32::from_le_bytes(b[56..60].try_into().unwrap()),
            nonce: b[60..76].try_into().unwrap(),
        })
    }
    /// What the session is for ([`crate::LinkConfig::kind`]): the second byte of the capabilities.
    pub fn kind(&self) -> u8 {
        (self.caps >> 8) as u8
    }
    pub fn goes_on(&self) -> bool {
        self.caps & GOES_ON != 0
    }
    pub fn new(role: u8, path: u8, session: u64, id: Identity) -> Hello {
        let mut nonce = [0u8; 16];
        os_random(&mut nonce).expect("os random");
        Hello { version: PROTO_VERSION, role, path, session, id, caps: CAP_F16, nonce }
    }
}

pub struct Established {
    pub peer: Hello,
    pub tx: Tagger,
    pub rx: Tagger,
}

fn proofs(key: &Key, cli: &[u8], srv: &[u8]) -> ([u8; 32], [u8; 32], [u8; 32]) {
    let ps = hmac_sha256(&key.0, &[b"dslk-srv", cli, srv]);
    let pc = hmac_sha256(&key.0, &[b"dslk-cli", cli, srv]);
    let sk = hmac_sha256(&key.0, &[b"dslk-key", cli, srv]);
    (ps, pc, sk)
}

fn dir_keys(sk: &[u8; 32]) -> ([u8; 16], [u8; 16]) {
    let a = hmac_sha256(sk, &[b"c2s"]);
    let b = hmac_sha256(sk, &[b"s2c"]);
    (a[..16].try_into().unwrap(), b[..16].try_into().unwrap())
}

fn send_plain(s: &mut TcpStream, ty: u16, payload: &[u8]) -> Result<()> {
    let mut t = Tagger::plain();
    let mut sc = Vec::new();
    let h = Header { ty, flags: 0, conv: 0, seq: 0, len: payload.len() as u32, aux: 0 };
    write_frame(s, &mut t, &mut sc, &h, payload)?;
    s.flush()?;
    Ok(())
}

/// Reads until a moment, however few bytes come at a time. Unbuffered: nothing after the last frame of the handshake may be swallowed.
struct Until<'a>(&'a TcpStream, Instant);

impl Read for Until<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let left = self.1.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(std::io::ErrorKind::TimedOut.into());
        }
        self.0.set_read_timeout(Some(left))?;
        self.0.read(buf)
    }
}

fn recv_plain(r: &mut Until) -> Result<Frame> {
    let mut t = Tagger::plain();
    Ok(read_frame(r, &mut t, 4096)?)
}

fn check_identity(mine: &Identity, theirs: &Hello) -> Option<RefuseCode> {
    if theirs.version != PROTO_VERSION {
        Some(RefuseCode::Version)
    } else if theirs.id.model_id != mine.model_id {
        Some(RefuseCode::Model)
    } else if theirs.id.settings != mine.settings {
        Some(RefuseCode::Settings)
    } else {
        None
    }
}

/// Client side. `stream` is connected; all of it takes `timeout` at most. `goes_on`: the session has had connections before.
pub fn client_handshake(
    stream: &mut TcpStream,
    key: &Key,
    id: Identity,
    session: u64,
    path: u8,
    kind: u8,
    goes_on: bool,
    timeout: Duration,
) -> Result<Established> {
    stream.set_write_timeout(Some(timeout))?;
    let rd = stream.try_clone()?;
    let mut rd = Until(&rd, Instant::now() + timeout);
    let my = Hello { caps: CAP_F16 | if goes_on { GOES_ON } else { 0 } | (kind as u32) << 8, ..Hello::new(0, path, session, id) };
    let my_b = my.to_bytes();
    send_plain(stream, T_HELLO, &my_b)?;
    let f = recv_plain(&mut rd)?;
    match f.hdr.ty {
        T_REFUSE => {
            return Err(LinkError::Refused(RefuseCode::from_u8(f.payload.first().copied().unwrap_or(0))));
        }
        T_HELLO_REPLY if f.payload.len() == HELLO_LEN + 32 => {}
        _ => return Err(LinkError::Protocol("unexpected frame in handshake".into())),
    }
    let srv_b = &f.payload[..HELLO_LEN];
    let srv = Hello::from_bytes(srv_b).ok_or_else(|| LinkError::Protocol("bad server hello".into()))?;
    if srv.role != 1 {
        return Err(LinkError::Refused(RefuseCode::Role));
    }
    if let Some(c) = check_identity(&id, &srv) {
        return Err(LinkError::Refused(c));
    }
    let (ps, pc, sk) = proofs(key, &my_b, srv_b);
    if !ct_eq(&ps, &f.payload[HELLO_LEN..]) {
        return Err(LinkError::AuthFailed);
    }
    send_plain(stream, T_AUTH, &pc)?;
    let f = recv_plain(&mut rd).map_err(|e| match e {
        LinkError::Io(_) => LinkError::AuthFailed, // server dropped us without a word
        o => o,
    })?;
    if f.hdr.ty != T_READY {
        return Err(LinkError::AuthFailed);
    }
    let (c2s, s2c) = dir_keys(&sk);
    Ok(Established { peer: srv, tx: Tagger::keyed(c2s), rx: Tagger::keyed(s2c) })
}

/// Server side. Returns `Err(Refused(code))` after telling the client the code
/// (version / model / settings / role), `Err(AuthFailed)` after dropping silently.
pub fn server_handshake(stream: &mut TcpStream, key: &Key, id: Identity, path: u8, timeout: Duration) -> Result<Established> {
    stream.set_write_timeout(Some(timeout))?;
    let rd = stream.try_clone()?;
    let mut rd = Until(&rd, Instant::now() + timeout);
    let f = recv_plain(&mut rd)?;
    if f.hdr.ty != T_HELLO {
        return Err(LinkError::Protocol("first frame is not HELLO".into()));
    }
    let cli_b = f.payload.clone();
    let cli = match Hello::from_bytes(&cli_b) {
        Some(h) if cli_b.len() == HELLO_LEN => h,
        _ => {
            let _ = send_plain(stream, T_REFUSE, &[RefuseCode::Malformed as u8]);
            return Err(LinkError::Refused(RefuseCode::Malformed));
        }
    };
    let refuse = if cli.role != 0 { Some(RefuseCode::Role) } else { check_identity(&id, &cli) };
    if let Some(c) = refuse {
        let _ = send_plain(stream, T_REFUSE, &[c as u8]);
        return Err(LinkError::Refused(c));
    }
    let my = Hello::new(1, path, cli.session, id);
    let my_b = my.to_bytes();
    let (ps, pc, sk) = proofs(key, &cli_b, &my_b);
    let mut reply = my_b.to_vec();
    reply.extend_from_slice(&ps);
    send_plain(stream, T_HELLO_REPLY, &reply)?;
    let f = match recv_plain(&mut rd) {
        Ok(f) => f,
        Err(_) => return Err(LinkError::AuthFailed), // the client hung up: it did not like our proof
    };
    if f.hdr.ty != T_AUTH || !ct_eq(&pc, &f.payload) {
        return Err(LinkError::AuthFailed);
    }
    send_plain(stream, T_READY, &[])?;
    let (c2s, s2c) = dir_keys(&sk);
    Ok(Established { peer: cli, tx: Tagger::keyed(s2c), rx: Tagger::keyed(c2s) })
}
