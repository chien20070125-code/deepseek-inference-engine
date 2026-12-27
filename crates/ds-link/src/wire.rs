//! Frame format: 24-byte header, payload, 16-byte tag.
//!
//! ```text
//! header (24 B, little endian): type u16 | flags u16 | conversation u32 | seq u64 | length u32 | aux u32
//! payload (length bytes)
//! tag (16 B): AES-128-GMAC over  header || payload, the frame's number as its nonce
//! ```
//! `aux` (a field once reserved): how many bytes of the message come after this frame's.
//! Before the handshake has finished the tag is a plain checksum of 8 bytes (SipHash-2-4 with a zero key: the same in every version, so that peers of
//! two versions can tell each other); afterwards each direction of a connection has its own 16-byte key derived from the pre-shared key and both
//! nonces, and an implicit frame counter that is the nonce of the tag (no replay, no reorder, no frame dropped inside one connection without the
//! tag failing). A nonce never comes twice under a key: the counter starts with the key, goes up with every frame, and a frame of another
//! direction or connection has another key.

use crate::gmac::{Gmac, Sum};
use crate::sha256::ct_eq;
use crate::siphash::Sip24;
use std::io::{self, Read, Write};

pub const HDR: usize = 24;
pub const TAG: usize = 16;
/// ... of a frame of the handshake
const PLAIN_TAG: usize = 8;

// frame types
pub const T_HELLO: u16 = 1;
pub const T_HELLO_REPLY: u16 = 2;
pub const T_AUTH: u16 = 3;
pub const T_READY: u16 = 4;
pub const T_REFUSE: u16 = 5;
pub const T_PING: u16 = 10;
pub const T_PONG: u16 = 11;
pub const T_ACK: u16 = 12;
pub const T_BYE: u16 = 13;
/// keeps the way warm, see [`crate::LinkConfig::warm`]; with [`F_LAST`]: the answer to one
pub const T_WARM: u16 = 14;
pub const T_RUN: u16 = 20;
pub const T_RUN_OK: u16 = 21;
pub const T_DISCARD: u16 = 22;
pub const T_COMMIT: u16 = 23;
pub const T_ABORT: u16 = 24;
pub const T_ABORT_OK: u16 = 25;
pub const T_CONTROL: u16 = 26;
pub const T_BULK: u16 = 30;

// flags
/// last frame of a message
pub const F_LAST: u16 = 1;
/// bulk sequence namespace (otherwise the ordered namespace)
pub const F_BULK: u16 = 2;
/// speculative window (RUN)
pub const F_SPEC: u16 = 4;
/// first frame of a message: its bytes and those that follow are the whole message
pub const F_FIRST: u16 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub ty: u16,
    pub flags: u16,
    pub conv: u32,
    pub seq: u64,
    pub len: u32,
    pub aux: u32,
}

impl Header {
    pub fn to_bytes(&self) -> [u8; HDR] {
        let mut b = [0u8; HDR];
        b[0..2].copy_from_slice(&self.ty.to_le_bytes());
        b[2..4].copy_from_slice(&self.flags.to_le_bytes());
        b[4..8].copy_from_slice(&self.conv.to_le_bytes());
        b[8..16].copy_from_slice(&self.seq.to_le_bytes());
        b[16..20].copy_from_slice(&self.len.to_le_bytes());
        b[20..24].copy_from_slice(&self.aux.to_le_bytes());
        b
    }
    pub fn from_bytes(b: &[u8; HDR]) -> Header {
        Header {
            ty: u16::from_le_bytes([b[0], b[1]]),
            flags: u16::from_le_bytes([b[2], b[3]]),
            conv: u32::from_le_bytes(b[4..8].try_into().unwrap()),
            seq: u64::from_le_bytes(b[8..16].try_into().unwrap()),
            len: u32::from_le_bytes(b[16..20].try_into().unwrap()),
            aux: u32::from_le_bytes(b[20..24].try_into().unwrap()),
        }
    }
}

#[derive(Debug)]
pub enum WireError {
    Io(io::Error),
    /// the tag does not match: corrupted, forged, replayed or out of order
    BadTag,
    /// the length field is above the allowed maximum (checked before allocating)
    TooLong(u32),
}

impl From<io::Error> for WireError {
    fn from(e: io::Error) -> Self {
        WireError::Io(e)
    }
}

impl std::fmt::Display for WireError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WireError::Io(e) => write!(f, "io: {e}"),
            WireError::BadTag => write!(f, "frame tag mismatch"),
            WireError::TooLong(n) => write!(f, "frame length {n} above the limit"),
        }
    }
}

/// Per-direction tag state.
#[derive(Clone)]
pub struct Tagger(Tags);

#[derive(Clone)]
enum Tags {
    Plain,
    Keyed { mac: Box<Gmac>, counter: u64 },
}

/// What has been summed up of a frame.
enum Part {
    Plain(Sip24),
    Keyed(Sum),
}

impl Tagger {
    /// Handshake phase: a checksum.
    pub fn plain() -> Tagger {
        Tagger(Tags::Plain)
    }
    pub fn keyed(key: [u8; 16]) -> Tagger {
        Tagger(Tags::Keyed { mac: Box::new(Gmac::new(&key)), counter: 0 })
    }
    /// Bytes of a tag.
    fn bytes(&self) -> usize {
        if matches!(self.0, Tags::Plain) { PLAIN_TAG } else { TAG }
    }
    fn begin(&self, hdr: &[u8; HDR]) -> Part {
        let mut p = match self.0 {
            Tags::Plain => {
                let mut s = Sip24::new(&[0; 16]);
                s.write(&[0; 8]);
                Part::Plain(s)
            }
            Tags::Keyed { .. } => Part::Keyed(Sum::default()),
        };
        self.add(&mut p, hdr);
        p
    }
    fn add(&self, p: &mut Part, d: &[u8]) {
        match (p, &self.0) {
            (Part::Plain(s), _) => s.write(d),
            (Part::Keyed(s), Tags::Keyed { mac, .. }) => mac.add(s, d),
            _ => unreachable!("a part of another tagger"),
        }
    }
    /// The tag of the frame that has been summed up; the next frame has the next number. Only the first `bytes()` of it count.
    fn end(&mut self, p: Part) -> [u8; TAG] {
        match (p, &mut self.0) {
            (Part::Keyed(s), Tags::Keyed { mac, counter }) => {
                let t = mac.tag(s, *counter);
                *counter = counter.checked_add(1).expect("a connection of 2^64 frames");
                t
            }
            (Part::Plain(s), _) => (s.finish() as u128).to_le_bytes(),
            _ => unreachable!("a part of another tagger"),
        }
    }
}

pub struct Frame {
    pub hdr: Header,
    pub payload: Vec<u8>,
}

/// Write all of three pieces with as few calls as possible.
fn write_three<W: Write>(w: &mut W, p: [&[u8]; 3]) -> io::Result<()> {
    let mut v = p.map(io::IoSlice::new);
    let mut v = &mut v[..];
    io::IoSlice::advance_slices(&mut v, 0); // without the empty ones
    while !v.is_empty() {
        match w.write_vectored(v) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(n) => io::IoSlice::advance_slices(&mut v, n),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Write one frame. Small frames go out in a single `write_all` (one packet), others without a copy of the payload.
pub fn write_frame<W: Write>(
    w: &mut W,
    t: &mut Tagger,
    scratch: &mut Vec<u8>,
    hdr: &Header,
    payload: &[u8],
) -> io::Result<()> {
    debug_assert_eq!(hdr.len as usize, payload.len());
    let hb = hdr.to_bytes();
    let mut sum = t.begin(&hb);
    t.add(&mut sum, payload);
    let (n, tag) = (t.bytes(), t.end(sum));
    let tag = &tag[..n];
    if payload.len() <= 4096 {
        scratch.clear();
        scratch.extend_from_slice(&hb);
        scratch.extend_from_slice(payload);
        scratch.extend_from_slice(tag);
        w.write_all(scratch)
    } else {
        write_three(w, [&hb, payload, tag])
    }
}

/// Read the header of a frame. Nothing in it can be trusted before [`read_rest`] has returned.
pub fn read_header<R: Read>(r: &mut R, max_payload: usize) -> Result<Header, WireError> {
    let mut hb = [0u8; HDR];
    r.read_exact(&mut hb)?;
    let hdr = Header::from_bytes(&hb);
    if hdr.len as usize > max_payload {
        return Err(WireError::TooLong(hdr.len));
    }
    Ok(hdr)
}

/// Read the payload of the frame with this header behind what `to` holds, and verify the frame. It is summed up piece by piece while it comes in.
pub fn read_rest<R: Read>(r: &mut R, t: &mut Tagger, hdr: &Header, to: &mut Vec<u8>) -> Result<(), WireError> {
    let mut at = to.len();
    to.resize(at + hdr.len as usize, 0);
    let mut sum = t.begin(&hdr.to_bytes());
    while at < to.len() {
        match r.read(&mut to[at..]) {
            Ok(0) => return Err(WireError::Io(io::ErrorKind::UnexpectedEof.into())),
            Ok(n) => {
                t.add(&mut sum, &to[at..at + n]);
                at += n;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e.into()),
        }
    }
    let (mut tag, n) = ([0u8; TAG], t.bytes());
    r.read_exact(&mut tag[..n])?;
    if !ct_eq(&t.end(sum)[..n], &tag[..n]) {
        return Err(WireError::BadTag);
    }
    Ok(())
}

/// Read and verify one frame.
pub fn read_frame<R: Read>(r: &mut R, t: &mut Tagger, max_payload: usize) -> Result<Frame, WireError> {
    let hdr = read_header(r, max_payload)?;
    let mut payload = Vec::new();
    read_rest(r, t, &hdr, &mut payload)?;
    Ok(Frame { hdr, payload })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hdr(len: usize) -> Header {
        Header { ty: T_RUN, flags: F_LAST | F_SPEC, conv: 7, seq: 99, len: len as u32, aux: 0 }
    }

    #[test]
    fn roundtrip_plain_and_keyed() {
        for keyed in [false, true] {
            let key = [9u8; 16];
            let mut tx = if keyed { Tagger::keyed(key) } else { Tagger::plain() };
            let mut rx = tx.clone();
            let mut buf = Vec::new();
            let mut sc = Vec::new();
            for n in [0usize, 1, 100, 70_000] {
                let p: Vec<u8> = (0..n).map(|i| (i * 13) as u8).collect();
                write_frame(&mut buf, &mut tx, &mut sc, &hdr(n), &p).unwrap();
            }
            let mut cur = io::Cursor::new(buf);
            for n in [0usize, 1, 100, 70_000] {
                let f = read_frame(&mut cur, &mut rx, 1 << 20).unwrap();
                assert_eq!(f.hdr, hdr(n));
                assert_eq!(f.payload.len(), n);
            }
        }
    }

    #[test]
    fn corrupted_frame_is_rejected_at_every_position() {
        let key = [5u8; 16];
        let p: Vec<u8> = (0..300u32).map(|i| i as u8).collect();
        let mut tx = Tagger::keyed(key);
        let mut sc = Vec::new();
        let mut good = Vec::new();
        write_frame(&mut good, &mut tx, &mut sc, &hdr(p.len()), &p).unwrap();
        for pos in 0..good.len() {
            let mut bad = good.clone();
            bad[pos] ^= 0x10;
            let mut rx = Tagger::keyed(key);
            let r = read_frame(&mut io::Cursor::new(bad), &mut rx, 1 << 20);
            // a flipped length byte may give TooLong / short read; any error is a rejection
            assert!(r.is_err(), "flip at byte {pos} was accepted");
        }
        let mut rx = Tagger::keyed(key);
        assert!(read_frame(&mut io::Cursor::new(good), &mut rx, 1 << 20).is_ok());
    }

    #[test]
    fn replay_reorder_and_wrong_key_are_rejected() {
        let key = [5u8; 16];
        let mut tx = Tagger::keyed(key);
        let mut sc = Vec::new();
        let (mut f1, mut f2) = (Vec::new(), Vec::new());
        write_frame(&mut f1, &mut tx, &mut sc, &hdr(3), b"abc").unwrap();
        write_frame(&mut f2, &mut tx, &mut sc, &hdr(3), b"abc").unwrap();
        // same frame twice
        let mut rx = Tagger::keyed(key);
        let twice = [f1.clone(), f1.clone()].concat();
        let mut c = io::Cursor::new(twice);
        assert!(read_frame(&mut c, &mut rx, 99).is_ok());
        assert!(matches!(read_frame(&mut c, &mut rx, 99), Err(WireError::BadTag)));
        // swapped order
        let mut rx = Tagger::keyed(key);
        let mut c = io::Cursor::new([f2.clone(), f1.clone()].concat());
        assert!(matches!(read_frame(&mut c, &mut rx, 99), Err(WireError::BadTag)));
        // wrong key
        let mut rx = Tagger::keyed([6u8; 16]);
        assert!(matches!(read_frame(&mut io::Cursor::new(f1), &mut rx, 99), Err(WireError::BadTag)));
    }

    #[test]
    fn length_limit_is_checked_before_allocation() {
        let mut buf = Vec::new();
        let mut h = hdr(0);
        h.len = u32::MAX; // lies about its length
        let hb = h.to_bytes();
        buf.extend_from_slice(&hb);
        let mut rx = Tagger::plain();
        assert!(matches!(read_frame(&mut io::Cursor::new(buf), &mut rx, 1 << 20), Err(WireError::TooLong(_))));
    }
}
