//! Application messages and their wire bodies.

use crate::rows::{self, RowFmt};
use crate::wire::*;

/// Largest window (rows) of one RUN.
pub const MAX_T: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// RUN, RUN_OK, DISCARD, COMMIT, ABORT, ABORT_OK
    Latency,
    /// opaque control messages (ordered with the latency class)
    Control,
    /// bulk transfers (TAIL, KV_APPEND, SNAP ...), unordered, own sequence space
    Bulk,
}

/// RUN: main -> worker. `rows` holds `T x vals_per_row` stream values (sent as
/// `fmt`), `pre` holds `T x pre_per_row` values that always travel as f32.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub window: u32,
    pub spec: bool,
    pub p0: u32,
    pub tokens: Vec<u32>,
    pub fmt: RowFmt,
    pub vals_per_row: u32,
    pub rows: Vec<f32>,
    pub pre_per_row: u32,
    pub pre: Vec<f32>,
}

/// RUN_OK: worker -> main. `rows` as in a RUN; `taps` (what the drafter reads): any number of rows as long as those, sent as `tap_fmt`;
/// `more`: values that always travel as f32.
#[derive(Clone, Debug, PartialEq)]
pub struct RunOk {
    pub window: u32,
    pub fmt: RowFmt,
    pub vals_per_row: u32,
    pub rows: Vec<f32>,
    pub tap_fmt: RowFmt,
    pub taps: Vec<f32>,
    pub more: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Message {
    Run(Run),
    RunOk(RunOk),
    /// drop a speculative window's side buffers, stop it if still running
    Discard { window: u32 },
    Commit { window: u32, n_keep: u32 },
    Abort { window: u32 },
    AbortOk { window: u32, valid_len: u32 },
    Control(Vec<u8>),
    Bulk(Vec<u8>),
}

fn put_u32(o: &mut Vec<u8>, v: u32) {
    o.extend_from_slice(&v.to_le_bytes());
}

/// A [`Run`] whose values lie elsewhere.
#[derive(Clone, Copy)]
pub struct RunRef<'a> {
    pub window: u32,
    pub spec: bool,
    pub p0: u32,
    pub tokens: &'a [u32],
    pub fmt: RowFmt,
    pub vals_per_row: u32,
    pub rows: &'a [f32],
    pub pre_per_row: u32,
    pub pre: &'a [f32],
}

impl RunRef<'_> {
    pub(crate) fn body(&self) -> Result<Vec<u8>, String> {
        let t = self.tokens.len();
        if t == 0 || t > MAX_T {
            return Err(format!("RUN with {t} rows (1..={MAX_T})"));
        }
        if self.rows.len() != t * self.vals_per_row as usize || self.pre.len() != t * self.pre_per_row as usize {
            return Err("RUN: row or pre length does not match T".into());
        }
        let n = self.vals_per_row as usize;
        let mut o = Vec::with_capacity(24 + 4 * t + t * self.fmt.row_bytes(n) + 4 * self.pre.len());
        for v in [self.window, self.p0, t as u32, self.vals_per_row, self.pre_per_row, self.fmt as u32] {
            put_u32(&mut o, v);
        }
        for tok in self.tokens {
            put_u32(&mut o, *tok);
        }
        rows::pack(self.rows, n, self.fmt, &mut o);
        rows::pack(self.pre, 1, RowFmt::F32, &mut o);
        Ok(o)
    }
}

/// A [`RunOk`] whose values lie elsewhere; `taps` in pieces of whole rows.
#[derive(Clone, Copy)]
pub struct RunOkRef<'a> {
    pub window: u32,
    pub fmt: RowFmt,
    pub vals_per_row: u32,
    pub rows: &'a [f32],
    pub tap_fmt: RowFmt,
    pub taps: &'a [&'a [f32]],
    pub more: &'a [f32],
}

impl RunOkRef<'_> {
    pub(crate) fn body(&self) -> Result<Vec<u8>, String> {
        let n = self.vals_per_row as usize;
        if n == 0 || self.taps.iter().chain([&self.rows]).any(|p| p.len() % n != 0) {
            return Err("RUN_OK: rows not a multiple of vals_per_row".into());
        }
        let (t, taps) = (self.rows.len() / n, self.taps.iter().map(|p| p.len() / n).sum::<usize>());
        if t == 0 || t > MAX_T {
            return Err(format!("RUN_OK with {t} rows"));
        }
        let mut o = Vec::with_capacity(24 + t * self.fmt.row_bytes(n) + taps * self.tap_fmt.row_bytes(n) + 4 * self.more.len());
        for v in [self.window, t as u32, self.vals_per_row, taps as u32, self.more.len() as u32, self.fmt as u32 | (self.tap_fmt as u32) << 8] {
            put_u32(&mut o, v);
        }
        rows::pack(self.rows, n, self.fmt, &mut o);
        self.taps.iter().for_each(|p| rows::pack(p, n, self.tap_fmt, &mut o));
        rows::pack(self.more, 1, RowFmt::F32, &mut o);
        Ok(o)
    }
}

struct Rd<'a>(&'a [u8]);
impl<'a> Rd<'a> {
    fn u32(&mut self) -> Result<u32, String> {
        if self.0.len() < 4 {
            return Err("short body".into());
        }
        let v = u32::from_le_bytes(self.0[..4].try_into().unwrap());
        self.0 = &self.0[4..];
        Ok(v)
    }
    fn u8(&mut self) -> Result<u8, String> {
        if self.0.is_empty() {
            return Err("short body".into());
        }
        let v = self.0[0];
        self.0 = &self.0[1..];
        Ok(v)
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.0.len() < n {
            return Err("short body".into());
        }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
}

impl Message {
    pub fn class(&self) -> Class {
        match self {
            Message::Control(_) => Class::Control,
            Message::Bulk(_) => Class::Bulk,
            _ => Class::Latency,
        }
    }

    /// (frame type, flags without chunk bits, body)
    pub fn encode(&self) -> Result<(u16, u16, Vec<u8>), String> {
        let mut o = Vec::new();
        match self {
            Message::Run(r) => {
                let &Run { window, spec, p0, ref tokens, fmt, vals_per_row, ref rows, pre_per_row, ref pre } = r;
                let body = RunRef { window, spec, p0, tokens, fmt, vals_per_row, rows, pre_per_row, pre }.body()?;
                Ok((T_RUN, if spec { F_SPEC } else { 0 }, body))
            }
            Message::RunOk(r) => {
                Ok((T_RUN_OK, 0, RunOkRef { window: r.window, fmt: r.fmt, vals_per_row: r.vals_per_row, rows: &r.rows, tap_fmt: r.tap_fmt, taps: &[&r.taps], more: &r.more }.body()?))
            }
            Message::Discard { window } => {
                put_u32(&mut o, *window);
                Ok((T_DISCARD, 0, o))
            }
            Message::Commit { window, n_keep } => {
                put_u32(&mut o, *window);
                put_u32(&mut o, *n_keep);
                Ok((T_COMMIT, 0, o))
            }
            Message::Abort { window } => {
                put_u32(&mut o, *window);
                Ok((T_ABORT, 0, o))
            }
            Message::AbortOk { window, valid_len } => {
                put_u32(&mut o, *window);
                put_u32(&mut o, *valid_len);
                Ok((T_ABORT_OK, 0, o))
            }
            Message::Control(b) => Ok((T_CONTROL, 0, b.clone())),
            Message::Bulk(b) => Ok((T_BULK, F_BULK, b.clone())),
        }
    }

    pub fn decode(ty: u16, flags: u16, body: Vec<u8>) -> Result<Message, String> {
        match ty {
            T_RUN => {
                let mut r = Rd(&body);
                let window = r.u32()?;
                let p0 = r.u32()?;
                let t = r.u32()? as usize;
                let vals = r.u32()? as usize;
                let pre_n = r.u32()? as usize;
                let fmt = RowFmt::from_u8(r.u8()?).ok_or("RUN: unknown row format")?;
                r.take(3)?;
                if t == 0 || t > MAX_T {
                    return Err(format!("RUN with {t} rows"));
                }
                let mut tokens = Vec::with_capacity(t);
                for _ in 0..t {
                    tokens.push(r.u32()?);
                }
                // t, vals and pre_n: at most 16 times 32 bits
                let mut rows_v = Vec::new();
                rows::unpack(r.take(t * fmt.row_bytes(vals))?, t, vals, fmt, &mut rows_v)?;
                let mut pre = Vec::new();
                rows::unpack(r.take(t * 4 * pre_n)?, t, pre_n, RowFmt::F32, &mut pre)?;
                if !r.0.is_empty() {
                    return Err("RUN: trailing bytes".into());
                }
                Ok(Message::Run(Run {
                    window,
                    spec: flags & F_SPEC != 0,
                    p0,
                    tokens,
                    fmt,
                    vals_per_row: vals as u32,
                    rows: rows_v,
                    pre_per_row: pre_n as u32,
                    pre,
                }))
            }
            T_RUN_OK => {
                let mut r = Rd(&body);
                let window = r.u32()?;
                let t = r.u32()? as usize;
                let vals = r.u32()? as usize;
                let ntap = r.u32()? as usize;
                let nmore = r.u32()? as usize;
                let mut fmt = || RowFmt::from_u8(r.u8()?).ok_or("RUN_OK: unknown row format".to_string());
                let (fmt, tap_fmt) = (fmt()?, fmt()?);
                r.take(2)?;
                if t == 0 || t > MAX_T || vals == 0 {
                    return Err("RUN_OK: bad shape".into());
                }
                let mut rows_v = Vec::new();
                rows::unpack(r.take(t * fmt.row_bytes(vals))?, t, vals, fmt, &mut rows_v)?;
                let mut taps = Vec::new();
                rows::unpack(r.take(ntap.checked_mul(tap_fmt.row_bytes(vals)).ok_or("RUN_OK: overflow")?)?, ntap, vals, tap_fmt, &mut taps)?;
                let mut more = Vec::new();
                rows::unpack(r.take(4 * nmore)?, nmore, 1, RowFmt::F32, &mut more)?;
                if !r.0.is_empty() {
                    return Err("RUN_OK: trailing bytes".into());
                }
                Ok(Message::RunOk(RunOk { window, fmt, vals_per_row: vals as u32, rows: rows_v, tap_fmt, taps, more }))
            }
            T_DISCARD | T_ABORT => {
                let mut r = Rd(&body);
                let window = r.u32()?;
                if !r.0.is_empty() {
                    return Err("trailing bytes".into());
                }
                Ok(if ty == T_DISCARD { Message::Discard { window } } else { Message::Abort { window } })
            }
            T_COMMIT | T_ABORT_OK => {
                let mut r = Rd(&body);
                let window = r.u32()?;
                let v = r.u32()?;
                if !r.0.is_empty() {
                    return Err("trailing bytes".into());
                }
                Ok(if ty == T_COMMIT {
                    Message::Commit { window, n_keep: v }
                } else {
                    Message::AbortOk { window, valid_len: v }
                })
            }
            T_CONTROL => Ok(Message::Control(body)),
            T_BULK => Ok(Message::Bulk(body)),
            _ => Err(format!("unknown message type {ty}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_messages_roundtrip() {
        let run = |fmt| Run {
            window: 5,
            spec: true,
            p0: 1000,
            tokens: vec![1, 2],
            fmt,
            vals_per_row: 6,
            rows: (0..12).map(|i| i as f32 * 0.5).collect(),
            pre_per_row: 2,
            pre: vec![1.5, -2.5, 3.25, 4.0],
        };
        for fmt in [RowFmt::F32, RowFmt::F16] {
            let m = Message::Run(run(fmt));
            let (ty, fl, b) = m.encode().unwrap();
            assert_eq!(fl & F_SPEC, F_SPEC);
            assert_eq!(Message::decode(ty, fl, b).unwrap(), m); // values are exact in fp16 too
        }
        let ms = [
            Message::RunOk(RunOk { window: 1, fmt: RowFmt::F32, vals_per_row: 3, rows: vec![1.0; 6], tap_fmt: RowFmt::F16, taps: vec![0.5; 9], more: vec![1.1; 2] }),
            Message::Discard { window: 9 },
            Message::Commit { window: 9, n_keep: 4 },
            Message::Abort { window: 2 },
            Message::AbortOk { window: 2, valid_len: 77 },
            Message::Control(vec![1, 2, 3]),
            Message::Bulk(vec![9; 10]),
        ];
        for m in ms {
            let (ty, fl, b) = m.encode().unwrap();
            assert_eq!(Message::decode(ty, fl, b).unwrap(), m);
        }
    }

    #[test]
    fn bad_bodies_are_errors() {
        let m = Message::Discard { window: 1 };
        let (ty, fl, mut b) = m.encode().unwrap();
        b.push(0);
        assert!(Message::decode(ty, fl, b).is_err());
        assert!(Message::decode(T_RUN, 0, vec![0; 5]).is_err());
        assert!(Message::decode(999, 0, vec![]).is_err());
        let too_many = Message::Run(Run {
            window: 0,
            spec: false,
            p0: 0,
            tokens: vec![0; MAX_T + 1],
            fmt: RowFmt::F32,
            vals_per_row: 1,
            rows: vec![0.0; MAX_T + 1],
            pre_per_row: 0,
            pre: vec![],
        });
        assert!(too_many.encode().is_err());
    }
}
