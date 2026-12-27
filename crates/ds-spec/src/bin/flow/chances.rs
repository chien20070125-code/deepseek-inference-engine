//! What the drafter and the trunk said at every position of recorded replies: the records of `dsrs gpu-generate --chances`, and the same packed.

/// Rows of the drafter's block.
pub const B: usize = 5;
/// First word of the record of a reply (ds-engine/src/chances.rs), and of a packed one.
const MAGIC: u32 = 0x3143_4c46;
const PACKED: &[u8; 4] = b"FLC3";
/// Bytes of a packed position.
const SIZE: usize = 2 * B + B * (B - 1);

/// One position of a reply, that of the token to draft after.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Place {
    /// Confidence of the block's rows along the text that came.
    pub conf: [f32; B],
    /// How likely the draft of a row stands, the text being what it is, if those before it do: min(1, q / p) of the token that came.
    pub keep: [f32; B],
    /// The confidences behind a draft in row i that does not stand (rows i + 1 ..).
    pub off: [[f32; B]; B],
    /// `same[d][i]`: the block drafted d positions before has a draft that stands where this one has its row i. How likely this one drafts the same.
    pub same: [[f32; B]; B],
}

/// The pairs i < j, and d, i with d + i < B.
fn pairs() -> impl Iterator<Item = (usize, usize)> {
    (0..B).flat_map(|i| (i + 1..B).map(move |j| (i, j)))
}

/// What the draft of a row is drawn from.
struct Row {
    id: Vec<u32>,
    q: Vec<f32>,
}

impl Row {
    /// The part of [0, 1) for which a draw is `t`.
    fn part(&self, t: u32) -> (f32, f32) {
        let mut at = 0.0;
        for (id, q) in self.id.iter().zip(&self.q) {
            if *id == t {
                return (at, at + q);
            }
            at += q;
        }
        (0.0, 0.0)
    }
}

/// The replies of a file.
pub fn load(file: &str) -> Vec<Vec<Place>> {
    let bytes = std::fs::read(file).unwrap_or_else(|e| panic!("{file}: {e}"));
    if bytes.starts_with(PACKED) { unpack(&bytes[4..]) } else { records(file, &bytes) }
}

fn records(file: &str, bytes: &[u8]) -> Vec<Vec<Place>> {
    let w: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let (mut at, mut out) = (0, Vec::new());
    while at < w.len() {
        assert_eq!((w[at], w[at + 2]), (MAGIC, B as u32), "{file}: no record of --chances");
        let (n, top) = (w[at + 1] as usize, w[at + 3] as usize);
        at += 4;
        let mut places: Vec<Place> = Vec::with_capacity(n);
        let mut rows: Vec<Vec<Row>> = Vec::new();
        for k in 0..n {
            // the tokens that came, how likely the trunk had them; the rows: token, chance in the drafter's row, in the trunk's; confidences; behind wrong drafts
            let f = |i: usize| f32::from_bits(w[at + i]);
            let text: [u32; B] = std::array::from_fn(|i| w[at + i]);
            let row = |r: usize| {
                let of = |j: usize| (0..top).map(move |t| 2 * B + (r * top + t) * 3 + j);
                Row { id: of(0).map(|i| w[at + i]).collect(), q: of(1).map(f).collect() }
            };
            let c = 2 * B + 3 * B * top;
            rows.push((0..B).map(row).collect());
            let mut p = Place { conf: std::array::from_fn(|i| f(c + i)), ..Default::default() };
            for (i, r) in rows[k].iter().enumerate() {
                let (a, b) = r.part(text[i]);
                p.keep[i] = ((b - a) / f(B + i)).min(1.0);
            }
            for (i, j) in pairs() {
                p.off[i][j] = f(c + B + i * (B + 1) + 1 + j);
            }
            for (d, i) in (1..B.min(k + 1)).flat_map(|d| (0..B - d).map(move |i| (d, i))) {
                // the numbers that drafts are drawn with belong to the positions
                let (old, new) = (rows[k - d][d + i].part(text[i]), rows[k][i].part(text[i]));
                p.same[d][i] = if old.1 > old.0 { ((old.1.min(new.1) - old.0.max(new.0)) / (old.1 - old.0)).clamp(0.0, 1.0) } else { 0.0 };
            }
            places.push(p);
            at += c + B + (B - 1) * (B + 1);
        }
        out.push(places);
    }
    out
}

/// The numbers of a position in the order in which they are packed, a byte each, in 255ths.
fn numbers(p: &mut Place) -> Vec<&mut f32> {
    let mut v: Vec<&mut f32> = p.conf.iter_mut().chain(&mut p.keep).collect();
    v.extend(p.off.iter_mut().enumerate().flat_map(|(i, r)| r.iter_mut().skip(i + 1)));
    v.extend(p.same.iter_mut().enumerate().skip(1).flat_map(|(d, r)| r.iter_mut().take(B - d)));
    v
}

pub fn pack(replies: &[Vec<Place>]) -> Vec<u8> {
    let mut out = PACKED.to_vec();
    for r in replies {
        out.extend_from_slice(&(r.len() as u32).to_le_bytes());
        r.iter().for_each(|p| out.extend(numbers(&mut p.clone()).into_iter().map(|x| (*x * 255.0).round().clamp(0.0, 255.0) as u8)));
    }
    out
}

fn unpack(mut b: &[u8]) -> Vec<Vec<Place>> {
    let mut out = Vec::new();
    while let Some((n, rest)) = b.split_first_chunk::<4>() {
        let (these, rest) = rest.split_at(u32::from_le_bytes(*n) as usize * SIZE);
        let place = |b: &[u8]| {
            let mut p = Place::default();
            numbers(&mut p).into_iter().zip(b).for_each(|(x, b)| *x = *b as f32 / 255.0);
            p
        };
        out.push(these.chunks_exact(SIZE).map(place).collect());
        b = rest;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_and_back() {
        let mut p = Place::default();
        let n = numbers(&mut p).len();
        assert_eq!(n, SIZE);
        numbers(&mut p).into_iter().enumerate().for_each(|(i, x)| *x = i as f32 / 255.0);
        let r = vec![vec![p.clone(); 3], vec![p; 2]];
        assert_eq!(unpack(&pack(&r)[4..]), r);
    }
}
