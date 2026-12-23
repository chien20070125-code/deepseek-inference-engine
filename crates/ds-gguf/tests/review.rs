//! Edge cases added in review: huge shard totals in file names, split keys on a lone file,
//! forged `TensorInfo` values, 64-bit offsets, odd alignments and metadata edge cases.

mod common;
use common::*;
use ds_gguf::{Error, GgufSet, MetaArray};
use std::io::{Seek, SeekFrom, Write};

fn open_bytes(bytes: &[u8]) -> Result<GgufSet, Error> {
    let tmp = Tmp::new();
    let p = tmp.write("m.gguf", bytes);
    GgufSet::open(&p)
}

/// A shard number/total in the file name that is absurdly large must be an error (or a plain
/// single-file open), never an allocation of `total` slots.
#[test]
fn huge_shard_total_in_file_name_does_not_panic() {
    let tmp = Tmp::new();
    let bytes = build(&[("split.no", V::U16(0)), ("split.count", V::U16(2))], &[], 32);
    for name in [
        "m-00001-of-18446744073709551615.gguf",
        "m-00001-of-99999999999999.gguf",
        "m-18446744073709551615-of-18446744073709551615.gguf",
    ] {
        let p = tmp.write(name, &bytes);
        let r = std::panic::catch_unwind(|| GgufSet::open(&p));
        assert!(r.is_ok(), "open panicked for {name}");
        assert!(r.unwrap().is_err(), "{name} cannot be a complete set");
    }
}

/// A lone file that claims to be shard 3 (split.no = 3, no split.count) is not a complete set.
#[test]
fn lone_file_with_nonzero_split_no_is_an_error() {
    let b = build(&[("split.no", V::U16(3))], &[t("w", &[4], 0, pattern(1, 16))], 32);
    assert!(matches!(open_bytes(&b), Err(Error::BadSplit { .. })));
}

/// `read_*` with a hand-made `TensorInfo` whose offset is near u64::MAX must return an error.
#[test]
fn forged_tensor_info_offsets_do_not_overflow() {
    let tmp = Tmp::new();
    let p = tmp.write("m.gguf", &build(&[], &[t("w", &[4], 0, pattern(1, 16))], 32));
    let s = GgufSet::open(&p).unwrap();
    let mut forged = s.tensor("w").unwrap().clone();
    forged.offset = u64::MAX - 4;
    let mut buf = [0u8; 16];
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.read_tensor_into(&forged, &mut buf)));
    assert!(matches!(r, Ok(Err(Error::OutOfRange { .. }))), "{:?}", r.map(|x| x.err()));
    let mut forged = s.tensor("w").unwrap().clone();
    forged.len = u64::MAX;
    let mut b1 = [0u8; 1];
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| s.read_range_into(&forged, u64::MAX, &mut b1)));
    assert!(matches!(r, Ok(Err(Error::OutOfRange { .. }))));
    // expert helpers on a forged huge tensor
    let mut forged = s.tensor("w").unwrap().clone();
    forged.dims = vec![1, 1, 4];
    forged.len = u64::MAX - (u64::MAX % 4);
    forged.offset = u64::MAX - 8;
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| forged.expert_file_range(3)));
    assert!(r.is_ok(), "expert_file_range panicked on overflow");
}

/// Offsets above 4 GiB (a 64-bit offset in the table, reads past the 32-bit boundary).
/// `#[ignore]`: writes a ~4 GiB temporary file (run with `--ignored`).
#[test]
#[ignore = "writes a ~4 GiB temporary file"]
fn offsets_above_4_gib_read_correctly() {
    let tmp = Tmp::new();
    let align: u64 = 32;
    let rel_b: u64 = (1u64 << 32) + 64; // 4 GiB + 64, aligned
    let (a_data, b_data) = (pattern(1, 16), pattern(2, 16));
    let mut h = Vec::new();
    h.extend_from_slice(b"GGUF");
    h.extend_from_slice(&3u32.to_le_bytes());
    h.extend_from_slice(&2u64.to_le_bytes());
    h.extend_from_slice(&0u64.to_le_bytes());
    for (name, rel, ty) in [("a", 0u64, 77u32), ("b", rel_b, 0u32)] {
        h.extend_from_slice(&(name.len() as u64).to_le_bytes());
        h.extend_from_slice(name.as_bytes());
        h.extend_from_slice(&1u32.to_le_bytes());
        h.extend_from_slice(&4u64.to_le_bytes());
        h.extend_from_slice(&ty.to_le_bytes()); // a: unknown type 77 (spans the gap), b: F32
        h.extend_from_slice(&rel.to_le_bytes());
    }
    let start = align_up(h.len(), align as usize) as u64;
    h.resize(start as usize, 0);
    let p = tmp.0.join("big.gguf");
    let mut f = std::fs::File::create(&p).unwrap();
    f.write_all(&h).unwrap();
    f.write_all(&a_data).unwrap();
    f.seek(SeekFrom::Start(start + rel_b)).unwrap();
    f.write_all(&b_data).unwrap();
    drop(f);
    let s = GgufSet::open(&p).unwrap();
    let (a, b) = (s.tensor("a").unwrap(), s.tensor("b").unwrap());
    assert_eq!(b.offset, start + rel_b);
    assert!(b.offset > u32::MAX as u64);
    // "a" is of unknown type: its length is the distance to "b" (just over 4 GiB)
    assert_eq!(a.len, rel_b);
    assert_eq!(b.len, 16);
    assert_eq!(s.read_tensor(b).unwrap(), b_data);
    let mut head = [0u8; 16];
    s.read_range_into(a, 0, &mut head).unwrap();
    assert_eq!(head.to_vec(), a_data);
    // a read that straddles nothing but starts above 2^32 inside "a"'s span (zero bytes there)
    let mut mid = [1u8; 8];
    s.read_range_into(a, (1u64 << 32) - 8, &mut mid).unwrap();
    assert_eq!(mid, [0u8; 8]);
}

/// Alignment 1 and 4096: offsets and data start follow `general.alignment`.
#[test]
fn unusual_alignments() {
    for al in [1usize, 2, 4096] {
        let (d1, d2) = (pattern(1, 12), pattern(2, 20));
        let b = build(
            &[("general.alignment", V::U32(al as u32))],
            &[t("x", &[3], 0, d1.clone()), t("y", &[5], 0, d2.clone())],
            al,
        );
        let s = open_bytes(&b).unwrap();
        assert_eq!(s.shards()[0].alignment, al as u64);
        assert_eq!(s.shards()[0].data_start % al as u64, 0);
        assert_eq!(s.read_tensor(s.tensor("x").unwrap()).unwrap(), d1);
        assert_eq!(s.read_tensor(s.tensor("y").unwrap()).unwrap(), d2);
    }
    // negative alignment is corrupt, not a huge number
    let b = build(&[("general.alignment", V::I32(-32))], &[], 32);
    assert!(matches!(open_bytes(&b), Err(Error::Corrupt { .. })));
}

/// Padding after a known-size tensor is accepted below one alignment unit and refused from there on.
#[test]
fn padding_boundary_after_a_known_tensor() {
    // F32 [4] = 16 bytes, alignment 32: next tensor at 32 => 16 bytes of padding (< 32): fine.
    let ok = build(&[], &[t("a", &[4], 0, pattern(1, 16)), t("b", &[4], 0, pattern(2, 16))], 32);
    let s = open_bytes(&ok).unwrap();
    assert_eq!(s.tensor("a").unwrap().len, 16);
    // next tensor at 64 => 48 bytes of slack (>= alignment): the layout is not what the type needs.
    let mut bad = build(&[], &[t("a", &[4], 0, pattern(1, 16)), t("b", &[4], 0, pattern(2, 16))], 32);
    // patch b's offset (the last u64 of the table, which sits just before the aligned data start)
    let a_len = 16usize;
    let _ = a_len;
    let pos = bad.windows(8).position(|w| w == 32u64.to_le_bytes()).unwrap();
    bad[pos..pos + 8].copy_from_slice(&64u64.to_le_bytes());
    bad.resize(bad.len() + 64, 0);
    assert!(matches!(open_bytes(&bad), Err(Error::SizeMismatch { .. })));
}

/// Buffer-size and index errors of the expert reader, and a 3-D tensor with one expert.
#[test]
fn expert_reader_argument_errors() {
    let f = fixture();
    let tmp = Tmp::new();
    let a = tmp.write("e-00001-of-00002.gguf", &f.a);
    tmp.write("e-00002-of-00002.gguf", &f.b);
    let s = GgufSet::open(&a).unwrap();
    let up = s.tensor("blk.0.ffn_up_exps.weight").unwrap();
    let per = up.expert_len().unwrap() as usize;
    let mut wrong = vec![0u8; per - 1];
    assert!(matches!(s.read_expert_into(up, 0, &mut wrong), Err(Error::OutOfRange { .. })));
    let mut ok = vec![0u8; per];
    assert!(matches!(s.read_expert_into(up, 4, &mut ok), Err(Error::ExpertIndex { .. })));
    assert!(matches!(s.read_expert_into(up, u64::MAX, &mut ok), Err(Error::ExpertIndex { .. })));
    s.read_expert_into(up, 3, &mut ok).unwrap();
    assert_eq!(ok, f.up[3 * per..4 * per]);
    let tok = s.tensor("token_embd.weight").unwrap();
    assert!(matches!(tok.expert_range(0), Err(Error::NotExpertTensor { .. })));
}

/// Arrays: a string array whose elements are empty, a zero-length array of every fixed type,
/// and asking `read_array` for a scalar key.
#[test]
fn array_edge_cases() {
    let b = build(
        &[
            ("e.s", V::ArrS(vec![])),
            ("e.f", V::ArrF32(vec![])),
            ("e.b", V::ArrBool(vec![])),
            ("e.empties", V::ArrS(vec![vec![], vec![], vec![]])),
            ("e.scalar", V::U32(1)),
        ],
        &[],
        32,
    );
    let s = open_bytes(&b).unwrap();
    assert!(s.read_array("e.s").unwrap().is_empty());
    assert!(s.read_array("e.f").unwrap().is_empty());
    assert!(s.read_array("e.b").unwrap().is_empty());
    assert_eq!(s.read_string_array("e.empties").unwrap(), vec![String::new(); 3]);
    assert!(matches!(s.read_array("e.scalar"), Err(Error::WrongType { .. })));
    assert!(matches!(s.read_array("nope"), Err(Error::MissingKey(_))));
    assert!(matches!(s.read_string_array("e.f"), Err(Error::WrongType { .. })));
    assert!(matches!(s.read_array("e.f").unwrap(), MetaArray::F32(_)));
}

/// Reads at and beyond the end of the file are errors, a zero-length read at the end is fine.
#[test]
fn read_at_bounds() {
    let b = build(&[], &[t("w", &[4], 0, pattern(1, 16))], 32);
    let len = b.len() as u64;
    let s = open_bytes(&b).unwrap();
    s.read_at(0, len, &mut []).unwrap();
    assert!(matches!(s.read_at(0, len, &mut [0u8; 1]), Err(Error::OutOfRange { .. })));
    assert!(matches!(s.read_at(0, u64::MAX, &mut [0u8; 2]), Err(Error::OutOfRange { .. })));
    assert!(matches!(s.read_at(1, 0, &mut [0u8; 1]), Err(Error::OutOfRange { .. })));
}
