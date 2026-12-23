//! Tests on synthetic GGUF files built by `tests/common` (an independent writer).
//! Expected values come from that builder's own bookkeeping, not from the reader.

mod common;
use common::*;
use ds_gguf::{Error, GgmlType, GgufSet, MetaValue};
use std::sync::Arc;

fn two_shards(tmp: &Tmp) -> (std::path::PathBuf, std::path::PathBuf, Fixture) {
    let f = fixture();
    // different stems like the real DeepSeek set
    let a = tmp.write("syn-Engram-00001-of-00002.gguf", &f.a);
    let b = tmp.write("syn-00002-of-00002.gguf", &f.b);
    (a, b, f)
}

#[test]
fn opens_from_either_shard_or_a_list_in_any_order() {
    let tmp = Tmp::new();
    let (a, b, _f) = two_shards(&tmp);
    let s1 = GgufSet::open(&a).unwrap();
    let s2 = GgufSet::open(&b).unwrap();
    let s3 = GgufSet::open_paths(&[&b, &a]).unwrap();
    for s in [&s1, &s2, &s3] {
        assert_eq!(s.shards().len(), 2);
        assert_eq!(s.tensors().len(), 6);
        assert_eq!(s.shards()[0].split_no, 0);
        assert_eq!(s.shards()[1].split_no, 1);
    }
    assert_eq!(s1.tensors(), s2.tensors());
    assert_eq!(s1.tensors(), s3.tensors());
}

#[test]
fn tensor_table_matches_builder() {
    let tmp = Tmp::new();
    let (a, _b, f) = two_shards(&tmp);
    let s = GgufSet::open(&a).unwrap();
    let sa = &s.shards()[0];
    assert_eq!(sa.alignment, 64);
    assert_eq!(sa.data_start as usize, f.a_data_start);
    assert_eq!(sa.data_start % 64, 0);
    let t0 = s.tensor("token_embd.weight").unwrap();
    assert_eq!((t0.shard, t0.ty, t0.dims.clone(), t0.len, t0.n_elements), (0, GgmlType::F32, vec![4, 3], 48, 12));
    assert_eq!(t0.offset, sa.data_start);
    let t1 = s.tensor("blk.0.ffn_up_exps.weight").unwrap();
    assert_eq!(t1.ty, GgmlType::Q8_0);
    assert_eq!(t1.len, 816);
    assert_eq!(t1.offset, sa.data_start + 64); // 48 bytes padded to 64
    assert_eq!(t1.row_bytes(), Some(68));
    assert_eq!(t1.n_rows(), 12);
    assert_eq!(sa.file_len as usize, f.a.len());
    assert_eq!(t1.offset + t1.len, sa.file_len);

    let sb = &s.shards()[1];
    assert_eq!(sb.alignment, 32);
    let iq = s.tensor("blk.1.ffn_up_exps.weight").unwrap();
    assert_eq!((iq.shard, iq.ty, iq.len), (1, GgmlType::Iq2Xxs, 396));
    assert_eq!(iq.offset, sb.data_start);
    // unknown type: length is the distance to the next tensor, 10 bytes padded to 32
    let w = s.tensor("weird.tensor").unwrap();
    assert_eq!(w.ty, GgmlType::Unknown(77));
    assert_eq!(w.ty.id(), 77);
    assert_eq!(w.len, 32);
    assert_eq!(w.row_bytes(), None);
    let d = s.tensor("blk.0.ffn_down_exps.weight").unwrap();
    assert_eq!(d.ty, GgmlType::Mxfp4);
    assert_eq!(d.len, 68);
    assert_eq!(s.tensor("tail.i64").unwrap().len, 8);
    assert!(s.tensor("nope").is_none());
    assert!(matches!(s.require_tensor("nope"), Err(Error::NoSuchTensor(_))));
}

#[test]
fn metadata_typed_access() {
    let tmp = Tmp::new();
    let (a, _b, _f) = two_shards(&tmp);
    let s = GgufSet::open(&a).unwrap();
    let m = s.metadata();
    assert_eq!(m.get_str("general.architecture").unwrap(), "synth");
    assert_eq!(m.get_u8("synth.u8").unwrap(), 200);
    assert_eq!(m.get_i8("synth.i8").unwrap(), -5);
    assert_eq!(m.get_u16("synth.u16").unwrap(), 65000);
    assert_eq!(m.get_i16("synth.i16").unwrap(), -30000);
    assert_eq!(m.get_u32("synth.u32").unwrap(), 4_000_000_000);
    assert_eq!(m.get_i32("synth.i32").unwrap(), -2_000_000_000);
    assert_eq!(m.get_u64("synth.u64").unwrap(), u64::MAX - 1);
    assert_eq!(m.get_i64("synth.i64").unwrap(), i64::MIN + 1);
    assert_eq!(m.get_f32("synth.f32").unwrap(), 1.5);
    assert_eq!(m.get_f64("synth.f64").unwrap(), -2.25);
    assert!(m.get_bool("synth.bool").unwrap());
    assert_eq!(m.get_str("synth.str").unwrap(), "h\u{e9}llo \u{4e16}\u{754c}");
    // key after the arrays still parsed correctly
    assert_eq!(m.get_u32("synth.after").unwrap(), 7);
    // lenient accessors
    assert_eq!(m.get_uint("split.count").unwrap(), 2); // stored as u16
    assert_eq!(m.get_uint("split.tensors.count").unwrap(), 6); // stored as i32
    assert_eq!(m.get_int("synth.i8").unwrap(), -5);
    assert!(matches!(m.get_uint("synth.i8"), Err(Error::WrongType { .. })));
    assert_eq!(m.get_float("synth.f32").unwrap(), 1.5);
    // errors
    assert!(matches!(m.get_u32("synth.u8"), Err(Error::WrongType { expected: "u32", found: "u8", .. })));
    assert!(matches!(m.get_u32("missing"), Err(Error::MissingKey(_))));
    assert!(matches!(m.get_str("synth.u8"), Err(Error::WrongType { .. })));
    assert!(m.get("synth.arr_u32").is_some());
    assert!(matches!(m.get_array_ref("synth.u8"), Err(Error::WrongType { .. })));
    // file order
    assert_eq!(m.iter().next().unwrap().0, "general.architecture");
    assert_eq!(m.len(), 23);
}

#[test]
fn arrays_are_lazy_and_decode_on_request() {
    let tmp = Tmp::new();
    let (a, _b, _f) = two_shards(&tmp);
    let s = GgufSet::open(&a).unwrap();
    match s.metadata().get("synth.arr_u32").unwrap() {
        MetaValue::Array(r) => {
            assert_eq!(r.len, 4);
            assert_eq!(r.byte_len(), 16);
        }
        _ => panic!("not an array"),
    }
    assert_eq!(s.read_array("synth.arr_u32").unwrap().into_u32().unwrap(), vec![1, 2, 3, 4_000_000_000]);
    assert_eq!(s.read_array("synth.arr_f32").unwrap().into_f32().unwrap(), vec![0.5, -1.0]);
    assert_eq!(s.read_array("synth.arr_bool").unwrap().into_bool().unwrap(), vec![true, false, true]);
    assert!(s.read_array("synth.empty").unwrap().is_empty());
    let toks = s.read_string_array("tokenizer.ggml.tokens").unwrap();
    assert_eq!(toks.len(), 4);
    assert_eq!(toks[0], "<bos>");
    assert_eq!(toks[1], "");
    assert_eq!(toks[2], "\u{4e16}");
    assert_eq!(toks[3], "\u{fffd}\u{fffd}x"); // invalid UTF-8 replaced
    assert!(matches!(s.read_array("synth.arr_u32").unwrap().into_f32(), Err(Error::WrongType { .. })));
    assert!(matches!(s.read_string_array("synth.arr_u32"), Err(Error::WrongType { .. })));
    assert!(matches!(s.read_array("nope"), Err(Error::MissingKey(_))));
}

#[test]
fn reads_return_the_written_bytes() {
    let tmp = Tmp::new();
    let (a, _b, f) = two_shards(&tmp);
    let s = GgufSet::open(&a).unwrap();
    let name_data: Vec<(&str, &Vec<u8>)> = vec![
        ("token_embd.weight", &f.tok),
        ("blk.0.ffn_up_exps.weight", &f.up),
        ("blk.1.ffn_up_exps.weight", &f.iq),
        ("blk.0.ffn_down_exps.weight", &f.down),
        ("tail.i64", &f.tail),
    ];
    for (n, d) in name_data {
        let t = s.tensor(n).unwrap();
        assert_eq!(&s.read_tensor(t).unwrap(), d, "{}", n);
    }
    // unknown type: the first 10 bytes are the payload, the rest padding zeros
    let w = s.tensor("weird.tensor").unwrap();
    let all = s.read_tensor(w).unwrap();
    assert_eq!(&all[..10], &f.weird[..]);
    assert!(all[10..].iter().all(|&b| b == 0));
    // range
    let t = s.tensor("blk.0.ffn_up_exps.weight").unwrap();
    let mut buf = [0u8; 20];
    s.read_range_into(t, 100, &mut buf).unwrap();
    assert_eq!(&buf[..], &f.up[100..120]);
    // errors
    assert!(matches!(s.read_range_into(t, 810, &mut buf), Err(Error::OutOfRange { .. })));
    assert!(matches!(s.read_range_into(t, u64::MAX - 3, &mut buf), Err(Error::OutOfRange { .. })));
    let mut small = [0u8; 4];
    assert!(matches!(s.read_tensor_into(t, &mut small), Err(Error::OutOfRange { .. })));
    assert!(matches!(s.read_at(9, 0, &mut small), Err(Error::OutOfRange { .. })));
    assert!(matches!(s.read_at(0, u64::MAX, &mut small), Err(Error::OutOfRange { .. })));
    let mut empty: [u8; 0] = [];
    s.read_range_into(t, 816, &mut empty).unwrap();
}

#[test]
fn experts_are_addressed_inside_3d_tensors() {
    let tmp = Tmp::new();
    let (a, _b, f) = two_shards(&tmp);
    let s = GgufSet::open(&a).unwrap();
    let t = s.tensor("blk.0.ffn_up_exps.weight").unwrap();
    assert_eq!(t.n_experts(), Some(4));
    assert_eq!(t.expert_len().unwrap(), 204); // 3 rows * 68 B
    for e in 0..4u64 {
        let r = t.expert_range(e).unwrap();
        assert_eq!(r, e * 204..(e + 1) * 204);
        let fr = t.expert_file_range(e).unwrap();
        assert_eq!(fr.start, t.offset + e * 204);
        let mut buf = vec![0u8; 204];
        s.read_expert_into(t, e, &mut buf).unwrap();
        assert_eq!(&buf[..], &f.up[(e * 204) as usize..((e + 1) * 204) as usize]);
    }
    assert!(matches!(t.expert_range(4), Err(Error::ExpertIndex { index: 4, count: 4, .. })));
    let mut wrong = vec![0u8; 10];
    assert!(matches!(s.read_expert_into(t, 0, &mut wrong), Err(Error::OutOfRange { .. })));
    let two_d = s.tensor("token_embd.weight").unwrap();
    assert!(matches!(two_d.expert_range(0), Err(Error::NotExpertTensor { .. })));
    // expert in the second shard (IQ2_XXS 256x2x3: 2 rows * 66 B = 132 B per expert)
    let iq = s.tensor("blk.1.ffn_up_exps.weight").unwrap();
    assert_eq!(iq.expert_len().unwrap(), 132);
    let mut buf = vec![0u8; 132];
    s.read_expert_into(iq, 2, &mut buf).unwrap();
    assert_eq!(&buf[..], &f.iq[264..396]);
    // MXFP4: 2 rows * 17
    let d = s.tensor("blk.0.ffn_down_exps.weight").unwrap();
    assert_eq!(d.expert_len().unwrap(), 34);
}

#[test]
fn find_by_pattern() {
    let tmp = Tmp::new();
    let (a, _b, _f) = two_shards(&tmp);
    let s = GgufSet::open(&a).unwrap();
    let names = |p: &str| s.find(p).iter().map(|t| t.name.clone()).collect::<Vec<_>>();
    assert_eq!(names("blk.#.ffn_up_exps.weight"), vec!["blk.0.ffn_up_exps.weight", "blk.1.ffn_up_exps.weight"]);
    assert_eq!(names("blk.0.*"), vec!["blk.0.ffn_up_exps.weight", "blk.0.ffn_down_exps.weight"]);
    assert_eq!(names("*exps*").len(), 3);
    assert_eq!(names("token_embd.weight"), vec!["token_embd.weight"]);
    assert!(names("nothing*").is_empty());
}

#[test]
fn threads_read_the_same_set_concurrently() {
    let tmp = Tmp::new();
    let (a, _b, f) = two_shards(&tmp);
    let s = Arc::new(GgufSet::open(&a).unwrap());
    let f = Arc::new(f);
    let hs: Vec<_> = (0..8)
        .map(|i| {
            let (s, f) = (s.clone(), f.clone());
            std::thread::spawn(move || {
                for k in 0..300u64 {
                    let e = (i as u64 + k) % 4;
                    let t = s.tensor("blk.0.ffn_up_exps.weight").unwrap();
                    let mut buf = vec![0u8; 204];
                    s.read_expert_into(t, e, &mut buf).unwrap();
                    assert_eq!(&buf[..], &f.up[(e * 204) as usize..((e + 1) * 204) as usize]);
                    let t2 = s.tensor("blk.1.ffn_up_exps.weight").unwrap();
                    let mut b2 = vec![0u8; 132];
                    s.read_expert_into(t2, k % 3, &mut b2).unwrap();
                    let o = ((k % 3) * 132) as usize;
                    assert_eq!(&b2[..], &f.iq[o..o + 132]);
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }
}

#[test]
fn single_unsplit_file() {
    let tmp = Tmp::new();
    let d = pattern(9, 33 * 4);
    let bytes = build(&[("general.architecture", V::S("x"))], &[t("w", &[33], 0, d.clone())], 32);
    let p = tmp.write("plain.gguf", &bytes);
    let s = GgufSet::open(&p).unwrap();
    assert_eq!(s.shards().len(), 1);
    assert_eq!(s.read_tensor(s.tensor("w").unwrap()).unwrap(), d);
    // a file with no tensors
    let p = tmp.write("empty-model.gguf", &build(&[("k", V::U8(1))], &[], 32));
    let s = GgufSet::open(&p).unwrap();
    assert!(s.tensors().is_empty());
}

fn open_bytes(bytes: &[u8]) -> Result<GgufSet, Error> {
    let tmp = Tmp::new();
    let p = tmp.write("m.gguf", bytes);
    GgufSet::open(&p)
}

fn good_single() -> Vec<u8> {
    build(
        &[("general.architecture", V::S("x")), ("a", V::ArrU32(vec![1, 2, 3])), ("t", V::ArrS(vec![b"ab".to_vec()]))],
        &[t("w", &[32], 8, pattern(1, 34)), t("v", &[4], 0, pattern(2, 16))],
        32,
    )
}

#[test]
fn good_single_parses() {
    let s = open_bytes(&good_single()).unwrap();
    assert_eq!(s.tensors().len(), 2);
}

#[test]
fn bad_magic_version_and_empty() {
    let mut b = good_single();
    b[0] = b'X';
    assert!(matches!(open_bytes(&b), Err(Error::BadMagic { .. })));
    let mut b = good_single();
    b[4] = 2;
    assert!(matches!(open_bytes(&b), Err(Error::UnsupportedVersion { version: 2, .. })));
    assert!(matches!(open_bytes(&[]), Err(Error::Truncated { .. })));
    assert!(matches!(open_bytes(b"GG"), Err(Error::Truncated { .. })));
    let tmp = Tmp::new();
    assert!(matches!(GgufSet::open(tmp.path().join("missing.gguf")), Err(Error::Io { .. })));
}

#[test]
fn every_truncation_is_an_error_not_a_panic() {
    let b = good_single();
    for n in 0..b.len() {
        let r = open_bytes(&b[..n]);
        assert!(r.is_err(), "prefix of {} bytes (of {}) was accepted", n, b.len());
    }
}

#[test]
fn absurd_counts_are_errors() {
    // tensor count
    let mut b = good_single();
    b[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(open_bytes(&b), Err(Error::AbsurdCount { what: "tensor count", .. })));
    // kv count
    let mut b = good_single();
    b[16..24].copy_from_slice(&(1u64 << 40).to_le_bytes());
    assert!(matches!(open_bytes(&b), Err(Error::AbsurdCount { what: "metadata count", .. })));
    // key length
    let mut b = good_single();
    b[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(matches!(open_bytes(&b), Err(Error::Truncated { .. }) | Err(Error::AbsurdCount { .. })));
    // array lengths: u32 array with u64::MAX (overflow), 2^61 (too big), string array with 2^60
    for (elem, n) in [(4u32, u64::MAX), (4, 1u64 << 61), (8, 1u64 << 60)] {
        let b = build(&[("a", raw_array(elem, n))], &[], 32);
        assert!(matches!(open_bytes(&b), Err(Error::AbsurdCount { .. }) | Err(Error::Truncated { .. })), "{:?}", open_bytes(&b).err());
    }
    // string value length beyond the file
    let b = build(&[("a", V::Raw(8, u64::MAX.to_le_bytes().to_vec()))], &[], 32);
    assert!(matches!(open_bytes(&b), Err(Error::Truncated { .. })));
}

#[test]
fn structural_damage_is_an_error() {
    // unknown value type
    let b = build(&[("a", V::Raw(99, vec![0; 8]))], &[], 32);
    assert!(matches!(open_bytes(&b), Err(Error::BadValueType { code: 99, .. })));
    // unknown array element type
    let b = build(&[("a", raw_array(77, 0))], &[], 32);
    assert!(matches!(open_bytes(&b), Err(Error::BadValueType { code: 77, .. })));
    // nested array
    let b = build(&[("a", raw_array(9, 0))], &[], 32);
    assert!(matches!(open_bytes(&b), Err(Error::Unsupported { .. })));
    // duplicate key
    let b = build(&[("a", V::U8(1)), ("a", V::U8(2))], &[], 32);
    assert!(matches!(open_bytes(&b), Err(Error::Corrupt { .. })));
    // bad alignment
    let b = build(&[("general.alignment", V::U32(48))], &[], 32);
    assert!(matches!(open_bytes(&b), Err(Error::Corrupt { .. })));
    let b = build(&[("general.alignment", V::U32(0))], &[], 32);
    assert!(matches!(open_bytes(&b), Err(Error::Corrupt { .. })));
    let b = build(&[("general.alignment", V::S("x"))], &[], 32);
    assert!(matches!(open_bytes(&b), Err(Error::Corrupt { .. })));
    // zero dimension
    let b = build(&[], &[t("w", &[0, 4], 0, vec![])], 32);
    assert!(matches!(open_bytes(&b), Err(Error::Corrupt { .. })));
    // too many dims / zero dims
    let b = build(&[], &[t("w", &[1; 9], 0, vec![0; 4])], 32);
    assert!(matches!(open_bytes(&b), Err(Error::Corrupt { .. })));
    let b = build(&[], &[t("w", &[], 0, vec![0; 4])], 32);
    assert!(matches!(open_bytes(&b), Err(Error::Corrupt { .. })));
    // element-count overflow
    let b = build(&[], &[t("w", &[1 << 40, 1 << 40], 0, vec![0; 4])], 32);
    assert!(matches!(open_bytes(&b), Err(Error::Corrupt { .. })));
    // row length not a multiple of the block size
    let b = build(&[], &[t("w", &[33], 8, vec![0; 34])], 32);
    assert!(matches!(open_bytes(&b), Err(Error::Corrupt { .. })));
    // size mismatch: dims promise 64 x 3 Q8_0 (204 B) but 100 B are in the file
    let b = build(&[], &[t("w", &[64, 3], 8, vec![0; 100])], 32);
    assert!(matches!(open_bytes(&b), Err(Error::SizeMismatch { expected: 204, available: 100, .. })));
    // size mismatch in the middle (next tensor starts too early)
    let b = build(&[], &[t("w", &[64, 3], 8, vec![0; 100]), t("v", &[4], 0, vec![0; 16])], 32);
    assert!(matches!(open_bytes(&b), Err(Error::SizeMismatch { .. })));
    // a gap of a whole alignment unit or more after a tensor is also a mismatch
    let b = build(&[], &[t("w", &[4], 0, vec![0; 16]), t("v", &[4], 0, vec![0; 16]), t("pad", &[1], 24, vec![0; 100])], 32);
    assert!(matches!(open_bytes(&b), Err(Error::SizeMismatch { .. })));
    // data truncated: last tensor needs more than the file has
    let mut b = build(&[], &[t("w", &[8], 0, vec![0; 32])], 32);
    b.truncate(b.len() - 8);
    assert!(matches!(open_bytes(&b), Err(Error::SizeMismatch { .. }) | Err(Error::Truncated { .. })));
}

#[test]
fn misaligned_tensor_offset_is_an_error() {
    let mut b = build(&[], &[t("w", &[8], 0, vec![0; 32]), t("v", &[8], 0, vec![0; 32])], 32);
    // second tensor's offset field is the only 8-byte LE value 32 in the header
    let needle = 32u64.to_le_bytes();
    let pos = b.windows(8).position(|w| w == needle).unwrap();
    b[pos..pos + 8].copy_from_slice(&33u64.to_le_bytes());
    assert!(matches!(open_bytes(&b), Err(Error::Corrupt { .. })));
}

fn split_kv(no: u16, count: u16, total: i32) -> Vec<(&'static str, V)> {
    vec![("split.no", V::U16(no)), ("split.count", V::U16(count)), ("split.tensors.count", V::I32(total))]
}

#[test]
fn shard_set_problems() {
    let f = fixture();
    // second shard missing, found by directory scan
    let tmp = Tmp::new();
    let a = tmp.write("syn-00001-of-00002.gguf", &f.a);
    assert!(matches!(GgufSet::open(&a), Err(Error::BadSplit { .. })));
    // one shard of two given explicitly
    assert!(matches!(GgufSet::open_paths(&[&a]), Err(Error::BadSplit { .. })));
    tmp.write("syn-00002-of-00002.gguf", &f.b);
    assert!(GgufSet::open(&a).is_ok());
    // the same shard twice
    assert!(matches!(GgufSet::open_paths(&[&a, &a]), Err(Error::BadSplit { .. })));
    assert!(matches!(GgufSet::open_paths::<&std::path::Path>(&[]), Err(Error::BadSplit { .. })));

    // wrong total tensor count
    let a2 = build(&split_kv(0, 2, 99), &[t("x", &[1], 0, vec![0; 4])], 32);
    let tmp2 = Tmp::new();
    let a2p = tmp2.write("q-00001-of-00002.gguf", &a2);
    tmp2.write("q-00002-of-00002.gguf", &f.b);
    assert!(matches!(GgufSet::open(&a2p), Err(Error::BadSplit { .. })));

    // duplicate tensor name across shards
    let sa = build(&split_kv(0, 2, 2), &[t("dup", &[1], 0, vec![0; 4])], 32);
    let sb = build(&split_kv(1, 2, 2), &[t("dup", &[1], 0, vec![0; 4])], 32);
    let tmp3 = Tmp::new();
    let pa = tmp3.write("d-00001-of-00002.gguf", &sa);
    tmp3.write("d-00002-of-00002.gguf", &sb);
    assert!(matches!(GgufSet::open(&pa), Err(Error::DuplicateTensor { .. })));

    // ambiguous shard number: two candidates, neither with the stem of the given file
    let tmp4 = Tmp::new();
    let p = tmp4.write("x-00001-of-00002.gguf", &sa);
    tmp4.write("y-00002-of-00002.gguf", &sb);
    tmp4.write("z-00002-of-00002.gguf", &sb);
    assert!(matches!(GgufSet::open(&p), Err(Error::BadSplit { .. })));
    // a candidate with the same stem wins; the set then opens and fails only on the duplicate name
    tmp4.write("x-00002-of-00002.gguf", &sb);
    assert!(matches!(GgufSet::open(&p), Err(Error::DuplicateTensor { .. })));

    // split.no out of order / not covering 0..n
    let tmp5 = Tmp::new();
    let s0 = build(&split_kv(0, 2, 2), &[t("a", &[1], 0, vec![0; 4])], 32);
    let s0b = build(&split_kv(0, 2, 2), &[t("b", &[1], 0, vec![0; 4])], 32);
    let p0 = tmp5.write("r-00001-of-00002.gguf", &s0);
    let p1 = tmp5.write("r-00002-of-00002.gguf", &s0b);
    assert!(matches!(GgufSet::open_paths(&[&p0, &p1]), Err(Error::BadSplit { .. })));
}

#[test]
fn byte_flips_in_the_header_never_panic() {
    // every header byte set to 0x00, 0xFF and 0x80 in turn: must return (Ok or Err), no panic, no hang
    let f = fixture();
    let tmp = Tmp::new();
    let mut ok = 0usize;
    let mut err = 0usize;
    for pos in 0..f.a_data_start {
        for v in [0x00u8, 0xFF, 0x80] {
            let mut b = f.a.clone();
            b[pos] = v;
            let p = tmp.write("flip.gguf", &b);
            match GgufSet::open(&p) {
                Ok(_) => ok += 1,
                Err(_) => err += 1,
            }
        }
    }
    assert!(err > 0 && ok + err == f.a_data_start * 3);
}
