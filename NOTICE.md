# NOTICE

Copyright 2026 chien20070125-code. Licensed under the Apache License, Version 2.0 (`LICENSE`).

deepseek-inference-engine (crates `ds-*`, program `dsrs`) is a new engine written from scratch. Some tables and rules were ported from
MIT-licensed sources; the table says what and from
where, and some crates have a NOTICE file of their own with the details.

| crate | ported from | detail |
|---|---|---|
| `crates/ds-quant` | ggml / llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors): quantisation tables and block decoders; Strata (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors): layout reading | `crates/ds-quant/NOTICE.md` |
| `crates/ds-tok` | Strata (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors): byte alphabet, pre-tokenizer rules, merge order, special-token rules, as read from its Python reference tokenizer | `crates/ds-tok/NOTICE.md` |
| `crates/ds-cuda` | Project Maya (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya contributors), as ported into Strata `src/dsv41/ds4_kernels.{cuh,cu}`: packed KV row layouts and code conventions | `crates/ds-cuda/kernels/pack.h` |
| `crates/ds-ref` | Strata DSV41 (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors) and Project Maya (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya contributors): the formulas of the CPU reference (`src/ops.rs`, `src/engram.rs`, `src/model.rs`) and the steps of the DSpark drafter (`src/dspark.rs`: `src/dsv41/model/impl_draft.inc`, `impl_attn.inc`, `tools/dsv41/dspark_ref.py`) | `crates/ds-ref/NOTICE.md` |
| `crates/ds-vision`, `crates/ds-cuda` (`kernels/vision.cu`, `src/vision.rs`) | Project Maya (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya contributors), as ported into Strata DSV41 (MIT): the picture encoder | `src/dsv41/ds4_vision.cu`, `ds4_vision.cuh` |
| `crates/ds-ref`, `crates/ds-cuda` (`kernels/read_attn.cu`) | the same source and licences: positions of a picture in the trunk (routing bias, no Engram rows, look-back) | `src/dsv41/model/impl_vision.inc`, `impl_engram.inc`, `ds4_kernels.cu` |
| `crates/ds-lane` | ggml / llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors): Q8_K activation rounding (`quantize_row_q8_K_ref`), block layouts and grids through ds-quant; Project Maya (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya contributors), as ported into Strata: the q8 row scheme and table loads of `src/dsv41/ds4_iq_cpu.cpp`, the job ticket of `src/dsv41/ds4_pool.hpp` | `src/kern.rs`, `src/pool.rs` |
| `crates/ds-spec` | Strata DSV41 (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors), partly ported there from Project Maya (MIT, Copyright (c) 2026 Peasant Smith and the Project Maya contributors): the draft and guess rules and the sampled check | `src/dsv41/ds4_main.cpp`, `ds4_serve.cpp`, `model/impl_guess.inc`, `model/impl_draft.inc`, `vendor/sampler.cu` |
| `crates/ds-st` (`qwen4.rs`) | llama.cpp converter vendored in Strata (`qwen4exp.py`, `qwen.py`; MIT, Copyright (c) 2023-2026 The ggml authors): tensor renaming and merging of Qwen4 | - |
| `crates/ds-link` | nothing ported; written from public specifications (SHA-256, HMAC, SipHash) with their published test vectors | `crates/ds-link/NOTICE.md` |
| `crates/ds-serve` | Strata and Strata DSV41 (MIT, Copyright (c) 2026 Niko1221 and the Strata contributors): API rules, prompt formats, reply parsers, limits, picture rules; behaviour of Pillow (MIT-CMU) and CPython for pictures | `crates/ds-serve/NOTICE.md` |
| `crates/ds-gguf`, `crates/ds-sample`, `crates/ds-cli`, `crates/ds-core`, `crates/ds-store`, `crates/ds-sched`, `crates/ds-plan`, `crates/ds-engine`, `crates/ds-host`, `crates/ds-alloc`, `crates/ds-state` | nothing ported | - |

Test fixtures, kept only as test input: short slices of tensor data from GGUF model files (`ds-quant`), the DeepSeek and Qwen
tokenizer results and the DeepSeek vocabulary (`ds-tok`), and expected results produced with Strata's code, some of its sample
texts among them (`ds-tok`, `ds-serve`).

Crates from crates.io (used as they are, licences as declared by the crates):

| used by | crate | licence |
|---|---|---|
| `crates/ds-cuda` (build script) | `cc`, `find-msvc-tools`, `shlex` | MIT OR Apache-2.0 |
| `crates/ds-serve` (picture decoding) | `image` 0.25 with `png`, `zune-jpeg`, `zune-core`, `image-webp`, `gif`, `miniz_oxide`, `flate2`, `fdeflate`, `crc32fast`, `simd-adler32`, `adler2`, `weezl`, `color_quant`, `bytemuck`, `byteorder-lite`, `bitflags`, `cfg-if`, `num-traits`, `autocfg`, `quick-error` | MIT, Apache-2.0 (each crate offers one of them) |
| | `moxcms`, `pxfm` | BSD-3-Clause OR Apache-2.0 |

## The MIT licence of the ported parts

The parts named above come from projects under the MIT licence; the copyright lines are those given above and in the crates' NOTICE
files. That licence reads:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the
> "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish,
> distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to
> the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
> MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR
> ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH
> THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Material of the models

`crates/ds-tok/fixtures/ds.dstk` (vocabulary), the chat format in `crates/ds-serve/src/template_ds.rs` and most slices of tensor data in
`crates/ds-quant/tests/fixtures` come from the DeepSeek V4.1 Flash model files, or from quantised copies of them: MIT licence, Copyright (c)
2023 DeepSeek; the text of the licence is the one above. A few slices and tokenizer results come from Qwen model files (Apache-2.0, see
`LICENSE`). No model weights are part of this repository beyond these slices of some kilobytes.

## Pillow

`crates/ds-serve/src/picture.rs` reproduces how Pillow scales and reads pictures. Pillow's licence:

> The Python Imaging Library (PIL) is
>
>     Copyright © 1997-2011 by Secret Labs AB
>     Copyright © 1995-2011 by Fredrik Lundh and contributors
>
> Pillow is the friendly PIL fork. It is
>
>     Copyright © 2010 by Jeffrey 'Alex' Clark and contributors
>
> Like PIL, Pillow is licensed under the open source MIT-CMU License:
>
> By obtaining, using, and/or copying this software and/or its associated
> documentation, you agree that you have read, understood, and will comply
> with the following terms and conditions:
>
> Permission to use, copy, modify and distribute this software and its
> documentation for any purpose and without fee is hereby granted,
> provided that the above copyright notice appears in all copies, and that
> both that copyright notice and this permission notice appear in supporting
> documentation, and that the name of Secret Labs AB or the author not be
> used in advertising or publicity pertaining to distribution of the software
> without specific, written prior permission.
>
> SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
> SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
> IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
> INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
> LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
> OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
> PERFORMANCE OF THIS SOFTWARE.

## Unicode data

`crates/ds-tok/src/unicode_tables.rs` holds character classes that were generated from the Unicode Character Database.

> UNICODE LICENSE V3
>
> COPYRIGHT AND PERMISSION NOTICE
>
> Copyright © 1991-2024 Unicode, Inc.
>
> NOTICE TO USER: Carefully read the following legal agreement. BY
> DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
> SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
> TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
> DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.
>
> Permission is hereby granted, free of charge, to any person obtaining a
> copy of data files and any associated documentation (the "Data Files") or
> software and any associated documentation (the "Software") to deal in the
> Data Files or Software without restriction, including without limitation
> the rights to use, copy, modify, merge, publish, distribute, and/or sell
> copies of the Data Files or Software, and to permit persons to whom the
> Data Files or Software are furnished to do so, provided that either (a)
> this copyright and permission notice appear with all copies of the Data
> Files or Software, or (b) this copyright and permission notice appear in
> associated Documentation.
>
> THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
> KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
> MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
> THIRD PARTY RIGHTS.
>
> IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
> BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
> OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
> WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
> ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
> FILES OR SOFTWARE.
>
> Except as contained in this notice, the name of a copyright holder shall
> not be used in advertising or otherwise to promote the sale, use or other
> dealings in these Data Files or Software without prior written
> authorization of the copyright holder.
