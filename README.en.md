# DeepSeek inference engine for two PCs

[繁體中文](README.md)

A Rust + CUDA inference engine for DeepSeek V4.1 Flash on two consumer PCs.

**Unofficial. Not affiliated with or endorsed by DeepSeek.** No model weights are included: you bring the GGUF files.

It is one person's engine, built for and measured on one hardware setup. It is not a general runtime: it runs this one model, on NVIDIA
Blackwell cards, on Windows. The crates are named `ds-*` and the program is `dsrs`.

## The idea

The model is too large for one consumer card, so two PCs share it. The first PC computes layers 0-19, the output head and the drafter;
the second computes layers 20-39 on one or two cards. Routed experts are kept in VRAM or in page-locked RAM (any that fit in neither are
read from the files), and the ones in use move into VRAM. A small drafter guesses several tokens ahead and the full model checks them in one window.
Conversations are kept, so a follow-up request does not read the whole history again.

```mermaid
flowchart LR
  C[client] -->|HTTP| S
  subgraph A["first PC: one card"]
    S[server, scheduler] --> T1["layers 0-19"]
    T1 -.-> X1[("experts in RAM")]
    H["output head, sampling"] --> D["drafter: guesses the next tokens"]
    D --> T1
  end
  subgraph B["second PC: one or two cards"]
    T2["layers 20-39"]
    T2 -.-> X2[("experts in RAM")]
    K[("kept conversations, optional")]
  end
  T1 ==>|"rows of a window"| T2
  T2 ==>|results| H
```

## Needs

- Windows 11.
- NVIDIA Blackwell cards (`sm_120`).
- CUDA 13.5, with `CUDA_PATH` set, to build. A PC that only runs the program needs `cublas64_13.dll` and `cublasLt64_13.dll` beside
  `dsrs.exe`.
- Rust 1.100 and the Visual Studio C++ build tools.
- Tested: an RTX 5090 with 128 GB of RAM, and an RTX 5080 + RTX 5070 Ti with 64 GB, linked by Thunderbolt or 2.5 GbE.
  Other hardware is untested.
- A folder with the GGUF files of the model: the shards `*-NNNNN-of-MMMMM.gguf`, `*DSpark.gguf` for `--draft`, and `mmproj*.gguf` for
  `--pictures`. Both PCs need the model. Development used a 40-block 1214 `IQ2_XXS` set; other quantisations may not load.

## Build

The compiled program is in [Releases](../../releases); with it, CUDA 13.5 is needed on one PC only, for the two DLLs named above.
To build it yourself:

```
cargo build --release -p ds-cli
```

The program is `target/release/dsrs.exe`. The first build compiles the CUDA kernels and takes a while. `DSRS_KERNEL_CACHE=<folder>` keeps
the compiled kernels for other checkouts.

## Run

For the full list of options, run `dsrs worker --help`, `dsrs serve --help`, `dsrs gpu-generate --help` or `dsrs up` (some print an error line
first, then the usage text). `dsrs serve` also takes the engine options listed for `gpu-generate`.

```
dsrs make-key link.key        # once; copy the file to both PCs and keep it secret
```

On the second PC (use its own address on the link between the two; `0.0.0.0` is refused):

```
dsrs worker --listen 192.0.2.2:27850 --layers 20-39 --key-file link.key --gguf models/DeepSeek-V4.1-Flash ^
     --seats 2 --ctx 1048576 --expert-gb 11.8 --ram-gb 48
```

Wait for its line `listening on ..` before you start the first PC. With two cards there, add `--devices 0+1` (each computes half of every layer; `--expert-gb` is then per card).

On the first PC:

```
dsrs serve --listen 127.0.0.1:8095 --gguf models/DeepSeek-V4.1-Flash --remote 192.0.2.2:27850 --key-file link.key ^
     --seats 2 --ctx 1048576 --expert-gb 16 --ram-gb 70 --draft --pictures
```

The server speaks two API formats: OpenAI at `http://127.0.0.1:8095/v1`, Claude at `http://127.0.0.1:8095`.

To run both as one service, copy `service.example.json` into a folder as `service.json`, edit the addresses and paths (the second PC is
reached over SSH), then `dsrs up <folder>` and `dsrs down <folder>`.

## Main options

These do **not** change what is being computed (beyond floating-point rounding), only speed or capacity:

| option | what it does |
|---|---|
| `--expert-gb`, `--ram-gb` | VRAM and host memory for experts |
| `--counts <file>` | which experts start in VRAM (`crates/ds-plan/data/deepseek-1214.counts` is an example) |
| `--draft` | speculative windows; the full model checks every token |
| `--draft-temp f` | for sampled replies the drafts are drawn too, at f times the temperature of the request: more of them are right, and the distribution of the text stays the same |
| `--seats`, `--ctx` | conversations at once, and the longest one |
| `--keep-gb`, `--keep-dir` | kept conversations in memory, and on disk (**their text is then on the disk, not encrypted**); `--keep-dir worker` keeps them on the second PC, in the folder that `dsrs worker --keep-dir` names |

These **change the answers**. All are off unless you give them:

| option | what it does |
|---|---|
| `--route-sub r` | an expert that is not in VRAM gives way to a similar one that is |
| `--miss-skip s` | an expert outside VRAM with a small weight share is left out |
| `--read-sub s` | the same for a prompt that is read in bulk |
| `--read-bytes` | the experts of a prompt that is read in bulk take its rows in 8 bits, as the CPU kernels do, on the tensor cores: some 20 % faster, no difference in the likelihood of 25,000 tokens of text |
| `--dense <file>` | the large dense matrices in 4 bits (make the file with `dsrs gpu-generate --make-dense`, see its `--help`; both PCs need it and the option) |
| `--remote-f16` | rows travel between the PCs as fp16 |

## Measured speed

The author's own measurements on the hardware above, both PCs over Thunderbolt, nothing else running. Yours will differ.

Writing, tokens a second. Averages of 32 to 48 replies of 300 tokens each (8 to 12 behind a long conversation), sampled at temperature 1, with
`--draft --draft-temp 0.8 --route-sub 0.8 --miss-skip 0.16 --read-sub 0.08 --read-bytes --dense` (some of these change answers, see above):

| | Chinese | English | code |
|---|---|---|---|
| a new conversation | 174 tok/s | 167 tok/s | 216 tok/s |
| behind 30,000 tokens | 163 tok/s | 154 tok/s | 200 tok/s |
| behind 240,000 tokens | 159 tok/s | 152 tok/s | 208 tok/s |
| behind 460,000 tokens | 164 tok/s | 153 tok/s | 199 tok/s |
| two new conversations at once, each | 133 tok/s | 122 tok/s | 156 tok/s |

These are the speeds of version 0.0.2. Since that version a long conversation costs little speed; 0.0.1 is almost 20 % slower behind 300,000 tokens.

With the commands of this page, which use no option that changes answers, it writes (4 to 8 replies each): Chinese 134 tok/s, English 121 tok/s,
code 144 tok/s; for each of two at once 111, 89 and 107 tok/s.

Reading a prompt (prefill), with the options of the writing table, ordinary text that was never read before. Averages of 3 to 5 runs:

| new tokens | speed | time |
|---|---|---|
| 1,300, behind a conversation | 1,500 tok/s | 0.8 s |
| 8,600 | 4,000 tok/s | 2.1 s |
| 22,000 | 5,600 tok/s | 4.0 s |
| 110,000 | 6,900 tok/s | 15.8 s |
| 1,004,000 (one run, an earlier version, without `--read-bytes`) | 5,400 tok/s | 185 s |

After a restart, the next turn of a conversation of 24,000 tokens has its first token after 0.27 s (from the second PC's disk).

With `--route-sub 0.8 --miss-skip 0.16 --read-sub 0.08 --dense`, 400 questions of MMLU-Pro came out 85.5 % right (thinking on, one run).

## Known limits

- Windows only. One model.
- **No authentication unless you give `--api-keys FILE`.** (Without keys only requests that name this PC itself are answered; that is not
  authentication.) Bind to `127.0.0.1`. For other PCs give `--api-keys` first and then the PC's own address to `--listen`, and put
  nothing on the internet without your own TLS in front: the server speaks plain HTTP.
- The link between the two PCs is authenticated with the key file but **not encrypted**. Use a private cable or network.
- Many tests need a GPU or the model files; they are marked `#[ignore]` or skip, and name the environment variable they need
  (`DSRS_GGUF` is the model folder).

## Licence and credits

Copyright 2026 chien20070125-code. Apache-2.0, see [LICENSE](LICENSE). Parts were ported from MIT-licensed projects (ggml / llama.cpp, Strata, Project Maya). Their copyright
lines are in [NOTICE.md](NOTICE.md) and in the `NOTICE.md` of the crates; read them before you redistribute.
