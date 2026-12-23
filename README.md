# deepseek-inference-engine

A Rust + CUDA inference engine for DeepSeek V4.1 Flash on two consumer PCs.

**Unofficial. Not affiliated with or endorsed by DeepSeek.** No model weights are included: you bring the GGUF files.

It is one person's engine, built for and measured on one hardware setup. It is not a general runtime: it runs this one model, on NVIDIA
Blackwell cards, on Windows. The crates are named `ds-*` and the program is `dsrs`.

## The idea

The model is too large for one consumer card, so two PCs share it. The first PC computes layers 0-19, the output head and the drafter;
the second computes layers 20-39 on one or two cards. Each routed expert lives in VRAM or in page-locked RAM (the rest is read from the
files), and the ones in use move into VRAM. A small drafter guesses several tokens ahead and the full model checks them in one window.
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
- CUDA 13.5, with `CUDA_PATH` set.
- Rust 1.100 and the Visual Studio C++ build tools.
- Tested: an RTX 5090 with 128 GB of RAM, and an RTX 5080 + RTX 5070 Ti with 64 GB, linked by Thunderbolt or 2.5 GbE.
  Other hardware is untested.
- A folder with the GGUF files of the model: the shards `*-NNNNN-of-MMMMM.gguf`, `*DSpark.gguf` for `--draft`, and `mmproj*.gguf` for
  `--pictures`. Both PCs need the model. Development used a 40-block 1214 `IQ2_XXS` set; other quantisations may not load.

## Build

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

With two cards there, add `--devices 0+1` (each computes half of every layer; `--expert-gb` is then per card).

On the first PC:

```
dsrs serve --listen 127.0.0.1:8095 --gguf models/DeepSeek-V4.1-Flash --remote 192.0.2.2:27850 --key-file link.key ^
     --seats 2 --ctx 1048576 --expert-gb 16 --ram-gb 70 --draft
```

The server has an OpenAI-compatible HTTP API.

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
| `--dense <file>` | the large dense matrices in 4 bits (make the file with `dsrs gpu-generate --make-dense`; give it to both PCs) |
| `--remote-f16` | rows travel between the PCs as fp16 |

## Measured speed

The author's own measurements on the hardware above, both PCs over Thunderbolt, nothing else running. Yours will differ.

Writing, tokens a second, with `--draft`; replies of 200 tokens to six prompts:

| options | prompts | one reply | each of two replies |
|---|---|---|---|
| `--route-sub 0.8 --miss-skip 0.16 --read-sub 0.08 --dense` (these change answers), greedy | Chinese, English and code | 196 | 144 |
| the same with `--draft-temp 0.8`, sampled at temperature 1 | Chinese, English and code | 193 | 139 |
| | Chinese only | 178 | 139 |
| none of them, greedy (an earlier version) | Chinese, English and code | 116 | 74 |

Reading, with the options of the first row, one run each:

| what | seconds |
|---|---|
| 107,000 tokens from nothing, with `--read-bytes` | 15.6 |
| .. without it | 18.9 |
| 1,004,000 tokens from nothing (an earlier version, without it) | 185 |
| behind 107,000 tokens, with `--read-bytes`: 1,000 more, 2,100, 8,000 | 0.71, 0.97, 1.76 |
| the next turn of a conversation of 24,000 tokens after a restart, from the second PC's disk, up to the first token | 0.27 |

With the options of the first row 400 questions of MMLU-Pro came out 85.5 % right (thinking on, one run).

## Known limits

- Windows only. One model.
- **No authentication unless you give `--api-keys FILE`.** (Without keys only requests that name this PC itself are answered; that is not
  authentication.) Bind to `127.0.0.1`. Do not expose it to a network without keys, and put
  nothing on the internet without your own TLS in front: the server speaks plain HTTP.
- The link between the two PCs is authenticated with the key file but **not encrypted**. Use a private cable or network.
- Many tests need a GPU or the model files; they are marked `#[ignore]` or skip, and name the environment variable they need
  (`DSRS_GGUF` is the model folder).

## Licence and credits

Copyright 2026 chien20070125-code. Apache-2.0, see [LICENSE](LICENSE). Parts were ported from MIT-licensed projects (ggml / llama.cpp, Strata, Project Maya). Their copyright
lines are in [NOTICE.md](NOTICE.md) and in the `NOTICE.md` of the crates; read them before you redistribute.

---

# 繁體中文簡介

用 Rust + CUDA 寫的推理引擎，在兩台一般 PC 上跑 DeepSeek V4.1 Flash。**非官方專案，與 DeepSeek 無關。** 不附模型權重，
GGUF 檔要自己準備。

- **做法**：第一台算第 0–19 層、輸出層和草稿模型，第二台用一或兩張卡算第 20–39 層；專家權重放在顯存和鎖頁記憶體，
  用到時搬進顯存；草稿模型先猜幾個字，完整模型一次驗證；對話會保留，接續時不必重讀。
- **需求**：Windows 11、NVIDIA Blackwell 顯示卡（sm_120）、CUDA 13.5、Rust 1.100、Visual Studio C++ 建置工具。只測過
  RTX 5090（128 GB 記憶體）加上 RTX 5080 + 5070 Ti（64 GB），兩台用 Thunderbolt 或 2.5 GbE 相連。
- **建置**：`cargo build --release -p ds-cli`。**執行**：`dsrs make-key`、`dsrs worker`、`dsrs serve`，或用
  `service.example.json` 搭配 `dsrs up` / `dsrs down`，參數見上面的英文說明和程式本身的用法說明。
- **會改變答案的選項**（預設全部不用）：`--route-sub`、`--miss-skip`、`--read-sub`、`--read-bytes`、`--dense`、`--remote-f16`。
- **速度**（作者在上述硬體的實測，電腦上沒有別的工作；六題，每題 200 token）：開啟四個會改變答案的選項時，單一回覆約 196 tok/s，
  兩個同時各約 144；溫度 1 取樣時約 193 和 139（純中文 178 和 139）；都不開（較早的版本）約 116 和 74。
  從頭讀 10.7 萬 token 約 15.6 秒（`--read-bytes`），100 萬 token 約 185 秒（較早的版本）；接在 10.7 萬 token 後面的 1,000 個新 token 約 0.7 秒。
- **限制**：只支援 Windows；沒有給 `--api-keys` 就沒有認證，請只綁 `127.0.0.1`；兩台之間的連線有金鑰驗證但沒有加密。
- **授權**：Apache-2.0；移植自 MIT 專案的部分見各個 `NOTICE.md`。
