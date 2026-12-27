# DeepSeek inference engine for one or two PCs

[繁體中文](README.md)

A Rust + CUDA inference engine for DeepSeek V4.1 Flash on consumer PCs: fastest on two, and it also runs on one.

**Unofficial. Not affiliated with or endorsed by DeepSeek.** No model weights are included: you bring the GGUF files.

It is one person's engine, built around the author's two PCs; other hardware was measured by emulating it there. It is not a general runtime: it runs this one model, on NVIDIA
Blackwell cards, on Windows. The crates are named `ds-*` and the program is `dsrs`.

## The idea

The model is too large for one consumer card, so most of it waits in RAM or on the disk. One PC can run all of it. With two, the first computes layers 0-19,
the output head and the drafter; the second computes layers 20-39 on one or two cards. Routed experts are kept in VRAM or in page-locked RAM (any that fit in neither are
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
- About 260 GB of disk for the model on each PC, and a current NVIDIA driver.
- CUDA 13.5, with `CUDA_PATH` set, to build. A PC that only runs the program needs `cublas64_13.dll` and `cublasLt64_13.dll` beside
  `dsrs.exe`.
- To build only: Rust 1.100 and the Visual Studio C++ build tools.
- The author's hardware: an RTX 5090 with 128 GB of RAM, and an RTX 5080 + RTX 5070 Ti with 64 GB, linked by Thunderbolt or 2.5 GbE;
  both PCs have a Core Ultra 7 270K Plus (24 cores).
  One PC is enough, and less hardware works too: see "On less hardware".
- A folder with the GGUF files of the model: the shards `*-NNNNN-of-MMMMM.gguf`, `*DSpark.gguf` for `--draft`, and `mmproj*.gguf` for
  `--pictures`. With two PCs, both need them. Development used a 40-block 1214 `IQ2_XXS` set; other quantisations may not load, and the `IQ2_XS` set does not (its `Q3_K` and `IQ2_S` tensors are not supported).

## Build

The compiled program is in [Releases](../../releases); with it, install CUDA 13.5 on the first (or only) PC; a second PC
needs only the two DLLs named above, copied from the first.
To build it yourself:

```
cargo build --release -p ds-cli
```

The program is `target/release/dsrs.exe`. The first build compiles the CUDA kernels and takes a while. `DSRS_KERNEL_CACHE=<folder>` keeps
the compiled kernels for other checkouts.

## Run

For the full list of options, run `dsrs worker --help`, `dsrs serve --help`, `dsrs gpu-generate --help` or `dsrs up` (some print an error line
first, then the usage text). `dsrs serve` also takes the engine options listed for `gpu-generate`.

These steps are for two PCs. With one, leave out the key and the second PC, and use the command under "One PC" below.

Run the commands in Command Prompt (`cmd`), in the folder of `dsrs.exe`: PowerShell does not know the `^` at the end of a line.

```
dsrs make-key link.key
```

Do this once, copy the file to both PCs and keep it secret.

On the second PC (use its own address on the link between the two; `0.0.0.0` is refused):

```
dsrs worker --listen 192.0.2.2:27850 --layers 20-39 --devices 0+1 --key-file link.key --gguf models/DeepSeek-V4.1-Flash ^
     --seats 2 --ctx 1048576 --expert-gb 11.8 --ram-gb 48
```

This is for two cards of 16 GB in the second PC: each computes half of every layer, and `--expert-gb` is per card. With one card leave out
`--devices 0+1` and lower `--expert-gb` (see "The author's own settings"). Wait for its line `listening on ..` before you start the first PC.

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
| `--draft-changes <file>` | which experts of the drafter are loaded (`crates/ds-plan/data/drafter-kept.safetensors` leaves out the rarely used ones: 2.7 GB of VRAM for 0.08 points of right first drafts) |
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

The author's own measurements on the hardware above, both PCs over Thunderbolt, version 0.0.4 unless another is named. Yours will differ.

### At real work

What the author uses it for: DeepSeek Harness (an agent that reads and changes files and runs commands), highest thinking level, long conversations of thinking, code and tool calls.

| | both PCs |
|---|---:|
| **writing, average of 811 replies** | **229 tok/s** |
| 150,000 to 300,000 tokens in the conversation | 223 tok/s |
| 300,000 to 600,000 tokens | 233 tok/s |
| two jobs at once, each (test) | about 190 tok/s |
| first token of the next step | about 0.4 s |

The first three rows and the last come from the engine's log of everyday use: two long jobs, 680,000 tokens written, replies that ran beside another one left out. Averages are over all tokens, thinking included; 80 % of the replies lie between 197 and 314 tok/s. The first token is the median of the steps with fewer than 3,000 new tokens, which are 87 % of them.

In a test of 12 jobs (firmware, power electronics, bug hunting, a web page, documents), each done once and checked by a program written beforehand, all 12 were solved: 279 s and 47,500 tokens a job on average, two jobs at once. One job at a time wrote 227 to 241 tok/s.

With other programs on the graphics card (recording the screen, a game) it is slower, about 20 % in one case seen.

### Questions and answers

Writing, tokens a second. Averages of 16 to 24 replies of 300 tokens each (12 behind a long conversation), sampled at temperature 1, with
`--draft --draft-temp 0.8 --route-sub 0.8 --miss-skip 0.16 --read-sub 0.08 --read-bytes --dense` (some of these change answers, see above):

| | Chinese | English | code |
|---|---|---|---|
| a new conversation | 200 tok/s | 202 tok/s | 281 tok/s |
| behind 33,000 tokens | 202 tok/s | 197 tok/s | 266 tok/s |
| behind 220,000 tokens | 165 tok/s | 179 tok/s | 259 tok/s |
| behind 430,000 tokens | 182 tok/s | 193 tok/s | 243 tok/s |
| two new conversations at once, each | 167 tok/s | 158 tok/s | 200 tok/s |

These are the speeds of version 0.0.4 (with `--draft-changes`, see "The author's own settings"). The same questions in a new conversation with 0.0.2: 174, 167 and 216 tok/s. From one question to another the speed varies by 10 to 20 %.

With the two commands under "Run", which use no option that changes answers, version 0.0.4 writes (4 to 8 replies each): Chinese 161 tok/s, English 143 tok/s,
code 173 tok/s.

### Prefill

Reading a prompt, with the options of the writing table, ordinary text that was never read before. Averages of 3 to 5 runs of version 0.0.2 (0.0.4 reads 33,000 tokens at 5,400 tok/s, 217,000 and 426,000 at 6,900 to 7,000):

| new tokens | speed | time |
|---|---|---|
| 1,300, behind a conversation | 1,500 tok/s | 0.8 s |
| 8,600 | 4,000 tok/s | 2.1 s |
| 22,000 | 5,600 tok/s | 4.0 s |
| 110,000 | 6,900 tok/s | 15.8 s |
| 1,004,000 (one run, an earlier version, without `--read-bytes`) | 5,400 tok/s | 185 s |

In everyday use: 10,000 to 40,000 new tokens at about 5,500 tok/s, more than that at about 7,000 tok/s.

After a restart, the next turn of a conversation of 24,000 tokens has its first token after 0.27 s (from the second PC's disk).

With `--route-sub 0.8 --miss-skip 0.16 --read-sub 0.08 --dense`, 400 questions of MMLU-Pro came out 85.5 % right (thinking on, one run, an earlier version). Version 0.0.4 with `--route-sub`, `--miss-skip` and its new kernels against the same without them: no measurable difference in the likelihood of 37,000 tokens of text (-0.002 +- 0.002 nats a token; Chinese, English and code alike).

### On less hardware

Measured with version 0.0.3, so the last column is slower than the table above. Every column was measured. The author owns only the hardware of the last column of the second table; the other set-ups were emulated on it: cards that are not in a set-up were left idle, and the surplus RAM was locked by another program. CPU and disks stayed the same.

**One PC, cards of 16 GB**

|  | 5070 Ti<br>32 GB of RAM | 5070 Ti<br>64 GB of RAM | 5080<br>64 GB of RAM | 5070 Ti + 5080<br>64 GB of RAM |
|---|---:|---:|---:|---:|
| experts in VRAM | 7 GB (5%) | 7 GB (5%) | 7 GB (5%) | 18 GB (14%) |
| experts in RAM | 18 GB (14%) | 48 GB (36%) | 48 GB (36%) | 48 GB (36%) |
| experts only on the disk | 108 GB (82%) | 78 GB (59%) | 78 GB (59%) | 68 GB (52%) |
| writing Chinese | **29 tok/s** (−83%) | **47 tok/s** (−73%) | **47 tok/s** (−73%) | **67 tok/s** (−61%) |
| writing English | **21 tok/s** (−88%) | **36 tok/s** (−79%) | **35 tok/s** (−79%) | **48 tok/s** (−71%) |
| writing code | **21 tok/s** (−90%) | **34 tok/s** (−84%) | **34 tok/s** (−84%) | **40 tok/s** (−82%) |
| prefill<br>of 9,300 tokens | **260 tok/s** (−94%) | **300 tok/s** (−93%) | **290 tok/s** (−94%) | **340 tok/s** (−92%) |
| first token of a short question | 3.4 s | 1.6 s | 1.7 s | 1.5 s |

**With an RTX 5090**

|  | 5090<br>64 GB of RAM | 5090<br>128 GB of RAM | two PCs<br>5090, 64 GB<br>5070 Ti, 64 GB | two PCs<br>5090, 128 GB<br>5080 + 5070 Ti, 64 GB |
|---|---:|---:|---:|---:|
| experts in VRAM | 21 GB (16%) | 21 GB (16%) | 26 GB (20%) | 40 GB (30%) |
| experts in RAM | 48 GB (36%) | 104 GB (79%) | 96 GB (73%) | 111 GB (84%) |
| experts only on the disk | 65 GB (49%) | 9 GB (7%) | 13 GB (10%) | 0 GB |
| writing Chinese | **72 tok/s** (−58%) | **114 tok/s** (−35%) | **121 tok/s** (−31%) | **174 tok/s** |
| writing English | **46 tok/s** (−72%) | **88 tok/s** (−47%) | **113 tok/s** (−32%) | **167 tok/s** |
| writing code | **40 tok/s** (−82%) | **85 tok/s** (−61%) | **145 tok/s** (−33%) | **216 tok/s** |
| prefill<br>of 9,300 tokens | **710 tok/s** (−84%) | **1,900 tok/s** (−58%) | **2,800 tok/s** (−38%) | **4,500 tok/s** |
| first token of a short question | 1.2 s | 0.4 s | 0.3 s | 0.2 s |

- In the four rows of speeds the percentages are the difference from the author's own set-up (the last column of the second table), in the first three rows shares of all experts (132 GB). Every column adds up to more than 132 GB, the last one most of all, because some experts are held both in VRAM and in RAM.
- A new conversation, one user, with `--route-sub 0.8 --miss-skip 0.16 --read-sub 0.08 --read-bytes --dense`; `--draft --draft-temp 0.8` on the set-ups with two PCs only.
- Each speed of writing is the average of 2 to 12 replies of up to 300 tokens (32 to 48 for the author's set-up); from one question to another it varies by 10 to 20%. Prefill was measured once.

What the tables show:

1. **RAM matters most.** Twice the RAM makes writing Chinese some 60% faster: a 5070 Ti goes from 29 to 47 tok/s with 64 GB instead of 32, a 5090 from 72 to 114 with 128 instead of 64, and is about twice as fast in English and code.
2. **Of the card, its memory counts.** A 5070 Ti and a 5080 both have 16 GB, hold the same experts and are equally fast. With 64 GB of RAM a 5090 (32 GB) writes Chinese some 50% faster than either (47 to 72 tok/s), English 30% and code less than 20%.
3. **The CPU and the disk have to be fast, too.** Experts that are not in VRAM, and are not replaced or left out either, are mostly computed by the CPU; those that are only on the disk have to be read first, some 2.6 ms for one. On one PC with 64 GB of RAM some 40% of the time of a reply is the CPU and some 30% is waiting for the disk. Every column was measured with a Core Ultra 7 270K Plus (24 cores) and PCIe 4.0 NVMe disks.
4. **The smaller the card, the more the speed options change the answers, in Chinese most of all.** Compared with the same run without `--route-sub` and `--miss-skip`, the average probability of the right next token in test texts shows no measurable difference on the author's set-up (37,000 tokens); it is 1.6% lower on one RTX 5090 and 3.5% lower on a 16 GB card (5,000 tokens each), where 40% of the experts that the model asks for are replaced or left out. Chinese text alone loses 2.6% and 7.5%, English and code about 1%.
5. **On one PC leave out `--draft`.** Its 7.7 GB of VRAM are worth more as room for experts.

### The author's own settings

| item | in daily use |
|---|---:|
| model | DeepSeek V4.1 Flash 1214, `IQ2_XXS` (2.00 bits a weight, not counting the Engram table) |
| files | 249 GB |
| experts (all 120 tensors) | `IQ1_M` 60 + `IQ2_XXS` 42 + `IQ2_XS` 18 (132 GB) |
| Engram table | `IQ4_NL` (110.6 GB), always on the disk |
| drafter | 8.5 GB (its file) |
| first PC | layers 0-19, experts: 18.5 GB on the RTX 5090, 63 GB in RAM |
| second PC | layers 20-39, experts: 11.8 GB each on the RTX 5080 and the RTX 5070 Ti, 48 GB in RAM |
| conversations | two at once, up to a million tokens each |
| accuracy | 85.5% of 400 questions of MMLU-Pro (one run, before `--read-bytes` existed) |

On the second PC (addresses and paths are examples, everything else is as in daily use):

```
dsrs worker --listen 192.0.2.2:27850 --layers 20-39 --devices 0+1 --key-file link.key --gguf models/DeepSeek-V4.1-Flash ^
     --seats 2 --ctx 1048576 --expert-gb 11.8 --ram-gb 48 --counts deepseek-1214.counts --dense dense4.bin --keep-dir keep
```

On the first PC:

```
dsrs serve --listen 127.0.0.1:8095 --remote 192.0.2.2:27850 --remote-wait 120 --key-file link.key --gguf models/DeepSeek-V4.1-Flash ^
     --seats 2 --ctx 1048576 --expert-gb 18.5 --ram-gb 70 --counts deepseek-1214.counts --draft --draft-changes drafter-kept.safetensors --draft-temp 0.8 --route-sub 0.8 --miss-skip 0.16 ^
     --read-sub 0.08 --read-bytes --read-from 48 --dense dense4.bin --pictures --keep-dir worker --keep-disk-gb 400
```

- `deepseek-1214.counts` is in the downloaded zip, and in the source as `crates/ds-plan/data/deepseek-1214.counts`.
- You make `dense4.bin` yourself (`dsrs gpu-generate --make-dense`, which needs a card with 32 GB of VRAM). Without it leave out `--dense dense4.bin`.
- The column "two PCs: 5090, 64 GB; 5070 Ti, 64 GB" was measured with these changes: `--ram-gb 48 --keep-gb 2` on the first PC; no `--devices 0+1` and `--expert-gb 10.3` on the second; `--seats 1 --ctx 131072` on both, without `--pictures` and `--keep-dir`. Without `dense4.bin` take another 0.4 off `--expert-gb` on both.

### One PC

No second PC and no `link.key`. For an RTX 5090 with 128 GB of RAM:

```
dsrs serve --listen 127.0.0.1:8095 --gguf models/DeepSeek-V4.1-Flash --seats 1 --ctx 131072 --expert-gb 20.3 --ram-gb 104 --keep-gb 2 ^
     --counts deepseek-1214.counts --route-sub 0.8 --miss-skip 0.16 --read-sub 0.08 --read-bytes --read-from 48
```

For other hardware change two numbers of this command:

| hardware | `--expert-gb` | `--ram-gb` |
|---|---:|---:|
| 5070 Ti or 5080, 32 GB of RAM | 6.1 | 18 |
| 5070 Ti or 5080, 64 GB of RAM | 6.1 | 48 |
| 5070 Ti + 5080, 64 GB of RAM (add `--devices 0+1`) | 8.7 | 48 |
| 5090, 64 GB of RAM | 20.3 | 48 |

- `--route-sub`, `--miss-skip`, `--read-sub` and `--read-bytes` change the answers, most of all on a 16 GB card (point 4 of "On less hardware"). Leave them out if you do not want that; writing then runs at a little over 40% of the speed with 64 GB of RAM and at some 55% with 128 GB (measured on an RTX 5090). With 64 GB of RAM or less `--read-sub 0.08` saves hardly any time.
- The speeds in the tables were measured with `--dense dense4.bin` too. If you have that file, add the option and 0.7 to `--expert-gb` (0.4 in the row with two cards).
- For pictures add `--pictures` and take 1.4 off `--expert-gb`; this combination has not been tested.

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
