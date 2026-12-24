# DeepSeek 雙電腦推理引擎

[English](README.en.md)

**用兩台自己的電腦，在家裡跑 DeepSeek V4.1 Flash。**

DeepSeek V4.1 Flash 是可以免費下載的 AI 模型，能聊天、寫程式、看圖片。壓縮過的模型檔還是有 250 GB 左右，而家用顯示卡最多只裝得下 32 GB。這個程式讓兩台電腦分工，一起跑同一個模型。

啟動之後，第一台電腦上就有一個自己的 AI 服務。可以自訂 API 網址的聊天軟體或寫程式工具，把網址指向它就能用。模型完全在你的電腦上計算，這個程式不會把對話傳到外面。

> 這是個人專案，不是 DeepSeek 官方的。這裡只有程式，模型檔要自己下載。

## 怎麼運作

![兩台電腦怎麼分工](docs/how-it-works.svg)

模型像一條有 40 關的生產線，每寫一個字都要走完 40 關。

1. **分兩台做。** 第一台電腦做第 1～20 關，第二台做第 21～40 關，兩台用一條線相連。
2. **常用的放在顯示卡裡。** 每一關有 384 個小單元，叫做「專家」。每寫一個字，每一關只用到其中 6 個。常用的專家放在顯示卡，其他的放在記憶體，要用時搬到顯示卡，或直接用 CPU 算。
3. **先猜，再檢查。** 一個小模型先猜後面幾個字，大模型一次檢查完，猜對的直接採用，猜錯的重寫。這樣比一次寫一個字快，也不會改變回答的品質。
4. **記住讀過的內容。** 同一段對話接著問，只要讀新的部分，不用從頭再讀。

## 有多快

這是在我自己的兩台電腦上量到的速度。token 是模型處理文字的單位，1 個 token 大約是 1.4 個中文字，所以「174 token/秒」大約是每秒寫 240 個中文字。「預填充」是模型在回答之前，先把你給的內容讀完。

| 寫回答（多次的平均） | 中文 | 英文 | 程式碼 |
|---|---|---|---|
| 新的對話 | 174 token/秒 | 167 token/秒 | 216 token/秒 |
| 對話已經有 3 萬 token（大約 4 萬個中文字） | 163 token/秒 | 154 token/秒 | 200 token/秒 |
| 對話已經有 24 萬 token（大約 34 萬個中文字） | 159 token/秒 | 152 token/秒 | 208 token/秒 |
| 對話已經有 46 萬 token（大約 65 萬個中文字） | 164 token/秒 | 153 token/秒 | 199 token/秒 |
| 兩個新的對話同時進行，每個 | 133 token/秒 | 122 token/秒 | 156 token/秒 |

這是本程式 0.0.2 版的速度。從這一版開始，對話變得很長，寫回答也不會慢多少；舊的 0.0.1 版在 30 萬 token 的對話裡，比這一版慢將近兩成。

| 預填充（多次的平均） | 速度 | 需要的時間 |
|---|---|---|
| 1,300 token，接在同一段對話後面 | 約 1,500 token/秒 | 約 0.8 秒 |
| 8,600 token | 約 4,000 token/秒 | 約 2 秒 |
| 2.2 萬 token（大約 3 萬個中文字） | 約 5,600 token/秒 | 約 4 秒 |
| 11 萬 token（大約 15 萬個中文字） | 約 6,900 token/秒 | 約 16 秒 |
| 100 萬 token（大約 140 萬個中文字），只量一次 | 約 5,400 token/秒 | 約 3 分鐘 |

這些數字開了幾個「用一點精確度換速度」的選項，列在後面的「進階選項」。下面的安裝指令沒有開這些選項，寫回答會慢一些：中文 134 token/秒、英文 121 token/秒、程式碼 144 token/秒。

## 需要什麼

我只在這一套硬體上測試過，其他組合不保證能用。

| | 第一台 | 第二台 |
|---|---|---|
| 顯示卡 | RTX 5090（32 GB） | RTX 5080 和 RTX 5070 Ti（各 16 GB） |
| 記憶體 | 128 GB | 64 GB |
| 硬碟空間 | 模型檔約 260 GB | 模型檔約 260 GB |
| 作業系統 | Windows 11 | Windows 11 |

- 顯示卡要是 NVIDIA RTX 50 系列，驅動程式請先更新到最新版。
- 兩台電腦用 Thunderbolt 線或 2.5G 網路相連。上面的速度是用 Thunderbolt 量的。

## 怎麼安裝

指令都在 Windows 的「終端機」裡執行。指令裡的 `192.0.2.2` 是範例，請換成第二台電腦的 IP（在第二台執行 `ipconfig` 就能查到）。

**1. 下載模型檔**

到 [Hugging Face](https://huggingface.co/models) 搜尋 `DeepSeek-V4.1-Flash-1214 GGUF`。我用的是 `IQ2_XXS` 版本，其他版本不一定能載入。需要這三種檔案：

| 檔名 | 用途 |
|---|---|
| `…-00001-of-00007.gguf` 這樣編號的一組檔案 | 主模型，全部都要 |
| `…DSpark.gguf` | 負責「先猜」的小模型 |
| `mmproj….gguf` | 看圖片 |

**2. 下載程式**

到[下載頁](../../releases)下載編譯好的 `dsrs.exe`。第一台電腦還要安裝 [CUDA 13.5](https://developer.nvidia.com/cuda-downloads)。

<details>
<summary>想自己編譯的話</summary>

在第一台電腦再安裝 [Rust 1.100](https://www.rust-lang.org/tools/install) 和 [Visual Studio](https://visualstudio.microsoft.com/downloads/)（安裝時勾選「使用 C++ 的桌面開發」）。

在這一頁上方按綠色的「Code」，選「Download ZIP」，解壓縮後在那個資料夾裡執行：

```
cargo build --release -p ds-cli
```

第一次要等幾分鐘。完成後的程式是 `target\release\dsrs.exe`。

</details>

**3. 兩台電腦各建一個資料夾 `C:\dsrs`**

兩台都放進 `dsrs.exe`，模型檔放在 `C:\dsrs\models\DeepSeek-V4.1-Flash`。

第二台不用安裝 CUDA。到第一台的 CUDA 安裝資料夾，從 `bin\x64` 複製 `cublas64_13.dll` 和 `cublasLt64_13.dll`，放在第二台的 `dsrs.exe` 旁邊。

接下來的指令都在 `C:\dsrs` 裡執行。

**4. 產生連線金鑰**

在第一台執行：

```
.\dsrs.exe make-key link.key
```

把產生的 `link.key` 也複製到第二台的 `C:\dsrs`。兩台電腦靠它確認對方的身分，不要給別人。

**5. 啟動第二台電腦**

```
.\dsrs.exe worker --listen 192.0.2.2:27850 --layers 20-39 --devices 0+1 --key-file link.key --gguf models/DeepSeek-V4.1-Flash --seats 2 --ctx 1048576 --expert-gb 11.8 --ram-gb 48
```

如果說缺少 `VCRUNTIME140.dll`，先安裝微軟的 [Visual C++ 執行元件](https://aka.ms/vs/17/release/vc_redist.x64.exe)。Windows 防火牆詢問時，按「允許」。等視窗出現 `listening on` 那一行，再做下一步。

**6. 啟動第一台電腦**

```
.\dsrs.exe serve --listen 127.0.0.1:8095 --remote 192.0.2.2:27850 --key-file link.key --gguf models/DeepSeek-V4.1-Flash --seats 2 --ctx 1048576 --expert-gb 16 --ram-gb 70 --draft --pictures
```

兩台的視窗都要開著，關掉服務就停了。

**7. 開始用**

在第一台電腦用瀏覽器打開 `http://127.0.0.1:8095/health`，看到 `"status": "ok"` 就成功了。載入大約要半分鐘，這段時間網頁打不開，或顯示 `loading`，都是正常的，等一下再重新整理。

接著在你的軟體裡設定 API 網址，API 金鑰隨便填：

- 使用 OpenAI 格式的軟體，填 `http://127.0.0.1:8095/v1`
- 使用 Claude 格式的軟體，填 `http://127.0.0.1:8095`

指令裡的數字是照我的硬體設的：

| 選項 | 意思 |
|---|---|
| `--expert-gb` | 每張顯示卡用幾 GB 放專家 |
| `--ram-gb` | 用幾 GB 的記憶體放專家 |
| `--seats` | 同時可以有幾個對話 |
| `--ctx` | 一段對話最長可以有多少 token |
| `--devices 0+1` | 第二台用兩張顯示卡一起算，只有一張就拿掉 |

不想每次開兩邊的話，把 `service.example.json` 複製成 `C:\dsrs\service.json`，改好裡面的 IP、帳號和路徑。之後在第一台執行 `.\dsrs.exe up C:\dsrs` 就會一次啟動兩台，執行 `.\dsrs.exe down C:\dsrs` 就會停止。第一台要能用 SSH 連到第二台，而且不用輸入密碼。

## 使用前要知道

- **預設不用 API 金鑰就能連。** 照上面的設定，只有第一台電腦自己連得到。要開放給別台電腦，先用 `--api-keys` 設定 API 金鑰，再把 `--listen` 改成第一台的 IP。不要直接放到網際網路上，因為它沒有 HTTPS。
- **兩台電腦之間的資料沒有加密。** 請用自己的線直接連，或只在自己家裡的網路使用。
- **對話預設不會存到硬碟。** 用 `--keep-dir` 開啟後才會存，存下來的內容沒有加密。
- **只支援這一個模型，也只支援 Windows。**

## 更多細節

<details>
<summary><b>進階選項</b></summary>

不會改變答案的選項：

| 選項 | 作用 |
|---|---|
| `--draft` | 開啟「先猜，再檢查」 |
| `--draft-temp 0.8` | 猜字時也帶一點隨機，猜對的比例比較高 |
| `--pictures` | 開啟看圖片 |
| `--counts 檔案` | 啟動時先把常用的專家放進顯示卡，範例是 `crates/ds-plan/data/deepseek-1214.counts` |
| `--keep-gb` | 用幾 GB 的記憶體保留對話 |
| `--keep-dir 資料夾` | 把對話存到硬碟，重新啟動後可以接著聊 |
| `--api-keys 檔案` | 設定 API 金鑰，一行一個 |

用一點精確度換速度的選項，預設都不開：

| 選項 | 作用 |
|---|---|
| `--route-sub 0.8` | 需要的專家不在顯示卡時，改用已經在顯示卡裡、評分接近的另一個 |
| `--miss-skip 0.16` | 不在顯示卡、影響又很小的專家，直接略過 |
| `--read-sub 0.08` | 預填充時也用上面兩招，但只限一小部分 |
| `--read-bytes` | 預填充時用比較粗的數字計算，大約快 20% |
| `--dense 檔案` | 把幾個很大的矩陣壓成 4 位元。檔案要先自己產生（`dsrs gpu-generate --make-dense`，做法見它的 `--help`），兩台都要放一份，也都要加這個選項 |
| `--remote-f16` | 兩台電腦之間傳的數字，精度減半 |

「有多快」兩張表裡的速度，是開著 `--draft`、`--draft-temp 0.8` 和上面這張表的前五項量的。其中「100 萬 token」是較早的版本，沒有開 `--read-bytes`。

開著 `--route-sub`、`--miss-skip`、`--read-sub` 和 `--dense`，做 400 題 MMLU-Pro（各科選擇題測驗），答對 85.5%。只測過一次，沒有和不開選項時比較。

完整的選項清單在 `dsrs serve --help`、`dsrs worker --help` 和 `dsrs gpu-generate --help`。

</details>

<details>
<summary><b>每個資料夾是做什麼的</b></summary>

程式都在 `crates` 裡：

| 資料夾 | 內容 |
|---|---|
| `ds-cli` | 主程式 `dsrs`，所有指令的入口 |
| `ds-serve` | 網路服務：接收問題、整理對話格式、送出回答 |
| `ds-host` | 安排多個對話的先後順序 |
| `ds-engine` | 模型計算的主要流程 |
| `ds-cuda` | 在顯示卡上執行的計算 |
| `ds-lane` | 用 CPU 計算不在顯示卡裡的專家 |
| `ds-link` | 兩台電腦之間的連線 |
| `ds-store`、`ds-alloc` | 從硬碟讀模型、管理記憶體 |
| `ds-state` | 保存對話，讓接續時不用從頭讀 |
| `ds-spec` | 「先猜，再檢查」的規則 |
| `ds-sample` | 從候選的字裡選出下一個字 |
| `ds-tok` | 把文字切成 token，再轉回文字 |
| `ds-plan` | 決定模型的哪些部分放在哪裡 |
| `ds-gguf`、`ds-quant` | 讀取模型檔 |
| `ds-ref` | 模型的結構，和用來對答案的 CPU 版計算 |
| `ds-vision` | 看圖片的 CPU 版計算，用來對答案 |
| `ds-core` | 各部分共用的資料格式 |
| `ds-sched`、`ds-st` | 目前主程式沒有用到 |

很多測試需要顯示卡或模型檔，沒有的話會自動略過，或標成 `#[ignore]`。

</details>

## 授權

採用 [Apache-2.0](LICENSE) 授權：可以自由使用、修改和散布，但要保留授權和著作權聲明。部分程式改寫自 MIT 授權的專案（ggml / llama.cpp、Strata、Project Maya），清單在 [NOTICE.md](NOTICE.md)。

Copyright 2026 chien20070125-code.
