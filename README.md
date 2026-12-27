# DeepSeek 雙電腦推理引擎

[English](README.en.md)

**用自己的電腦，在家裡跑 DeepSeek V4.1 Flash。兩台分工最快，一台也能跑。**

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

這是在我自己的兩台電腦上量到的速度。token 是模型處理文字的單位，1 個 token 大約是 1.4 個中文字，所以「200 token/秒」大約是每秒寫 280 個中文字。「預填充」是模型在回答之前，先把你給的內容讀完。

| 寫回答（多次的平均） | 中文 | 英文 | 程式碼 |
|---|---|---|---|
| 新的對話 | 200 token/秒 | 202 token/秒 | 281 token/秒 |
| 對話已經有 3 萬 token（大約 5 萬個中文字） | 202 token/秒 | 197 token/秒 | 266 token/秒 |
| 對話已經有 22 萬 token（大約 30 萬個中文字） | 165 token/秒 | 179 token/秒 | 259 token/秒 |
| 對話已經有 43 萬 token（大約 60 萬個中文字） | 182 token/秒 | 193 token/秒 | 243 token/秒 |
| 兩個新的對話同時進行，每個 | 167 token/秒 | 158 token/秒 | 200 token/秒 |

這是本程式 0.0.4 版的速度。用同樣的題目量新的對話，0.0.2 版是中文 174、英文 167、程式碼 216 token/秒，所以這一版寫中文快約 15%、英文快約 21%、程式碼快約 30%。題目不同，速度會差一兩成。

| 預填充（多次的平均） | 速度 | 需要的時間 |
|---|---|---|
| 1,300 token，接在同一段對話後面 | 約 1,500 token/秒 | 約 0.8 秒 |
| 8,600 token | 約 4,000 token/秒 | 約 2 秒 |
| 2.2 萬 token（大約 3 萬個中文字） | 約 5,600 token/秒 | 約 4 秒 |
| 11 萬 token（大約 15 萬個中文字） | 約 6,900 token/秒 | 約 16 秒 |
| 100 萬 token（大約 140 萬個中文字），只量一次 | 約 5,400 token/秒 | 約 3 分鐘 |

預填充是 0.0.2 版量的，0.0.4 版重量了其中幾種長度，差不多。

這些數字開了幾個「用一點精確度換速度」的選項，列在後面的「進階選項」。「怎麼安裝」裡的指令沒有開這些選項，寫回答會慢一些：用 0.0.2 版量，中文 134 token/秒、英文 121 token/秒、程式碼 144 token/秒，0.0.4 版還沒量。

### 換成別的硬體

這兩張表是 0.0.3 版量的，0.0.4 版還沒有每一種都重量，所以最右欄的速度比上面的低。每一欄都實際量過。我手上只有第二張表最右欄的硬體，也就是我現在用的兩台電腦。其他欄是用它模擬的：不用的顯示卡停用，多出來的記憶體先占住，CPU 和硬碟沒有換。

**一台電腦，16 GB 的顯示卡**

| 項目 | 5070 Ti<br>記憶體 32 GB | 5070 Ti<br>記憶體 64 GB | 5080<br>記憶體 64 GB | 5070 Ti ＋ 5080<br>記憶體 64 GB |
|---|---:|---:|---:|---:|
| 專家放在<br>顯示卡 | 7 GB（5%） | 7 GB（5%） | 7 GB（5%） | 18 GB（14%） |
| 專家放在<br>記憶體 | 18 GB（14%） | 48 GB（36%） | 48 GB（36%） | 48 GB（36%） |
| 專家只在<br>硬碟 | 108 GB（82%） | 78 GB（59%） | 78 GB（59%） | 68 GB（52%） |
| 寫中文 | **29 token/秒**（−83%） | **47 token/秒**（−73%） | **47 token/秒**（−73%） | **67 token/秒**（−61%） |
| 寫英文 | **21 token/秒**（−88%） | **36 token/秒**（−79%） | **35 token/秒**（−79%） | **48 token/秒**（−71%） |
| 寫程式碼 | **21 token/秒**（−90%） | **34 token/秒**（−84%） | **34 token/秒**（−84%） | **40 token/秒**（−82%） |
| 預填充<br>9,300&nbsp;token | **260 token/秒**（−94%） | **300 token/秒**（−93%） | **290 token/秒**（−94%） | **340 token/秒**（−92%） |
| 短問題<br>等第一個字 | 3.4 秒 | 1.6 秒 | 1.7 秒 | 1.5 秒 |

**有 RTX 5090**

| 項目 | 5090<br>記憶體 64 GB | 5090<br>記憶體 128 GB | 兩台<br>5090，64 GB<br>5070 Ti，64 GB | 兩台<br>5090，128 GB<br>5080＋5070 Ti，64 GB |
|---|---:|---:|---:|---:|
| 專家放在<br>顯示卡 | 21 GB（16%） | 21 GB（16%） | 26 GB（20%） | 40 GB（30%） |
| 專家放在<br>記憶體 | 48 GB（36%） | 104 GB（79%） | 96 GB（73%） | 111 GB（84%） |
| 專家只在<br>硬碟 | 65 GB（49%） | 9 GB（7%） | 13 GB（10%） | 0 GB |
| 寫中文 | **72 token/秒**（−58%） | **114 token/秒**（−35%） | **121 token/秒**（−31%） | **174 token/秒** |
| 寫英文 | **46 token/秒**（−72%） | **88 token/秒**（−47%） | **113 token/秒**（−32%） | **167 token/秒** |
| 寫程式碼 | **40 token/秒**（−82%） | **85 token/秒**（−61%） | **145 token/秒**（−33%） | **216 token/秒** |
| 預填充<br>9,300&nbsp;token | **710 token/秒**（−84%） | **1,900 token/秒**（−58%） | **2,800 token/秒**（−38%） | **4,500 token/秒** |
| 短問題<br>等第一個字 | 1.2 秒 | 0.4 秒 | 0.3 秒 | 0.2 秒 |

- 速度後面的百分比，是和第二張表最右欄（我現在用的兩台電腦）比。專家那三列的百分比，是占全部專家（132 GB）的多少。每一欄加起來都超過 132 GB，因為有些專家在顯示卡和記憶體各放一份，最右欄最多。
- 量的是新的對話、一個人用，開著後面「進階選項」裡「用一點精確度換速度」的前五項。兩台電腦的欄位還開了 `--draft`，一台的沒開。
- 寫回答的每一格是 2～12 則回答的平均（第二張表最右欄是 32～48 則），每則最多 300 token。題目不同，會差一兩成。預填充每一格只量一次。

從這兩張表看得出來：

1. **記憶體最重要。** 記憶體加倍，寫中文大約快六成：5070 Ti 從 32 GB 加到 64 GB，29 變 47 token/秒；5090 從 64 GB 加到 128 GB，72 變 114 token/秒（5090 的英文和程式碼快一倍左右）。
2. **顯示卡看的是容量。** 5070 Ti 和 5080 都是 16 GB，放得下的專家一樣多，速度也一樣。記憶體同樣是 64 GB 時，換成 32 GB 的 5090，寫中文快大約五成（47 變 72 token/秒），英文快三成，程式碼快不到兩成。
3. **CPU 和硬碟也要夠快。** 不在顯示卡、又不能省掉的專家，大多由 CPU 計算；只在硬碟裡的還要先讀進來，讀一個大約 2.6 毫秒。單機配 64 GB 記憶體時，寫回答的時間大約四成花在 CPU、三成在等硬碟。每一欄用的都是 24 核的 Core Ultra 7 270K Plus，和 PCIe 4.0 的 NVMe 硬碟。
4. **顯示卡越小，加速選項越影響回答，中文最明顯。** 拿幾篇文章，看模型給正確的下一個 token 多高的機率，再和拿掉 `--route-sub`、`--miss-skip` 的結果比。我的兩台電腦量不出差別；單機的 RTX 5090 低 1.6%（中文低 2.6%）；單機 16 GB 的顯示卡低 3.5%（中文低 7.5%），因為要用的專家有四成被換掉或略過。我的兩台電腦量了 3.7 萬 token，另外兩種各 5,000 token。
5. **只有一台電腦時不要開 `--draft`。** 它要占 7.7 GB 的顯示卡記憶體，拿來放專家反而比較快。

## 需要什麼

這是我自己的兩台電腦。比較少的硬體也能跑，速度看上面的「換成別的硬體」；只有一台的話，照第一台準備。

| | 第一台 | 第二台 |
|---|---|---|
| 顯示卡 | RTX 5090（32 GB） | RTX 5080 和 RTX 5070 Ti（各 16 GB） |
| 處理器 | Core Ultra 7 270K Plus（24 核） | Core Ultra 7 270K Plus（24 核） |
| 記憶體 | 128 GB | 64 GB |
| 硬碟空間 | 模型檔約 260 GB | 模型檔約 260 GB |
| 作業系統 | Windows 11 | Windows 11 |

- 顯示卡必須是 NVIDIA RTX 50 系列，驅動程式請先更新到最新版。
- 兩台電腦用 Thunderbolt 線或 2.5 Gbps 網路相連。上面的速度是用 Thunderbolt 量的。

## 怎麼安裝

指令都在 Windows 的「終端機」裡執行。指令裡的 `192.0.2.2` 是範例，請換成第二台電腦的 IP（在第二台執行 `ipconfig` 就能查到）。

**只有一台電腦的話**：第 1～3 步只做第一台的部分，跳過第 4、5 步，第 6 步改用後面「[只有一台電腦](#只有一台電腦)」的指令。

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

視窗要一直開著（兩台就兩個都開），一關掉服務就停了。如果說缺少 `VCRUNTIME140.dll`，做法和第 5 步一樣。

**7. 開始用**

在第一台電腦用瀏覽器打開 `http://127.0.0.1:8095/health`，看到 `"status": "ok"` 就成功了。載入大約要半分鐘，這段時間網頁打不開，或顯示 `loading`，都是正常的，等一下再重新整理。

接著在你的軟體裡設定 API 網址，API 金鑰隨便填：

- 使用 OpenAI 格式的軟體，填 `http://127.0.0.1:8095/v1`
- 使用 Claude 格式的軟體，填 `http://127.0.0.1:8095`

指令裡的數字是照我的硬體設的：

| 選項 | 意思 |
|---|---|
| `--expert-gb` | 每張顯示卡用幾 GB 放專家 |
| `--ram-gb` | 最多用幾 GB 的記憶體放專家 |
| `--seats` | 同時可以有幾個對話 |
| `--ctx` | 一段對話最長可以有多少 token |
| `--devices 0+1` | 第二台用兩張顯示卡一起算。只有一張就拿掉，`--expert-gb` 也要改小，數字看「我自己用的參數」 |

不想每次開兩邊的話，把 `service.example.json` 複製成 `C:\dsrs\service.json`，改好裡面的 IP、帳號和路徑。之後在第一台執行 `.\dsrs.exe up C:\dsrs` 就會一次啟動兩台，執行 `.\dsrs.exe down C:\dsrs` 就會停止。第一台要能用 SSH 連到第二台，而且不用輸入密碼。

## 我自己用的參數

這是我每天在用的設定，也就是「換成別的硬體」第二張表的最右欄。

| 項目 | 我的設定 |
|---|---:|
| 模型 | DeepSeek V4.1 Flash 1214，`IQ2_XXS`（2.00 bpw：不算 Engram 表，平均每個數字 2 位元） |
| 模型檔 | 249 GB |
| 專家構成（全部 120 個張量） | `IQ1_M` 60 個＋`IQ2_XXS` 42 個＋`IQ2_XS` 18 個（132 GB） |
| Engram 表（模型查資料用的大表） | `IQ4_NL`（110.6 GB），一直放在硬碟 |
| 負責「先猜」的小模型 | 8.5 GB（檔案大小） |
| 第一台 | 第 1～20 關，專家在 RTX 5090 放 18.5 GB、在記憶體放 63 GB |
| 第二台 | 第 21～40 關，專家在 RTX 5080 和 RTX 5070 Ti 各放 11.8 GB、在記憶體放 48 GB |
| 對話 | 同時 2 個，每個最長 100 萬 token |
| 精度 | 400 題 MMLU-Pro（各科選擇題測驗）答對 85.5%，只測過一次，當時還沒有 `--read-bytes` |

第二台的指令（IP 和路徑是範例，其他和我用的一樣）：

```
.\dsrs.exe worker --listen 192.0.2.2:27850 --layers 20-39 --devices 0+1 --key-file link.key --gguf models/DeepSeek-V4.1-Flash --seats 2 --ctx 1048576 --expert-gb 11.8 --ram-gb 48 --counts deepseek-1214.counts --dense dense4.bin --keep-dir keep
```

第一台的指令：

```
.\dsrs.exe serve --listen 127.0.0.1:8095 --remote 192.0.2.2:27850 --remote-wait 120 --key-file link.key --gguf models/DeepSeek-V4.1-Flash --seats 2 --ctx 1048576 --expert-gb 18.5 --ram-gb 70 --counts deepseek-1214.counts --draft --draft-changes drafter-kept.safetensors --draft-temp 0.8 --route-sub 0.8 --miss-skip 0.16 --read-sub 0.08 --read-bytes --read-from 48 --dense dense4.bin --pictures --keep-dir worker --keep-disk-gb 400
```

- `deepseek-1214.counts` 和 `drafter-kept.safetensors` 在 `crates/ds-plan/data` 裡，和 `dsrs.exe` 放在同一個資料夾。
- `--draft-changes drafter-kept.safetensors`（0.0.4 版起）：負責「先猜」的小模型有些專家很少用到，不載入它們可以省 2.7 GB 的顯示卡記憶體，所以 `--expert-gb` 能從 16 加到 18.5。猜對的比例只少 0.08 個百分點。
- `dense4.bin` 要自己產生（看後面的「進階選項」）。沒有的話，把 `--dense dense4.bin` 拿掉就好。
- `--read-from 48`：48 token 以上的內容整批預填充。`--remote-wait 120`：啟動時最多等第二台 120 秒。`--keep-disk-gb 400`：存對話最多用 400 GB 硬碟，7 天沒用到的會刪掉。
- 表格裡「兩台：5090，64 GB；5070 Ti，64 GB」那一欄，和上面的指令不同的地方：第一台用 `--ram-gb 48 --keep-gb 2`；第二台拿掉 `--devices 0+1`，改用 `--expert-gb 10.3`；兩台都用 `--seats 1 --ctx 131072`，也沒有開 `--pictures` 和 `--keep-dir`。沒有 `dense4.bin` 的話，兩台的 `--expert-gb` 都再減 0.4。

### 只有一台電腦

不需要第二台和 `link.key`。這是 RTX 5090、記憶體 128 GB 的指令：

```
.\dsrs.exe serve --listen 127.0.0.1:8095 --gguf models/DeepSeek-V4.1-Flash --seats 1 --ctx 131072 --expert-gb 20.3 --ram-gb 104 --keep-gb 2 --counts deepseek-1214.counts --route-sub 0.8 --miss-skip 0.16 --read-sub 0.08 --read-bytes --read-from 48
```

其他硬體改這兩個數字：

| 硬體 | `--expert-gb` | `--ram-gb` |
|---|---:|---:|
| 5070 Ti 或 5080，記憶體 32 GB | 6.1 | 18 |
| 5070 Ti 或 5080，記憶體 64 GB | 6.1 | 48 |
| 5070 Ti ＋ 5080，記憶體 64 GB（再加上 `--devices 0+1`） | 8.7 | 48 |
| 5090，記憶體 64 GB | 20.3 | 48 |

- `--route-sub`、`--miss-skip`、`--read-sub`、`--read-bytes` 是加速選項，會影響回答，16 GB 的顯示卡最明顯（看「換成別的硬體」的第 4 點）。不想要就拿掉，但寫回答會變慢：用 RTX 5090 量，記憶體 64 GB 時速度剩四成多，128 GB 時剩五成多。記憶體 64 GB 以下的話，`--read-sub 0.08` 幾乎不會變快，可以先拿掉它。
- 「換成別的硬體」的速度還開了 `--dense dense4.bin`。有這個檔的話就加上它，`--expert-gb` 加 0.7（兩張顯示卡的那一列加 0.4）。
- 要看圖片的話，加上 `--pictures`，`--expert-gb` 減 1.4。這樣的組合我還沒測過。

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
| `--draft-changes 檔案` | 指定小模型只載入哪些專家，範例是 `crates/ds-plan/data/drafter-kept.safetensors` |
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

「有多快」前兩張表（寫回答、預填充）裡的速度，是開著 `--draft`、`--draft-temp 0.8` 和上面這張表的前五項量的。其中「100 萬 token」是較早的版本，沒有開 `--read-bytes`。

開著 `--route-sub`、`--miss-skip`、`--read-sub` 和 `--dense`，做 400 題 MMLU-Pro（各科選擇題測驗），答對 85.5%。這個分數只用舊版測過一次，沒有和不開選項時比較。0.0.4 版拿 3.7 萬 token 的文章，看模型給正確的下一個 token 多高的機率，開著 `--route-sub`、`--miss-skip` 和新的計算方式，和都不開時量不出差別（中文、英文、程式碼分開看也一樣）。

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
