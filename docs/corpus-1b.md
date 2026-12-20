# Qwen3.5-2B 的繁中訓練語料（十億正文 tokens）

本頁只描述供 Qwen3.5-2B 使用的文字資料。資料目錄名稱中的 `1b` 指至少 1,000,000,000 個正文 tokens，不表示模型參數量，也不會載入其他尺寸的權重。逐篇分詞、保留最後一篇完整內容，另加 EOS。驗證集獨立存放。這是備料目標，實際訓練步數留到 Kaggle 測到吞吐量後再決定。

## 實際組成

共下載並初篩 39 個分片。分詞到第 24 片時達到目標，最後一片只取足夠的完整文章。以下數字按索引統計，均扣除每篇一個 EOS。

| 來源 | 訓練篇數 | 訓練正文 tokens | 驗證正文 tokens |
|---|---:|---:|---:|
| HPLT 2.0 | 404,575 | 326,607,152 | 3,193,234 |
| FineWeb2 | 440,233 | 279,134,535 | 2,824,375 |
| CulturaX | 366,116 | 229,959,015 | 2,397,088 |
| 中文維基百科 | 176,882 | 159,960,603 | 3,123,297 |
| CC100 | 25,248 | 4,338,745 | 40,046 |
| 合計 | 1,413,054 | 1,000,000,050 | 11,578,040 |

驗證集共 15,942 篇。含 EOS 的實際檔案分別有 1,001,413,104 與 11,593,982 個 ID。來源占比不能推估小說、訪談或對話的比例。

## 在 VPS 預覽正文

在 `/home/ubuntu/kai` 開啟終端機。第一行預覽第 1 片初篩網頁，第二行從成品解碼第 101 至 103 篇，第三行查看驗證集。用 `--chars` 限制每篇顯示字數。預覽只在本機執行。

```bash
.venv/bin/python3 -m training.preview --web 1
.venv/bin/python3 -m training.preview --start 100 --count 3
.venv/bin/python3 -m training.preview --split validation --chars 200
```

## 使用方式

`data/zh-tw/prepared/kai-zh-hant-1b-v1.zip` 是供本機離線移轉的版本。解壓後有五個檔案。

- `manifest.json` 記錄版本、來源、SHA-256、分詞器、各來源 token 數與程式雜湊。
- `train.u32` 與 `validation.u32` 是小端序 uint32，分詞器 SHA-256 與固定的 Qwen3.5-2B-Base `tokenizer.json` 相同。續用時以 manifest 的雜湊為準，不覆寫既有產物的來源紀錄。每篇加一個 EOS 248044，無 padding。兩個集合各自以固定種子打亂整篇文章。
- `train.parquet` 和 `validation.parquet` 是文章索引。用 `offset` 和 `tokens` 從同名 token 檔讀取一篇，長度含 EOS。網頁的 `source` 表示上游語料庫，`shard` 為 agentlans raw 檔名中的編號，`row` 從 0 起算。百科的 `source` 固定為 wiki，分片、列號均從 0 起算。

```python
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

root = Path(".")  # 解壓後的目錄
x = np.memmap(root / "train.u32", mode="r", dtype="<u4")
article = next(pq.ParquetFile(root / "train.parquet").iter_batches(batch_size=1)).to_pylist()[0]
start = article["offset"]
ids = x[start:start + article["tokens"]]
assert ids[-1] == 248044
```

若用固定長度區塊訓練，可能跨文章。EOS 只標示邊界，注意力隔離由訓練端決定。僅供文字持續預訓練，不含系統提示或對話模板。

## 來源和限制

1. [先前清理的中文維基百科](midtraining.md)沿用所有訓練和驗證條目以及原有分組。來源為 Wikipedia contributors via BigScience ROOTS，資料卡列 CC BY-SA 3.0，並有 BigScience Ethical Charter。
2. [agentlans/traditional-chinese](https://huggingface.co/datasets/agentlans/traditional-chinese) 的 raw 組，由 CC100、CulturaX、FineWeb2、HPLT 2.0 組成。保留作者標示的 ODC-BY 與上游名稱。這是資料庫層級的標示，原始網頁權利可能不同。網頁只有文字和來源資料庫名稱，無法逐頁回查 URL 或判定所有原作者的授權。分享資料或發布模型前需評估適用條件。
3. raw 組已經過上游用字篩選。另兩個組態從中衍生，不重複計入。Lai 不依文章主題、國家或地名挑選。清理器根據漢字比例、標點、簡體字清單、連續數字及常見網頁樣板篩選段落，再排除過短、過度重複及疑似促銷頁。未做文體配額，可能含廣告殘留、不完整上下文、錯誤資訊或個人資料。
4. 用 NFKC、小寫化和移除非字母數字後的段落雜湊，對新網頁做跨來源去重。先加入百科兩組段落，避免複製已保留的完整段落。網頁按清理後全文雜湊保留約 1% 驗證。語意改寫、不同斷行及同一作品不同章節仍可能跨集合。此驗證集用於量測語言模型 loss，不代表聊天能力。

## 網頁如何清洗

| 階段 | 本版實作 |
|---|---|
| 下載 | `training/fetch_web.py` 固定 revision，核對每片的 SHA-256。只讀 raw 版本。 |
| 段落 | `training/web_filter/src/main.rs` 以原文換行分段。每段 12 至 36,000 UTF-8 bytes，至少 4 個漢字，漢字占比至少 54%，需有指定標點。排除密集列舉、過多空格、重複 8 次的字元、簡體字清單命中、疑似聯絡方式及網站樣板。保留正文時做 NFC 正規化。 |
| 去重 | 使用原文以外的比較鍵，取正規化內容 SHA-256 的前 128 位。先讀百科兩組段落，再按網頁分片與原始列順序處理。保留文章才登記它的段落。 |
| 整篇 | 原文限 540 至 300,000 UTF-8 bytes。保留的正文至少 540 bytes，且達原文長度四分之一，需有至少兩個句末標點。若重複段落的總長度超過剩餘正文，也排除該頁。 |
| 分詞、複篩 | `training/encode_web.py` 分詞，`training/mix.py` 排除含常見促銷及網站條款片語、疑似電話、或文章中段 24 字元片段出現至少四次的整頁。再切分並統計正文 token。 |

這些是工程上的初始門檻。540 bytes 大致相當於 180 個常見漢字，並非 540 字。正常短回應、含外文或較多數字的原文也可能被誤刪。已發現部分貸款行銷文能通過。因為清理以原始段落為單位，刪除段落有時會影響前後文。不可將此版本視為已標注文體、已完成去識別化或逐篇審核的資料。

## 重建

使用專案根目錄、既有 [wiki-zh-hant-v1](midtraining.md) 和相同 Python 環境。另需 curl、zstd、cmp 和 Rust/Cargo。只下載分片，不會傳送資料或呼叫付費 API。

```bash
.venv/bin/python3 -m training.fetch_web
cargo build --locked --release --manifest-path training/web_filter/Cargo.toml
.venv/bin/python3 -m training.clean_web
RAYON_NUM_THREADS=2 .venv/bin/python3 -m training.mix --zip
```

為節省時間，可在清理開始後另開程序執行 `RAYON_NUM_THREADS=2 .venv/bin/python3 -m training.encode_web --wait`，並以 `training.mix --pipeline --zip` 取代最後一步。分片按完成順序落盤，混合時依編號讀取。若清理已完成而分詞中斷，在原程序結束後用一般模式重跑最後一步即可重用已核驗的分片。更改清理或分詞規則時應換用新的暫存目錄。

```bash
.venv/bin/python3 -m training.mix --check
.venv/bin/python3 -m unittest training.test_mix training.test_prepare
cargo test --locked --release --manifest-path training/web_filter/Cargo.toml
```

驗證會逐篇檢查索引、來源列唯一性和 EOS，並核對檔案雜湊與統計。網頁分詞時抽樣做解碼比對。打包後會測試 ZIP 的 CRC。舊版本與新版本均保留在 Git 忽略的 data/ 目錄。

## 快速品質抽查

在成品目錄建立後，`.venv/bin/python3 -m training.audit --count 3000 --show 3` 只抽讀網頁訓練文章，每類顯示至多三筆。固定亂數種子 7183，依篇等機率抽取，非依 token 加權。省略 `--show` 只印統計，不呼叫 API，也不寫入正文。

對每篇移除空白及標點後，計算 8 字滑動片段的重複比例，即 1 減去不重複片段數除以全部片段數。若指定金融或促銷詞出現至少六次，且平均每百字至少一次，則標記為密集。重複比例達 35%，或詞彙密集且重複比例達 15%，排入優先複核。其他重複比例達 20% 或詞彙密集者排入一般複核。這是定位疑似問題的工具，正當的金融討論、格式化教學、歌詞及反覆句也可能被標記。標記比例不能直接當作垃圾資料比例。


本版在 VPS 抽查 3,000 篇網頁耗時 2.93 秒，一般複核 50 篇、優先複核 1 篇。部分新聞內文穿插貸款關鍵字，另有正常對話因引用前文而被標記。這些標記只供抽查，未改寫成品。
