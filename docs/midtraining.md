# KAI 繁體中文 mid-training 語料

這一階段要讓 Qwen3.5-2B 多接觸自然、連貫的繁體中文。文章可以寫天文、旅行、歷史或日常生活。題材不影響入選資格。第一版只處理中文維基百科，適合練習書面敘述與解說。下一批優先補有授權的生活敘事、訪談和對話體，增加語氣和句型的變化。多輪角色扮演示範留到 SFT，偏好資料與評測題也分開存放。

## wiki-zh-hant-v1 實測

原始 196,610 篇中，15,726 篇在段落篩選後正文不足，另有 390 篇在跨文章去重後不足。保留 180,494 篇。以下 token 數含每篇一個 EOS。

| 用途 | 篇數 | tokens | 每篇 token 數中位數 | 1,024 tokens 完整區塊 |
|---|---:|---:|---:|---:|
| 訓練 | 176,882 | 160,137,485 | 522 | 156,384 |
| 驗證 | 3,612 | 3,126,909 | 515 | 3,053 |

抽查發現〈工作流模式〉的前言和第一項遭篩除，正文從第二項開始。全庫有 4 篇以 2 到 99 的阿拉伯數字、句點或頓號或右括號及空白開頭。這項統計只涵蓋特定編號格式，無法推估所有缺少前文的比例。後續抽查時應連同原段落一起看。

## 資料來源與環境

使用 [BigScience ROOTS 中文維基百科](https://huggingface.co/datasets/bigscience-data/roots_zh-tw_wikipedia) 兩個 Parquet 分片和 [Qwen3.5-2B-Base 的固定 tokenizer.json](https://huggingface.co/Qwen/Qwen3.5-2B-Base/blob/b1485b2fa6dfa1287294f269f5fb618e03d52d7c/tokenizer.json)。分詞檔 SHA-256 與現有正文語料一致，保留原本的 token ID 與 EOS。資料卡列出 CC BY-SA 3.0 和 [BigScience Ethical Charter](https://hf.co/spaces/bigscience/ethical-charter)。保留原始署名與來源，分享前確認適用條件。工具只在本機處理，沒有上傳步驟。

VPS 已備妥輸入檔。新環境可在專案根目錄使用 Python 3.12 以上版本和 Hugging Face CLI，依資料頁面完成存取設定。已在 Python 3.14 測試。

```bash
python3 -m venv .venv
.venv/bin/python3 -m pip install -r training/requirements.txt
.venv/bin/python3 -m unittest tests.test_prepare
hf download bigscience-data/roots_zh-tw_wikipedia --repo-type dataset \
  --revision 04697f12b922c328bc5ffcd88523c48771cd6fe9 \
  --include 'data/*.parquet' --local-dir data/zh-tw/raw/roots-zh-tw-wikipedia
hf download Qwen/Qwen3.5-2B-Base tokenizer.json \
  --revision b1485b2fa6dfa1287294f269f5fb618e03d52d7c \
  --local-dir data/zh-tw/metadata/qwen-base
```

## 執行

```bash
RAYON_NUM_THREADS=2 .venv/bin/python3 -m training.prepare
.venv/bin/python3 -m training.prepare --check --sample 3
.venv/bin/python3 -m training.package
```

第一行核對輸入的 SHA-256，清理、去重、分組、分詞並驗證，全部通過後才建立 `data/zh-tw/prepared/wiki-zh-hant-v1/`。第二行重新驗證，預覽兩組各前三篇。單用 `--sample 3` 可快速預覽。第三行在同一層產生 ZIP 並檢查完整性。工具拒絕覆蓋舊版本。重建時用 `--output data/zh-tw/prepared/新版本名` 指定新目錄，檢查時帶相同參數，打包時將該目錄當作位置參數。

## 篩選規則

1. 首行標題留作索引。正文按原始換行切段，做 NFC 正規化並合併空白。每段至少 45 字元，含句號、問號或驚嘆號，漢字占比至少 65%。
2. 排除明顯標記、網址、可疑聯絡資訊、過密列舉、重複字串及常見簡體字。OpenCC 用來檢查簡體字清單，正文保留原始用字。清單可在 manifest 查看。
3. 比對段落時統一寬度、大小寫，忽略空白和標點。按固定雜湊順序去除重複段落，保留其餘正文。條目需有 Wikidata QID，去重後至少 250 字元。相同 QID 只保留一篇。
4. 依 QID 雜湊預留約 2% 條目做驗證。每篇獨立分詞，逐篇解碼比對正文，末尾追加一個 EOS。驗證時核對所有檔案雜湊、文章歸屬、段落重複、索引、EOS 和總數。

這些門檻針對百科正文，會漏掉短句、外文專名較多的文章，也可能留下翻譯腔或缺乏前文的段落。規則無法保證文句自然、移除所有個資或辨認語意改寫。換成訪談和對話來源時要保留短句及發言順序，另訂切段規則。

## 讀取分詞後的語料

解壓後，`manifest.json` 記錄來源版本、檔案雜湊、統計、軟體版本與清理程式雜湊。`train.parquet` 和 `validation.parquet` 保留 `qid`、標題 `title`、正文 `text`、從 0 開始的來源分片 `shard` 與列號 `row`、token 起點 `offset` 及含 EOS 的長度 `tokens`。

```python
from pathlib import Path
import numpy as np

root = Path(".")  # 改為解壓後含 manifest.json 的目錄
train = np.memmap(root / "train.u32", mode="r", dtype="<u4")
length = 1024
blocks = train[:len(train) // length * length].reshape(-1, length)
first = blocks[0].astype(np.int64)
```

`.u32` 是小端序 uint32 token ID，EOS 為 248044。上述示範只取完整區塊，原檔保留尾段。固定長度切片可能跨文章，EOS 本身不會隔離注意力。驗證另讀 `validation.u32`，只用來監測同來源文本的 loss。聊天、角色一致性與直答能力要等 SFT 後用 [KAI Chat](stages/04-evaluation.zh-TW.md) 驗收。
