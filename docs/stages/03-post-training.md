# 03　從 SFT 錯例選擇蒸餾、偏好學習或 RL

[路線圖](../../ROADMAP.md) · [02 SFT](02-sft.md) · [04 評估](04-evaluation.zh-TW.md)

**已整合：SFT 對照及精確答案 RLVR（RLOO）。** 先用可重載的 2B 全量 SFT checkpoint 作為起點。每次開實驗都保留「相同算力繼續 SFT」這條對照。模型已達標就停，不為了跑完演算法清單再消耗 Kaggle 配額。

## Start post-training

主線請參考 [03 RL](../training-stages.zh-TW.md#rl)：用 `training.prepare_stage rl` 清洗 `prompt/answer`，再用 `training.rl --init-full runs/sft` 做串行同策略取樣，Kaggle 可指定 `--stage rl --from-kernel OWNER/lai-sft`。**這條路不需合併底模**，使用 Dense checkpoint；LoopRes 尚未接 RL。交付的仍是一份全量 checkpoint。`training.train --stage qat` 也可跳過 RL，直接接 SFT。

下方是另外的 **adapter 研究對照**（02 需先選 `--method rslora`）：A0/A1、B0、C1 可用 SFT 比較，SDFT、DPO、GRPO 和 SDPO 需另接外部 trainer。不要用 `--resume` 讓新資料延續舊 optimizer。若選擇這些外部方法，可先將 02 產物匯出成共同起點，保留原有 `run.json`、`summary.json`、`checkpoint.pt` 和 `adapter/`。

### 先固定 02 的權重

此合併範例只接受 **dense LoRA**。Loop／MoE 需要架構描述和相應模型重建，不能先合併成原版 dense，不然會失去架構變更。研究模型走 [獨立重載和評估](../training-stages.zh-TW.md#loop)。從 repo 根目錄、已裝 [SFT 套件](../kaggle-sft.md#gpu-smoke) 的環境執行。下面範例在 CPU 合併選定 run，讀取其 `run.json` 中的底模與 revision，不透過 `adapter_config.json` 猜模型；FP32 2B 底模權重本身約 7 GiB，需留足額外 RAM 和磁碟空間。離線 weight snapshot 必須仍在原路徑，或在同一環境以等同快照重建。檢查固定提示的下一 token logits 通過才寫新目錄；正式比較仍需做 [04](04-evaluation.zh-TW.md)。

```bash
set -e
python - /kaggle/working/lai-sft-v2 /kaggle/working/lai-stage03-start <<'PY'
import json
from pathlib import Path
import sys

import torch
from peft import PeftModel
from training import qwen
from training.architecture_config import read_architecture
from training.prepare_sft import file_hash

run, out = map(Path, sys.argv[1:])
if read_architecture(run / "adapter")["architecture"] != "dense":
    raise ValueError("Only dense LoRA can be merged with this script; keep the research architecture metadata")
if out.exists():
    raise FileExistsError(f"Use a new output directory: {out}")
sig = json.loads((run / "run.json").read_text(encoding="utf-8"))["signature"]
for filename, expected in sig.get("snapshots", {}).items():
    if file_hash(Path(sig["model"]) / filename) != expected:
        raise ValueError(f"Local base snapshot changed: {filename}")
base = qwen.load_model(sig["model"], sig["revision"], dtype=torch.float32)
tok = qwen.load_tokenizer(run / "adapter")
model = PeftModel.from_pretrained(base, str(run / "adapter"), is_trainable=False).eval()
prompt = qwen.render_prompt(tok, [{"role": "user", "content": "請用一句話問候。"}])
inputs = tok(prompt, add_special_tokens=False, return_tensors="pt")
with torch.no_grad():
    before = model(**inputs, logits_to_keep=1, use_cache=False).logits.clone()
    merged = model.merge_and_unload(safe_merge=True).eval()
    after = merged(**inputs, logits_to_keep=1, use_cache=False).logits
    torch.testing.assert_close(after, before, rtol=2e-3, atol=2e-3)
merged.save_pretrained(out)
tok.save_pretrained(out)
PY
```

### 跑低成本的 SFT 對照

先把人工審核的錯例、更好的偏好回覆（`chosen`）或判定器通過的樣本轉為 [SFT 對話格式](../sft-data-eval.md)。三組各用自己的資料目錄和 run。以下以 A1 錯例對照為例；來源聲明須符合實際權利，不要把評估題回流進訓練。先跑一個新更新步，確認起始權重、資料與輸出後才跑正式對照。

```bash
set -e
data=/kaggle/working/lai-stage03-a1-data
model=/kaggle/working/lai-stage03-start
run=/kaggle/working/lai-stage03-a1-smoke
python3 -m training.prepare_sft --input /kaggle/working/a1-reviewed.jsonl \
  --license '自有或可供微調使用的資料；換成實際授權紀錄' \
  --reviewed --output "$data"
python3 -m training.train --method rslora --model "$model" --train "$data/train.jsonl" \
  --validation "$data/validation.jsonl" --output "$run" --device cuda \
  --max-steps 1 --gradient-accumulation 1
python3 -m evaluation.sft --model "$model" --adapter "$run/adapter" \
  --device cuda --output /kaggle/working/lai-stage03-a1-check
```

此處評估的 `base` 是合併過的 **02 SFT**，不是原版官方 2B。正式實驗另留原版 2B 的 00 紀錄與 02 評估；不同分支用相同資料比例、解碼、評估題及實測時間預算比較。

### 進階入口（上游 TRL，尚未整合）

上游連結是實作入口，不是 Lai 的一鍵命令。需另建與 [SFT](02-sft.md) 隔離的環境、固定 TRL 版本和實驗依賴，先在 GPU 以小資料驗證載入、模板、梯度與存檔。絕不把 02 的 `checkpoint.pt` 當下列 trainer 的 checkpoint，也不把乾跑或 API 可匯入當作已完成訓練。

| 方法 | 上游入口 | 送入前需準備 |
|---|---|---|
| SDFT | [實驗範例與 `SDFTTrainer`](https://huggingface.co/docs/trl/sdft_trainer) | 同一 tokenizer、本機合併的 02 權重、`prompt` 與僅教師可見的 `privileged_context`。 |
| DPO | [`DPOTrainer`](https://huggingface.co/docs/trl/dpo_trainer)；相容版可用 `trl dpo --help` 看參數 | `prompt`、`chosen`、`rejected`，固定與策略相同的 02 起點作參考。 |
| RLVR | [`GRPOTrainer`](https://huggingface.co/docs/trl/grpo_trainer) | 02 起點、`prompt` 與真值，接經 C0 測試的獨立判定函式作 `reward_funcs`；先不啟用獨立 rollout 伺服器。 |
| SDPO | [實驗性 `SDPOTrainer`](https://huggingface.co/docs/trl/sdpo_trainer) | `prompt`、通過獨立判定的回饋；依固定版 API 提供教師的 `privileged_context`，並確認學生輸入不含回饋。 |

## 3.0　先決定哪種監督訊號值得花算力

| 在開發集觀察到的錯誤 | 需要的資料 | 首選對照 |
|---|---|---|
| 單輪正常，追問後沿用舊設定、使用者改口後仍重複錯答 | 同一訓練情境的學生歷史及經審查的更正 | 先做錯例 SFT。若看到正確示範能糾正錯誤，再比較 SDFT。 |
| 內容正確，但太像翻譯、套模板、可正常回答卻迴避 | 相同 prompt 下、長度與事實品質可比的人工偏好對 | 以偏好對中的好答案繼續 SFT，對照 DPO。 |
| 日期、更名、欄位值、數量或約束有客觀真值 | 可獨立重算的答案、明確判定器 | 先做拒絕取樣後的 SFT；通過率仍低且同題多次採樣有分歧，再做 RLVR。 |
| 除了對錯，判定器還能指出錯在哪個步驟 | 可驗證的文字回饋，例如「仍用了已撤銷的代號」 | 以 SDPO 比較只用分數的 RLVR。 |

評估題只拿來歸類失敗原因。新題從獨立訓練家族產生，不把開發題、封存題或其改寫反送給教師。每批記錄來源、權利、版本、成本與審查者。先做 32 個獨立訓練情境的可行性試驗，再擴至約 300 個。這些是預算規劃，並非樣本充分性的保證。

## 3.1　A：直接補錯例與 on-policy 蒸餾

**假設**：對話中學生接到的是自己先前的回答，不是每輪都正確的歷史。如果教師看到示範能在學生實際走過的前綴上給出更好的下一個 token，可能比只模仿理想答案更能改善後續回合。

1. 從訓練集抽 32 個情境，各跑「只看問題」「加正確示範」「加無關示範」，固定解碼和長度。人工比較真實需求、跨輪一致性和是否照抄。若正確示範不能穩定優於另兩組，先回頭改示範，不跑自蒸餾。
2. 下輪保留三組等預算候選：A0 隨機補同類 SFT，A1 只補模型曾出錯的**新**情境，A2 用 A1 同一批情境做 [SDFT](https://arxiv.org/abs/2601.19897)。資料欄位分開保存 `prompt`、僅教師可見的 `privileged_context`、`family_id`。學生從原 prompt 生成，其輸出前綴同時提供給教師與學生評分；教師看得到示範，學生在訓練輸入與推論時都看不到。
3. 先在短回答驗證完整分布，再比較 top-k 近似；只對**同一段生成 token** 計算蒸餾損失。兩邊因示範造成的 prompt 長度不同，要分別偏移、對齊並遮罩 padding。相同輸入與相同權重時 KL 應接近 0；確認教師無梯度，打亂示範後有可解釋變化。僅有教師文字答案不能宣稱做了完整 logits 蒸餾。
4. 按 [TRL SDFT 實驗性 API](https://huggingface.co/docs/trl/sdft_trainer) 另建鎖版環境。若要以 SFT 後的模型為固定教師，不能直接停用唯一的 SFT adapter，否則會退回原版 2B。可先離線合併 SFT 權重並驗證 logits，再新增獨立的蒸餾 adapter；或在不改底模的前提下使用兩份獨立 adapter，明確驗證教師版本。記錄每次更新的生成 tokens、評分 tokens、尖峰記憶體與耗時。

**停止條件**：若 A2 只在教師帶示範時有進步、學生正常推論沒改善，或同預算 A1 更好，保留 A1。示範抄襲、跨輪退步或計算成本超出預算都不進下一輪。

## 3.2　B：偏好學習只用於可靠的偏好對

- 以同一 prompt 生成兩個以上候選，打亂呈現順序，獨立標記正確性、用語、是否處理要求、是否捏造。兩者皆錯、歧見未解或只有長短差異者不進訓練。保留 `prompt/chosen/rejected/family_id/reason`，按家族隔離。對正常可答的敏感議題，偏好具體且可核對的回答；回答較長、較武斷或沒有拒答字眼都不構成勝出理由。
- 對照 B0 僅以 chosen 續跑 SFT，B1 [DPO](https://arxiv.org/abs/2305.18290)。兩者使用同一份 SFT 起點和資料，DPO 參考模型固定為該起點。可先快取凍結參考模型對兩個回答的 log-prob，讓 GPU 不必同時放兩份 2B。快取鍵包含權重、模板、截斷設定、完整對話與回答；任一變動即重算。
- 先驗證 chosen/rejected 對調後偏好差值變號，相同回答不應產生偏好梯度。再看[同題盲評](04-evaluation.zh-TW.md)和長度分層勝率。只改善訓練對的 margin 而未提高獨立題品質時，檢查標註偏差，不繼續放大偏好權重。參見 [TRL DPO](https://huggingface.co/docs/trl/dpo_trainer)。

## 3.3　C：可驗證獎勵與 RLVR

先從「代號更新後只回傳指定 JSON」試起。例如事件為「原代號甲、改為乙、取消變更」，答案為 `{"代號":"甲"}`。產題器保存事件序列，**另一個實作**重算生效狀態。測試要涵蓋重複鍵、多餘欄位、錯誤格式、舊代號、無依據的新值與額外解釋文字。判定器不可執行模型生成的程式。開放式敘事與價值判斷不交給這個 reward。

| 階段 | 執行規格 | 驗收 |
|---|---|---|
| C0 判定器 | 先用正例、刻意加入的反例與手工邊界案例測試。嚴格解析唯一 JSON 物件、欄位集合、型別與真值；全部正確才得 1，否則為 0。另記錄格式錯與內容錯。 | 在已知反例上不給錯分；抽樣對照人工標註。任何可穩定騙分的錯解都先修判定器。 |
| C1 採樣 | 每題先產生 4 個回答，每個最多 96 個新 tokens；32 題最多 12,288 個生成 tokens，尚未計 prompt、評分及反向傳播。記錄各組全對、全錯、混合的比例。 | 全錯佔多數先降低難度或補例；全對則換更有挑戰的訓練題。先以合格樣本做 rejection-sampling SFT 對照。 |
| C2 更新 | 起點為 SFT checkpoint；每組共享 prompt，保留 rollout 的舊策略 log-prob、版本與長度。先比較 [Dr. GRPO](https://arxiv.org/abs/2503.20783) 的固定長度分母和不除組內標準差，再視需要比較 [DAPO](https://arxiv.org/abs/2503.14476) 的 token 正規化。 | 全同分的一組沒有相對優勢，記錄而不假造更新；另報告群組篩選浪費的 tokens。追蹤 entropy、KL、clip 比例、平均回答長度、截斷率及有效樣本數。 |
| C3 文字回饋 | 若能指出「使用過期值」等明確錯因，以 [SDPO](https://arxiv.org/abs/2601.20802) 比較只給 0/1 的 C2。用學生同一次 rollout 的前綴，回饋只給教師，禁用封存答案或評估資料。 | 比較相同生成 token 與相同總時間下的準確率；無回饋正常推論也必須提升。 |

TRL 的 `loss_type="dr_grpo"` 和 `scale_rewards=False` 是兩個不同選項，應分開消融；改成 `loss_type="dapo"` 也不代表重現整套 DAPO。先確認實際版本及 [GRPO](https://huggingface.co/docs/trl/grpo_trainer)、[SDPO](https://huggingface.co/docs/trl/sdpo_trainer) 支援的參數。Kaggle 單卡上先循序採樣、再計算 loss，避免預設同時啟動訓練模型和另一個常駐推論服務。

## 3.4　哪些結果可以進入候選

每個分支輸出獨立 run，保留起始模型與 adapter 摘要、資料/判定器版本、訓練設定、seed、實際預算、逐題輸出與失敗分類。用 [04](04-evaluation.zh-TW.md) 對照原版、SFT 基線與同預算續訓組。以**未看過的家族**之任務正確率與人工偏好作決定，監控繁中用語、一般聊天、跨輪更新、合理追問及正常請求誤拒。若 reward 升高而真實正確率、可讀性或誠實度下降，回退 SFT。只有選定最後候選後才解封正式測試；不依其分數反覆選參。
