# 多 token 預測（MTP）

[首頁](../README.zh-TW.md) · [English](mtp.md) · **繁體中文** · [訓練指南](training-stages.zh-TW.md)

一般正文／對話訓練會預測下一個 token。開啟 MTP 時，Lai 仍照常訓練文字主幹，多訓練 Qwen3.5 的一個輔助分支，讓它也學著預測**下下個 token**。這是額外的訓練目標，不是改成只做 MTP。

## 開關和權重怎麼選

| 參數 | 預設值 | 怎麼改 |
| --- | --- | --- |
| `--mtp`／`--no-mtp` | 關閉，只訓練文字主幹 | 用 `--mtp` 載入並共同訓練 Qwen3.5 的輔助分支；用 `--no-mtp` 在腳本或實驗設定中明確指定關閉。 |
| `--mtp-weight` | 開啟 MTP 時為 `0.3` | `--mtp --mtp-weight 0.1` 可降低輔助損失的權重。權重須是正數；`0.3` 是 Lai 的預設起點，不是 Qwen 公布的最佳值。 |

下面是用同一份語料跑兩種設定的例子。選其中一條即可；若要比較，請用不同的輸出目錄。

```bash
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt --no-mtp
./lai train cpt --model Qwen/Qwen3.5-2B --data data/cpt --output runs/cpt-mtp --mtp --mtp-weight 0.3
```

建議第一輪先用預設關閉，除非你有明確理由要保留這個輔助目標。MTP 會多用一些運算與記憶體，Lai 尚未用繁中資料證明開啟後對話品質會更好。

## 續跑或換訓練階段

- **用 `--resume` 續跑同一階段**：保持開關一致；原本開啟時，`--mtp-weight` 也要一致。
- **用 `--init-full` 進入下一階段**：可以重新選擇。兩階段都開就接續已訓練的 MTP；前一階段關閉、這一階段開啟時，從 Qwen 官方權重載入分支，不會隨機初始化；這一階段關閉時只載入文字主幹。

## Lai 怎麼算 MTP

Qwen3.5-2B 原始 checkpoint 裡有一層額外的完整注意力，以及與文字主幹共用的詞嵌入與輸出頭。MTP 用主幹在位置 `t` 的表示，加上訓練資料中位置 `t+1` 的真實 token 嵌入，預測位置 `t+2`。Lai 載入原始 checkpoint 中 15 個 `mtp.*` 張量，新增 60,828,160 個分支參數（不計共用參數）。

訓練把「所有下一 token 的損失」加上「所有 MTP token 的損失乘以權重」，最後除以本次更新中有監督的下一 token 數。CPT 不跨文件視窗建立輔助目標；SFT／QAT 不把提示詞、歷史回答或 padding 當成 MTP 答案。每段的第一個監督 token 只計原本的下一 token 損失。訓練 loss 會包含啟用的 MTP 損失；驗證 loss 則仍只算下一 token，方便對照。

## 能用在哪裡

支援 CPU／CUDA 全量 CPT、SFT 和 QAT。不支援 LoRA／rsLoRA、TPU 或 RL。做 QAT 時，輔助分支不做假量化。Lai 的一般評估和 GGUF 匯出只用文字主幹，**開啟 MTP 不會自動加快 CPU 推論**，也不會在一般 GGUF 裡保留 MTP 分支。

參考：[Qwen3.5-2B 官方權重](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) · [vLLM 的 Qwen3.5 MTP 實作](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py) · [DeepSeek-V3 的 MTP 訓練目標](https://arxiv.org/abs/2412.19437)
