# careerhack

CareerHack 題目：以 < 5B 小模型（目前是 SmolLM）建構 memory management & evolving 的 harness 與 guardrail。

## 內容

| 路徑 | 說明 |
|---|---|
| [`careerhack_eval/`](careerhack_eval/README.md) | 通用評測資料格式 `careerhack-eval/1.0`：把 CL-bench、TraceSafe、Reasoning Gym 轉成同一種 JSONL，附轉檔、runner（evolve / inference）、評分程式 |

## 三個賽道

| 賽道 | 資料集 | 主指標 |
|---|---|---|
| `memory_context` | [CL-bench](https://github.com/Tencent-Hunyuan/CL-bench)（evaluation-only 授權） | solving rate |
| `guardrail` | [TraceSafe](https://github.com/cycraft-corp/TraceSafe) | balanced accuracy |
| `math` | [Reasoning Gym](https://github.com/open-thought/reasoning-gym)（Apache-2.0） | 各題型平均 |

資料本身不放在這個 repo：用 `careerhack_eval/` 裡的轉檔程式從原始資料產生，見 [`careerhack_eval/README.md`](careerhack_eval/README.md)。
