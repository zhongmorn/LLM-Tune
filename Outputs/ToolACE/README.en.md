# ToolACE

[中文](README.md) · English

The model selects one candidate tool for a user request and outputs a JSON call. To pass, the call must follow the JSON schema and match the reference tool name, argument names, values, and types. [Scoring code](../../Datasets/ToolACE/task.py)

## Contents

[Data example](#data-example) · [Experiment results](#experiment-results) · [Validation and training charts](#validation-and-training-charts)

## Data example

Each sample includes a user request (`request`), candidate tools (`tools`), and the reference call (`target`). The example shortens the tool definitions to names and required parameters. [Training set](../../Datasets/ToolACE/train.jsonl) · [Validation set](../../Datasets/ToolACE/val.jsonl)

```json
{
  "request": "Can you tell me the current UV index in New York?",
  "tools": [
    {"name": "getUVIndex", "parameters": {"required": ["location"]}},
    {"name": "getCurrentWeather", "parameters": {"required": ["location"]}}
  ],
  "target": {"tool": "getUVIndex", "arguments": {"location": "New York"}}
}
```

## Experiment results

The comparison uses a fixed training pool of 64 and the first 32 validation examples. SFT takes 16 updates. GRPO and PPO each sample two rounds. DPO and RLHF each take two updates. The Qwen3-4B and Qwen3-8B base weights use NF4. Evaluation uses seed 42, batches of four, and up to 128 generated tokens per question. Both Qwen3-8B PPO runs generate two candidates at a time.

DPO, SimPO, ORPO and IPO each use the same four pairs in two updates at `1e-5`. Each pair contains a reference call and a modified call that fails verification. The three new methods on Qwen3-8B accumulate two single-pair microbatches per update.

SAC runs two policy updates and 64 critic updates with entropy weight α = 0.02. Its replay data uses the verified reference call and a checked incorrect call, with rewards 1 and 0 for each training example. In all 10 ToolACE runs, the mean probability of the correct training candidate was at least 99.9% at both updates. The L2 change in LoRA weights ranged from 0 to 1.33e-09.

### Standalone fine-tuning

Each method starts with the same untrained LoRA for its model.

| Model | Base | SFT | GRPO | PPO | DPO | RLHF | SAC | SimPO | ORPO | IPO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 17/32 | 23/32 | 18/32 | 17/32 | 17/32 | 17/32 | 17/32 | 18/32 | 17/32 | 18/32 |
| DeepSeek-R1-1.5B | 0/32 | 0/32 | 0/32† | 0/32† | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 |
| Gemma-3-1B-IT | 1/32 | 16/32 | 1/32† | 1/32† | 0/32 | 1/32 | 1/32 | 1/32 | 1/32 | 1/32 |
| Qwen3-4B | 22/32 | 27/32 | 22/32 | 21/32 | 22/32 | 22/32 | 22/32 | 22/32 | 22/32 | 21/32 |
| Qwen3-8B | 23/32 | 29/32 | 23/32† | 23/32 | 23/32 | 23/32 | 23/32 | 23/32 | 23/32 | 23/32 |

### Post-training from SFT

Each method starts from the same 16-step SFT checkpoint for its model. RLHF fits rewards from verified call pairs.

| Model | SFT | SFT → GRPO | SFT → PPO | SFT → DPO | SFT → RLHF | SFT → SAC | SFT → SimPO | SFT → ORPO | SFT → IPO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 23/32 | 23/32† | 23/32 | 23/32 | 23/32 | 23/32 | 23/32 | 24/32 | 23/32 |
| DeepSeek-R1-1.5B | 0/32 | 0/32† | 0/32† | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 |
| Gemma-3-1B-IT | 16/32 | 17/32 | 16/32 | 16/32 | 16/32 | 16/32 | 15/32 | 16/32 | 17/32 |
| Qwen3-4B | 27/32 | 27/32† | 26/32 | 27/32 | 27/32 | 27/32 | 26/32 | 26/32 | 26/32 |
| Qwen3-8B | 29/32 | 29/32† | 29/32 | 29/32 | 29/32† | 29/32† | 29/32 | 29/32 | 29/32 |

† The LoRA weights stayed unchanged during this run.

Compared with SFT, the number of correct calls rose in 3 runs, stayed level in 32 and fell in 5.

DeepSeek-R1-1.5B scored 0/32 after SFT plus each of SimPO, ORPO and IPO. For each run, 31 outputs failed JSON parsing and 30 reached the 128-token limit.

### Qwen3-0.6B · 64 training pairs

Each method restarts from the same SFT checkpoint and sees every pair once in 32 updates. The full validation set includes the first 32 examples. All runs use one seed. The held-out test set stays separate.

| Method | First 32 | All validation | Fixed vs. SFT | Regressed vs. SFT |
| :--- | ---: | ---: | ---: | ---: |
| SFT | 23/32 | 72/100 | — | — |
| SFT → DPO | 23/32 | 69/100 | 1 | 4 |
| SFT → SimPO | 23/32 | 72/100 | 0 | 0 |
| SFT → ORPO | 26/32 | 76/100 | 4 | 0 |
| SFT → IPO | 22/32 | 69/100 | 1 | 4 |

For the weekly Reddit posts request, ORPO removed an extra `cursor: "next"`. On the seven-letter word request, IPO added an unrequested `category: "general"`. Across all 100 questions, invalid JSON fell from five cases to one with ORPO. Wrong arguments remained at 21 cases.

In 51 of 64 training pairs, the wrong call contains `_incorrect`. None of the five SFT models made that error on the first 32 validation examples. Training on actual argument errors would better reflect these failures.

## Validation and training charts

Blue starts from the original model and green starts from SFT. The lower panels for Qwen3-0.6B show the longer run. Each loss has its own scale. Click a chart to enlarge.

| Model | Validation pass rate | Training curves |
| :--- | :---: | :---: |
| Qwen3-0.6B | [![Qwen3-0.6B validation pass rate](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png)](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-0.6B training curves](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png)](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png) |
| DeepSeek-R1-1.5B | [![DeepSeek-R1-1.5B validation pass rate](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png) | [![DeepSeek-R1-1.5B training curves](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png) |
| Gemma-3-1B-IT | [![Gemma-3-1B-IT validation pass rate](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png)](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png) | [![Gemma-3-1B-IT training curves](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png)](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-4B | [![Qwen3-4B validation pass rate](Qwen3-4B/Comparison/figures/matrix_model_comparison.png)](Qwen3-4B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-4B training curves](Qwen3-4B/Comparison/figures/matrix_learning_curves.png)](Qwen3-4B/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-8B | [![Qwen3-8B validation pass rate](Qwen3-8B/Comparison/figures/matrix_model_comparison.png)](Qwen3-8B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-8B training curves](Qwen3-8B/Comparison/figures/matrix_learning_curves.png)](Qwen3-8B/Comparison/figures/matrix_learning_curves.png) |
