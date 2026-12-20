# Calculator

[中文](README.md) · English

The model turns an arithmetic or table question into a calculator call. The verifier checks the JSON format, tool name, operation, and operand order, then compares the executed result with the expected answer. [Scoring code](../../Datasets/calculator/task.py)

## Contents

[Data example](#data-example) · [Experiment results](#experiment-results) · [Validation and training charts](#validation-and-training-charts)

## Data example

The model reads `prompt` and generates a calculator call. The example stores the expected call in `target` and the expected result in `answer`. [Training set](../../Datasets/calculator/train.jsonl) · [Validation set](../../Datasets/calculator/val.jsonl)

```json
{
  "prompt": "Choose the tool call for 79 * -33. Use operands in this order.",
  "target": {"tool": "calculate", "op": "multiply", "args": [79, -33]},
  "answer": -2607
}
```

## Experiment results

The comparison uses a fixed training pool of 64 and the first 32 validation examples. SFT takes 16 updates. GRPO and PPO each sample two rounds. DPO and RLHF each take two updates. The Qwen3-4B and Qwen3-8B base weights use NF4. Evaluation uses seed 42, batches of four, and up to 128 generated tokens per question.

DPO, SimPO, ORPO and IPO each use the same four pairs in two updates at `1e-5`. Each pair contains a reference call and a modified call that fails verification.

SAC runs two policy updates and 64 critic updates with entropy weight α = 0.02. Its replay data uses the verified reference call and a checked incorrect call, with rewards 1 and 0 for each training example.

### Standalone fine-tuning

Each method starts with the same untrained LoRA for its model.

| Model | Base | SFT | GRPO | PPO | DPO | RLHF | SAC | SimPO | ORPO | IPO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1/32 | 30/32 | 1/32† | 1/32† | 1/32 | 1/32 | 1/32 | 1/32 | 2/32 | 1/32 |
| DeepSeek-R1-1.5B | 0/32 | 4/32 | 0/32† | 0/32† | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 |
| Gemma-3-1B-IT | 9/32 | 20/32 | 9/32† | 8/32 | 9/32 | 8/32 | 8/32 | 9/32 | 10/32 | 8/32 |
| Qwen3-4B | 30/32 | 29/32 | 30/32 | 30/32 | 30/32 | 30/32 | 30/32 | 30/32 | 30/32 | 30/32 |
| Qwen3-8B | 32/32 | 32/32 | 32/32† | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 |

### Post-training from SFT

Each method starts from the same 16-step SFT checkpoint for its model.

| Model | SFT | SFT → GRPO | SFT → PPO | SFT → DPO | SFT → RLHF | SFT → SAC | SFT → SimPO | SFT → ORPO | SFT → IPO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 30/32 | 30/32† | 31/32 | 30/32 | 30/32 | 30/32 | 30/32 | 30/32 | 30/32 |
| DeepSeek-R1-1.5B | 4/32 | 4/32 | 5/32 | 4/32 | 4/32 | 4/32 | 4/32 | 4/32 | 4/32 |
| Gemma-3-1B-IT | 20/32 | 20/32† | 20/32 | 20/32 | 20/32 | 20/32 | 20/32 | 20/32 | 20/32 |
| Qwen3-4B | 29/32 | 29/32† | 29/32 | 29/32 | 29/32 | 29/32 | 29/32 | 29/32 | 29/32 |
| Qwen3-8B | 32/32 | 32/32† | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 |

† The LoRA weights stayed unchanged during this run.

Compared with SFT, the number of correct calls rose in 2 runs, stayed level in 38 and fell in 0.

Qwen3-8B already passes 32/32 on both the original model and SFT. This subset has no room to measure a higher pass rate.

### Qwen3-0.6B · 64 training pairs

Each method restarts from the same SFT checkpoint and sees every pair once in 32 updates. The full validation set includes the first 32 examples. All runs use one seed. The held-out test set stays separate.

| Method | First 32 | All validation | Fixed vs. SFT | Regressed vs. SFT |
| :--- | ---: | ---: | ---: | ---: |
| SFT | 30/32 | 58/64 | — | — |
| SFT → DPO | 29/32 | 58/64 | 1 | 1 |
| SFT → SimPO | 29/32 | 58/64 | 1 | 1 |
| SFT → ORPO | 31/32 | 62/64 | 4 | 0 |
| SFT → IPO | 29/32 | 58/64 | 1 | 1 |

For `-13 - 24`, SFT passed `[-13, -24]` to the calculator. ORPO corrected the arguments to `[-13, 24]`. The other three methods all fixed a table lookup but changed the valid operation `add` to the unsupported `sum` on `69 + 59`.

## Validation and training charts

Blue starts from the original model and green starts from SFT. The lower panels for Qwen3-0.6B show the longer run. Each loss has its own scale. Click a chart to enlarge.

| Model | Validation pass rate | Training curves |
| :--- | :---: | :---: |
| Qwen3-0.6B | [![Qwen3-0.6B validation pass rate](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png)](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-0.6B training curves](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png)](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png) |
| DeepSeek-R1-1.5B | [![DeepSeek-R1-1.5B validation pass rate](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png) | [![DeepSeek-R1-1.5B training curves](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png) |
| Gemma-3-1B-IT | [![Gemma-3-1B-IT validation pass rate](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png)](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png) | [![Gemma-3-1B-IT training curves](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png)](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-4B | [![Qwen3-4B validation pass rate](Qwen3-4B/Comparison/figures/matrix_model_comparison.png)](Qwen3-4B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-4B training curves](Qwen3-4B/Comparison/figures/matrix_learning_curves.png)](Qwen3-4B/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-8B | [![Qwen3-8B validation pass rate](Qwen3-8B/Comparison/figures/matrix_model_comparison.png)](Qwen3-8B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-8B training curves](Qwen3-8B/Comparison/figures/matrix_learning_curves.png)](Qwen3-8B/Comparison/figures/matrix_learning_curves.png) |
