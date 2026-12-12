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

All runs use the same 64 training examples and 32 validation questions. SFT takes 16 updates. GRPO and PPO each sample two rounds. DPO and RLHF each take two updates. The Qwen3-4B and Qwen3-8B base weights use NF4. Evaluation uses seed 42, batches of four, and up to 128 generated tokens per question. Both Qwen3-8B PPO runs generate two candidates at a time.

SAC runs two policy updates and 64 critic updates with entropy weight α = 0.02. Its replay data uses the verified reference call and a checked incorrect call, with rewards 1 and 0 for each training example. In all 10 ToolACE runs, the mean probability of the correct training candidate was at least 99.9% at both updates. The L2 change in LoRA weights ranged from 0 to 1.33e-09.

### Standalone fine-tuning

Each standalone run starts from its base model. GRPO, PPO, DPO, RLHF, and SAC share an untrained LoRA initialization that preserves the base policy.

| Model | Base | SFT | GRPO | PPO | DPO | RLHF | SAC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 17/32 | 23/32 | 18/32 | 17/32 | 17/32 | 17/32 | 17/32 |
| DeepSeek-R1-1.5B | 0/32 | 0/32 | 0/32† | 0/32† | 0/32 | 0/32 | 0/32 |
| Gemma-3-1B-IT | 1/32 | 16/32 | 1/32† | 1/32† | 0/32 | 1/32 | 1/32 |
| Qwen3-4B | 22/32 | 27/32 | 22/32 | 21/32 | 22/32 | 22/32 | 22/32 |
| Qwen3-8B | 23/32 | 29/32 | 23/32† | 23/32 | 23/32 | 23/32 | 23/32 |

### Post-training from SFT

Each combined run starts fresh from the same SFT checkpoint for that model. For each model and method, the two initializations use the same training parameters. RLHF fits rewards using correct and incorrect tool calls constructed by the verifier.

| Model | SFT | SFT → GRPO | SFT → PPO | SFT → DPO | SFT → RLHF | SFT → SAC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 23/32 | 23/32† | 23/32 | 23/32 | 23/32 | 23/32 |
| DeepSeek-R1-1.5B | 0/32 | 0/32† | 0/32† | 0/32 | 0/32 | 0/32 |
| Gemma-3-1B-IT | 16/32 | 17/32 | 16/32 | 16/32 | 16/32 | 16/32 |
| Qwen3-4B | 27/32 | 27/32† | 26/32 | 27/32 | 27/32 | 27/32 |
| Qwen3-8B | 29/32 | 29/32† | 29/32 | 29/32 | 29/32† | 29/32† |

† The LoRA weights stayed unchanged during this run.

Compared with SFT alone, 1 runs pass more questions, 23 match, and 1 pass fewer.

## Validation and training charts

The left chart compares validation pass rates from base and SFT initializations. The horizontal lines mark the base and standalone SFT scores. The training charts include SAC's policy loss and Q-network loss. Each SAC panel shows the two logged policy updates for both starts.

| Model | Validation pass rate | Training curves |
| :--- | :---: | :---: |
| Qwen3-0.6B | [![Qwen3-0.6B validation pass rate](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png)](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-0.6B training curves](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png)](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png) |
| DeepSeek-R1-1.5B | [![DeepSeek-R1-1.5B validation pass rate](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png) | [![DeepSeek-R1-1.5B training curves](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png) |
| Gemma-3-1B-IT | [![Gemma-3-1B-IT validation pass rate](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png)](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png) | [![Gemma-3-1B-IT training curves](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png)](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-4B | [![Qwen3-4B validation pass rate](Qwen3-4B/Comparison/figures/matrix_model_comparison.png)](Qwen3-4B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-4B training curves](Qwen3-4B/Comparison/figures/matrix_learning_curves.png)](Qwen3-4B/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-8B | [![Qwen3-8B validation pass rate](Qwen3-8B/Comparison/figures/matrix_model_comparison.png)](Qwen3-8B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-8B training curves](Qwen3-8B/Comparison/figures/matrix_learning_curves.png)](Qwen3-8B/Comparison/figures/matrix_learning_curves.png) |
