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

All runs use the same 64 training examples and 32 validation questions. SFT takes 16 updates. GRPO and PPO each sample two rounds. DPO and RLHF each take two updates. The Qwen3-4B and Qwen3-8B base weights use NF4. Evaluation uses seed 42, batches of four, and up to 128 generated tokens per question.

SAC runs two policy updates and 64 critic updates with entropy weight α = 0.02. Its replay data uses the verified reference call and a checked incorrect call, with rewards 1 and 0 for each training example.

### Standalone fine-tuning

Each standalone run starts from its base model. GRPO, PPO, DPO, RLHF, and SAC share an untrained LoRA initialization that preserves the base policy.

| Model | Base | SFT | GRPO | PPO | DPO | RLHF | SAC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1/32 | 30/32 | 1/32† | 1/32† | 1/32 | 1/32 | 1/32 |
| DeepSeek-R1-1.5B | 0/32 | 4/32 | 0/32† | 0/32† | 0/32 | 0/32 | 0/32 |
| Gemma-3-1B-IT | 9/32 | 20/32 | 9/32† | 8/32 | 9/32 | 8/32 | 8/32 |
| Qwen3-4B | 30/32 | 29/32 | 30/32 | 30/32 | 30/32 | 30/32 | 30/32 |
| Qwen3-8B | 32/32 | 32/32 | 32/32† | 32/32 | 32/32 | 32/32 | 32/32 |

### Post-training from SFT

Each combined run starts fresh from the same SFT checkpoint for that model. For each model and method, the two initializations use the same training parameters.

| Model | SFT | SFT → GRPO | SFT → PPO | SFT → DPO | SFT → RLHF | SFT → SAC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 30/32 | 30/32† | 31/32 | 30/32 | 30/32 | 30/32 |
| DeepSeek-R1-1.5B | 4/32 | 4/32 | 5/32 | 4/32 | 4/32 | 4/32 |
| Gemma-3-1B-IT | 20/32 | 20/32† | 20/32 | 20/32 | 20/32 | 20/32 |
| Qwen3-4B | 29/32 | 29/32† | 29/32 | 29/32 | 29/32 | 29/32 |
| Qwen3-8B | 32/32 | 32/32† | 32/32 | 32/32 | 32/32 | 32/32 |

† The LoRA weights stayed unchanged during this run.

Compared with SFT alone, 2 runs pass more questions, 23 match, and 0 pass fewer.

## Validation and training charts

The left chart compares validation pass rates from base and SFT initializations. The horizontal lines mark the base and standalone SFT scores. The training charts include SAC's policy loss and Q-network loss. Each SAC panel shows the two logged policy updates for both starts.

| Model | Validation pass rate | Training curves |
| :--- | :---: | :---: |
| Qwen3-0.6B | [![Qwen3-0.6B validation pass rate](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png)](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-0.6B training curves](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png)](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png) |
| DeepSeek-R1-1.5B | [![DeepSeek-R1-1.5B validation pass rate](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png) | [![DeepSeek-R1-1.5B training curves](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png) |
| Gemma-3-1B-IT | [![Gemma-3-1B-IT validation pass rate](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png)](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png) | [![Gemma-3-1B-IT training curves](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png)](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-4B | [![Qwen3-4B validation pass rate](Qwen3-4B/Comparison/figures/matrix_model_comparison.png)](Qwen3-4B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-4B training curves](Qwen3-4B/Comparison/figures/matrix_learning_curves.png)](Qwen3-4B/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-8B | [![Qwen3-8B validation pass rate](Qwen3-8B/Comparison/figures/matrix_model_comparison.png)](Qwen3-8B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-8B training curves](Qwen3-8B/Comparison/figures/matrix_learning_curves.png)](Qwen3-8B/Comparison/figures/matrix_learning_curves.png) |
