# Human preference prediction

[中文](README.md) · English

Given two responses to the same question, the model applies softmax to the logits for `A`, `B`, and `C` at the answer position to get probabilities for an A win, a B win, and a tie. Log loss averages the negative log probability assigned to the human label across validation samples. Lower is better. [Scoring code](../../LLM/judge_eval.py)

## Contents

[Data example](#data-example) · [Experiment results](#experiment-results) · [Validation and training charts](#validation-and-training-charts)

## Data example

The fixed splits contain 1,536 training samples and 256 validation samples. The `B` target in this example means the human vote favored the second response. [Dataset manifest](../../Datasets/human_preference/manifest.json)

```json
{
  "question": "what is 5th letter of raspberry",
  "response_a": "The 5th letter of the word 'raspberry' is 'p'.",
  "response_b": "The 5th letter of \"raspberry\" is \"b\".",
  "target": "B"
}
```

## Experiment results

All runs use the same 64 training examples and 32 validation examples. SFT takes 16 updates. GRPO, PPO, DPO, and RLHF each take two updates. GRPO and PPO sample eight labels per prompt. Qwen3-4B and Qwen3-8B use NF4. Training uses seed 42. Inputs are capped at 256 tokens, and evaluation uses batches of four.

SAC runs two policy updates and 64 critic updates with entropy weight α = 0.02. Each training example contributes all three labels to replay. The human label receives reward 1 and the others receive 0.

### Standalone fine-tuning

Each standalone run starts from its base model. GRPO, PPO, DPO, RLHF, and SAC share an untrained LoRA initialization that preserves the base policy.

| Model | Base | SFT | GRPO | PPO | DPO | RLHF | SAC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1.6142 | 1.2282 | 1.4983 | 1.4966 | 1.6157 | 1.6153 | 1.5478 |
| DeepSeek-R1-1.5B | 1.1154 | 1.7903 | 1.1215 | 1.1196 | 1.1065 | 1.1231 | 1.1254 |
| Gemma-3-1B-IT | 5.8774 | 1.4624 | 5.8276 | 5.9087 | 5.9528 | 5.8821 | 5.7899 |
| Qwen3-4B | 4.1623 | 1.1154 | 4.1623† | 3.9613 | 4.1794 | 4.1115 | 4.1443 |
| Qwen3-8B | 3.5806 | 1.1499 | 3.5806† | 3.4485 | 3.5456 | 3.5633 | 3.4920 |

### Post-training from SFT

Each combined run starts from the same SFT checkpoint for that model. For each model and method, the two initializations use the same training parameters. RLHF fits a reward from human labels on the training examples.

| Model | SFT | SFT → GRPO | SFT → PPO | SFT → DPO | SFT → RLHF | SFT → SAC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1.2282 | 1.1937 | 1.1999 | 1.2290 | 1.2674 | 1.2745 |
| DeepSeek-R1-1.5B | 1.7903 | 1.7462 | 1.7578 | 1.8676 | 1.7535 | 1.7346 |
| Gemma-3-1B-IT | 1.4624 | 1.4452 | 1.4416 | 1.4807 | 1.4502 | 1.4726 |
| Qwen3-4B | 1.1154 | 1.1212 | 1.1141 | 1.1089 | 1.1235 | 1.1221 |
| Qwen3-8B | 1.1499 | 1.1323 | 1.1370 | 1.1421 | 1.1574 | 1.1602 |

† The LoRA weights stayed unchanged during this run.

At four decimal places, compared with SFT alone, 14 runs have lower Log Loss, 0 match, and 11 have higher Log Loss.

## Validation and training charts

The left chart compares validation Log Loss from base and SFT initializations. Lower values are better. The horizontal lines mark the base and standalone SFT scores. The training charts include SAC's policy loss and Q-network loss. Each SAC panel shows the two logged policy updates for both starts.

| Model | Validation Log Loss | Training curves |
| :--- | :---: | :---: |
| Qwen3-0.6B | [![Qwen3-0.6B validation Log Loss](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png)](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-0.6B training curves](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png)](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png) |
| DeepSeek-R1-1.5B | [![DeepSeek-R1-1.5B validation Log Loss](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png) | [![DeepSeek-R1-1.5B training curves](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png) |
| Gemma-3-1B-IT | [![Gemma-3-1B-IT validation Log Loss](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png)](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png) | [![Gemma-3-1B-IT training curves](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png)](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-4B | [![Qwen3-4B validation Log Loss](Qwen3-4B/Comparison/figures/matrix_model_comparison.png)](Qwen3-4B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-4B training curves](Qwen3-4B/Comparison/figures/matrix_learning_curves.png)](Qwen3-4B/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-8B | [![Qwen3-8B validation Log Loss](Qwen3-8B/Comparison/figures/matrix_model_comparison.png)](Qwen3-8B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-8B training curves](Qwen3-8B/Comparison/figures/matrix_learning_curves.png)](Qwen3-8B/Comparison/figures/matrix_learning_curves.png) |
