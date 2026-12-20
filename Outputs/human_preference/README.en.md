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

The comparison uses a fixed training pool of 64 and the first 32 validation examples. SFT takes 16 updates. GRPO, PPO, DPO, and RLHF each take two updates. GRPO and PPO sample eight labels per prompt. Qwen3-4B and Qwen3-8B use NF4. Training uses seed 42. Inputs are capped at 256 tokens, and evaluation uses batches of four.

DPO, SimPO, ORPO and IPO each use the same four pairs in two updates at `1e-5`. Each pair contains the correct A/B/tie label and one incorrect label. Inputs were truncated in 24 of 32 cases.

SAC runs two policy updates and 64 critic updates with entropy weight α = 0.02. Each training example contributes all three labels to replay. The human label receives reward 1 and the others receive 0.

### Standalone fine-tuning

Each method starts with the same untrained LoRA for its model.

| Model | Base | SFT | GRPO | PPO | DPO | RLHF | SAC | SimPO | ORPO | IPO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1.6142 | 1.2282 | 1.4983 | 1.4966 | 1.6157 | 1.6153 | 1.5478 | 1.6149 | 1.5867 | 1.6412 |
| DeepSeek-R1-1.5B | 1.1154 | 1.7903 | 1.1215 | 1.1196 | 1.1065 | 1.1231 | 1.1254 | 1.1216 | 1.1215 | 1.1251 |
| Gemma-3-1B-IT | 5.8774 | 1.4624 | 5.8276 | 5.9087 | 5.9528 | 5.8821 | 5.7899 | 5.8540 | 5.7954 | 5.8132 |
| Qwen3-4B | 4.1623 | 1.1154 | 4.1623† | 3.9613 | 4.1794 | 4.1115 | 4.1443 | 4.1682 | 4.1401 | 4.1539 |
| Qwen3-8B | 3.5806 | 1.1499 | 3.5806† | 3.4485 | 3.5456 | 3.5633 | 3.4920 | 3.5476 | 3.5179 | 3.5230 |

### Post-training from SFT

Each method starts from the same 16-step SFT checkpoint for its model. RLHF fits rewards from human labels.

| Model | SFT | SFT → GRPO | SFT → PPO | SFT → DPO | SFT → RLHF | SFT → SAC | SFT → SimPO | SFT → ORPO | SFT → IPO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1.2282 | 1.1937 | 1.1999 | 1.2290 | 1.2674 | 1.2745 | 1.2193 | 1.2141 | 1.2209 |
| DeepSeek-R1-1.5B | 1.7903 | 1.7462 | 1.7578 | 1.8676 | 1.7535 | 1.7346 | 1.8055 | 1.7658 | 1.8513 |
| Gemma-3-1B-IT | 1.4624 | 1.4452 | 1.4416 | 1.4807 | 1.4502 | 1.4726 | 1.4691 | 1.4591 | 1.4720 |
| Qwen3-4B | 1.1154 | 1.1212 | 1.1141 | 1.1089 | 1.1235 | 1.1221 | 1.0992 | 1.1236 | 1.1141 |
| Qwen3-8B | 1.1499 | 1.1323 | 1.1370 | 1.1421 | 1.1574 | 1.1602 | 1.1376 | 1.1343 | 1.1472 |

† The LoRA weights stayed unchanged during this run.

Compared with SFT, validation Log Loss fell in 24 runs, stayed level in 0 and rose in 16 (four decimal places).

### Qwen3-0.6B · 64 training pairs

Each method restarts from the same SFT checkpoint and sees every pair once in 32 updates. The full validation set includes the first 32 examples. All runs use one seed. The held-out test set stays separate.

| Method | Log Loss · first 32 | Log Loss · all 256 | Correct | Predicted ties |
| :--- | ---: | ---: | ---: | ---: |
| SFT | 1.2282 | 1.2278 | 69/256 | 254 |
| SFT → DPO | 1.3633 | 1.3556 | 70/256 | 255 |
| SFT → SimPO | 1.2011 | 1.1972 | 70/256 | 245 |
| SFT → ORPO | 1.1769 | 1.1656 | 68/256 | 241 |
| SFT → IPO | 1.3266 | 1.3295 | 70/256 | 255 |

A uniform prediction gives each class 1/3 probability and scores **1.0986**. All five runs above score worse. ORPO lowers Log Loss but loses one correct prediction. It predicts a tie 241 times against 69 actual ties. The 256-token input cap truncates 218 of 256 examples.

## Validation and training charts

Blue starts from the original model and green starts from SFT. The lower panels for Qwen3-0.6B show the longer run. Each loss has its own scale. Click a chart to enlarge.

| Model | Validation Log Loss | Training curves |
| :--- | :---: | :---: |
| Qwen3-0.6B | [![Qwen3-0.6B validation Log Loss](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png)](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-0.6B training curves](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png)](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png) |
| DeepSeek-R1-1.5B | [![DeepSeek-R1-1.5B validation Log Loss](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png) | [![DeepSeek-R1-1.5B training curves](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png) |
| Gemma-3-1B-IT | [![Gemma-3-1B-IT validation Log Loss](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png)](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png) | [![Gemma-3-1B-IT training curves](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png)](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-4B | [![Qwen3-4B validation Log Loss](Qwen3-4B/Comparison/figures/matrix_model_comparison.png)](Qwen3-4B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-4B training curves](Qwen3-4B/Comparison/figures/matrix_learning_curves.png)](Qwen3-4B/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-8B | [![Qwen3-8B validation Log Loss](Qwen3-8B/Comparison/figures/matrix_model_comparison.png)](Qwen3-8B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-8B training curves](Qwen3-8B/Comparison/figures/matrix_learning_curves.png)](Qwen3-8B/Comparison/figures/matrix_learning_curves.png) |
