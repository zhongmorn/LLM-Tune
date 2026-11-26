# LLM-Tune-Arena-RLHF

[中文](README.md) · English

Given a question and two model responses, predict the probability that people choose A, choose B, or vote for a tie. The three probabilities for each example sum to 1. [Kaggle competition](https://www.kaggle.com/competitions/llm-classification-finetuning)

## Contents

[Data example](#data-example) · [Training](#training) · [Inference and submission](#inference-and-submission) · [Local results](#local-results) · [Kaggle ranking](#kaggle-ranking)

## Data example

During training, `target` records the human vote. In this example, `B` means voters chose the second response. Prediction uses the question and the two responses.

```json
{
  "question": "what is 5th letter of raspberry",
  "response_a": "The 5th letter of the word 'raspberry' is 'p'.",
  "response_b": "The 5th letter of \"raspberry\" is \"b\".",
  "target": "B"
}
```

[Training and evaluation data manifest](data/qwen3-4b-sft/manifest.json)

## Training

- **Qwen3-4B** uses supervised fine-tuning (SFT) on human votes to assign more probability to the labeled outcome. [Training script](experiments/qwen3-4b-sft/run_qlora.py)
- **Qwen3-8B** continues from its own SFT checkpoint using reinforcement learning from human feedback (RLHF). The training fits a reward to human preferences and updates the model with a loss of `0.6 × supervised cross-entropy + 0.4 × reward-based policy loss`. [Training configuration](experiments/qwen3-8b-rlhf.json) · [Policy objective](../../Tune/RL/RLHF/run/discrete_reward.py)

## Inference and submission

1. The notebook starts with probabilities for every example using features such as response length and word overlap.
2. The 4B model scores both A/B orders with a 1,024-token context. It maps the swapped probabilities back to the original labels before averaging.
3. The 8B model contributes scores with a 1,536-token context and scores the swapped order as time permits. The notebook blends the available predictions and writes `submission.csv` by test ID.

## Local results

The four settings use the same 2,048 development examples. Lower log loss means the predictions assign higher probability to human votes overall. [Full metrics](results/metrics.json)

| Inference setting | Log loss | Tie recall |
| :--- | ---: | ---: |
| Text features | 1.01393 | 30.24% |
| Add 4B scores for both orders | 0.94497 | 37.28% |
| Add 8B scores for one order | 0.92646 | 37.28% |
| Add the swapped 8B scores | **0.92082** | **38.08%** |

## Kaggle ranking

As of November 26, 2026, this project ranked **70th** in Kaggle's **LLM Classification Finetuning** competition.
