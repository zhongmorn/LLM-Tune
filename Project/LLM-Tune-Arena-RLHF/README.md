# LLM-Tune-Arena-RLHF

中文 · [English](README.en.md)

给定同一个问题和两份模型回答，预测人类会选 A、选 B，还是投平局。每条预测输出三个概率，总和为 1。 [Kaggle 比赛](https://www.kaggle.com/competitions/llm-classification-finetuning)

## 目录

[数据样例](#数据样例) · [模型训练](#模型训练) · [推理和提交](#推理和提交) · [本地评测](#本地评测) · [Kaggle 排名](#kaggle-排名)

## 数据样例

训练时，`target` 记录人类投票。下面的 `B` 表示投票选择了第二份回答。预测时输入问题和两份回答。

```json
{
  "question": "what is 5th letter of raspberry",
  "response_a": "The 5th letter of the word 'raspberry' is 'p'.",
  "response_b": "The 5th letter of \"raspberry\" is \"b\".",
  "target": "B"
}
```

[训练与评测数据清单](data/qwen3-4b-sft/manifest.json)

## 模型训练

- **Qwen3-4B** 用人类投票做监督微调（SFT），学习给标注的选项更高的概率。 [训练脚本](experiments/qwen3-4b-sft/run_qlora.py)
- **Qwen3-8B** 从自己的 SFT 权重开始做基于人类反馈的强化学习（RLHF）。先用人类偏好数据拟合奖励，再用 `0.6 × 监督交叉熵 + 0.4 × 奖励策略损失` 更新模型。 [训练配置](experiments/qwen3-8b-rlhf.json) · [策略优化目标](../../Tune/RL/RLHF/run/discrete_reward.py)

## 推理和提交

1. Notebook 用回答长度、词汇重叠等特征，为每条样本生成初始概率。
2. 4B 在 1,024 token 的上下文下各跑一次 A/B 和 B/A。把交换后的概率映回原标签，再取平均。
3. 8B 用 1,536 token 的上下文补充预测，有时间再跑交换后的顺序。Notebook 融合可用的预测，按样本 ID 写入 `submission.csv`。

## 本地评测

下表在同一批 2,048 条开发样本上比较四种推理设置。Log Loss 越低，模型对人类投票给出的概率整体越高。 [完整指标](results/metrics.json)

| 推理设置 | Log Loss | 平局召回率 |
| :--- | ---: | ---: |
| 文本特征 | 1.01393 | 30.24% |
| 加入 4B 双向预测 | 0.94497 | 37.28% |
| 再加入 8B 单向预测 | 0.92646 | 37.28% |
| 补齐 8B 双向预测 | **0.92082** | **38.08%** |

## Kaggle 排名

截至 2026 年 11 月 26 日，本项目在 Kaggle **LLM Classification Finetuning** 比赛中排名 **第 70 名**。
