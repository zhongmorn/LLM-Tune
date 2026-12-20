# 人类偏好预测

中文 · [English](README.en.md)

给定同一个问题的两份回答，模型对答案位置的 `A`、`B`、`C` 三个标签的 logits 做 softmax，得到 A 胜、B 胜和平局的概率。Log Loss 是人工标签对应概率的负对数在验证集上的平均值，越低越好。 [评分代码](../../LLM/judge_eval.py)

## 目录

[数据样例](#数据样例) · [实验结果](#实验结果) · [验证与训练图表](#验证与训练图表)

## 数据样例

固定划分有 1,536 条训练样本和 256 条验证样本。下面的 `target` 为 `B`，表示人工投票选择第二份回答。 [数据清单](../../Datasets/human_preference/manifest.json)

```json
{
  "question": "what is 5th letter of raspberry",
  "response_a": "The 5th letter of the word 'raspberry' is 'p'.",
  "response_b": "The 5th letter of \"raspberry\" is \"b\".",
  "target": "B"
}
```

## 实验结果

每个模型使用相同的 64 条训练候选和前 32 条验证样本。SFT 更新 16 步，GRPO、PPO、DPO 和 RLHF 各更新 2 步。GRPO 和 PPO 每条提示采样 8 个标签。Qwen3-4B 和 Qwen3-8B 的基座以 NF4 加载。训练种子为 42，输入上限为 256 token，评测每批 4 条。

DPO、SimPO、ORPO、IPO 都用相同的 4 对样本更新 2 步，学习率为 `1e-5`。每对包含一个人工标签和一个错误标签。32 条验证样本中，24 条输入被截短。

SAC 更新策略 2 步、评分器 64 步，熵权重 α = 0.02。只用训练集构造回放，每条包含 A、B、C 三个标签，人工标签的奖励为 1，其余为 0。

### 独立微调

各方法从同一模型的未训练 LoRA 权重开始。

| 模型 | 基座 | SFT | GRPO | PPO | DPO | RLHF | SAC | SimPO | ORPO | IPO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1.6142 | 1.2282 | 1.4983 | 1.4966 | 1.6157 | 1.6153 | 1.5478 | 1.6149 | 1.5867 | 1.6412 |
| DeepSeek-R1-1.5B | 1.1154 | 1.7903 | 1.1215 | 1.1196 | 1.1065 | 1.1231 | 1.1254 | 1.1216 | 1.1215 | 1.1251 |
| Gemma-3-1B-IT | 5.8774 | 1.4624 | 5.8276 | 5.9087 | 5.9528 | 5.8821 | 5.7899 | 5.8540 | 5.7954 | 5.8132 |
| Qwen3-4B | 4.1623 | 1.1154 | 4.1623† | 3.9613 | 4.1794 | 4.1115 | 4.1443 | 4.1682 | 4.1401 | 4.1539 |
| Qwen3-8B | 3.5806 | 1.1499 | 3.5806† | 3.4485 | 3.5456 | 3.5633 | 3.4920 | 3.5476 | 3.5179 | 3.5230 |

### SFT 接续训练

下表各列分别从同一模型的第 16 步 SFT 权重出发。RLHF 用人工标签拟合奖励。

| 模型 | SFT | SFT → GRPO | SFT → PPO | SFT → DPO | SFT → RLHF | SFT → SAC | SFT → SimPO | SFT → ORPO | SFT → IPO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1.2282 | 1.1937 | 1.1999 | 1.2290 | 1.2674 | 1.2745 | 1.2193 | 1.2141 | 1.2209 |
| DeepSeek-R1-1.5B | 1.7903 | 1.7462 | 1.7578 | 1.8676 | 1.7535 | 1.7346 | 1.8055 | 1.7658 | 1.8513 |
| Gemma-3-1B-IT | 1.4624 | 1.4452 | 1.4416 | 1.4807 | 1.4502 | 1.4726 | 1.4691 | 1.4591 | 1.4720 |
| Qwen3-4B | 1.1154 | 1.1212 | 1.1141 | 1.1089 | 1.1235 | 1.1221 | 1.0992 | 1.1236 | 1.1141 |
| Qwen3-8B | 1.1499 | 1.1323 | 1.1370 | 1.1421 | 1.1574 | 1.1602 | 1.1376 | 1.1343 | 1.1472 |

† 该次训练的 LoRA 权重未发生变化。

与单独 SFT 相比，24 组 Log Loss 下降，0 组持平，16 组上升。按四位小数统计。

### Qwen3-0.6B 学完 64 对的结果

各方法从同一份 SFT 权重重新训练 32 步，每对答案学一次。完整验证集包含前 32 条。只跑了一个随机种子，未使用留出测试集。

| 方法 | 前 32 条 Log Loss | 全部 256 条 Log Loss | 答对 | 预测平局次数 |
| :--- | ---: | ---: | ---: | ---: |
| SFT | 1.2282 | 1.2278 | 69/256 | 254 |
| SFT → DPO | 1.3633 | 1.3556 | 70/256 | 255 |
| SFT → SimPO | 1.2011 | 1.1972 | 70/256 | 245 |
| SFT → ORPO | 1.1769 | 1.1656 | 68/256 | 241 |
| SFT → IPO | 1.3266 | 1.3295 | 70/256 | 255 |

三类各给 1/3 概率时，Log Loss 为 **1.0986**。上表五组都高于这个值。ORPO 的损失下降，但答对数少了 1 条。它预测了 241 次平局，实际只有 69 次。输入上限为 256 个词元，218 条样本被截短。

## 验证与训练图表

蓝色从初始模型开始，绿色从 SFT 开始。Qwen3-0.6B 图的下半部分单列学完 64 对的结果。不同算法的训练损失量纲不同，请看各自的变化。点击图片可放大。

| 模型 | 验证 Log Loss | 训练曲线 |
| :--- | :---: | :---: |
| Qwen3-0.6B | [![Qwen3-0.6B 验证 Log Loss](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png)](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-0.6B 训练曲线](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png)](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png) |
| DeepSeek-R1-1.5B | [![DeepSeek-R1-1.5B 验证 Log Loss](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png) | [![DeepSeek-R1-1.5B 训练曲线](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png) |
| Gemma-3-1B-IT | [![Gemma-3-1B-IT 验证 Log Loss](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png)](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png) | [![Gemma-3-1B-IT 训练曲线](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png)](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-4B | [![Qwen3-4B 验证 Log Loss](Qwen3-4B/Comparison/figures/matrix_model_comparison.png)](Qwen3-4B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-4B 训练曲线](Qwen3-4B/Comparison/figures/matrix_learning_curves.png)](Qwen3-4B/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-8B | [![Qwen3-8B 验证 Log Loss](Qwen3-8B/Comparison/figures/matrix_model_comparison.png)](Qwen3-8B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-8B 训练曲线](Qwen3-8B/Comparison/figures/matrix_learning_curves.png)](Qwen3-8B/Comparison/figures/matrix_learning_curves.png) |
