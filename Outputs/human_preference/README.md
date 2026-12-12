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

本轮使用同一批 64 条训练样本和 32 条验证样本。SFT 更新 16 步，GRPO、PPO、DPO 和 RLHF 各更新 2 步。GRPO 和 PPO 每条提示采样 8 个标签。Qwen3-4B 和 Qwen3-8B 的基座以 NF4 加载。训练种子为 42，输入上限为 256 token，评测每批 4 条。

SAC 更新策略 2 步、评分器 64 步，熵权重 α = 0.02。只用训练集构造回放，每条包含 A、B、C 三个标签，人工标签的奖励为 1，其余为 0。

### 独立微调

独立实验从各自的基座模型开始。GRPO、PPO、DPO、RLHF 和 SAC 共用该模型未训练的 LoRA 初始化，初始策略与基座一致。

| 模型 | 基座 | SFT | GRPO | PPO | DPO | RLHF | SAC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1.6142 | 1.2282 | 1.4983 | 1.4966 | 1.6157 | 1.6153 | 1.5478 |
| DeepSeek-R1-1.5B | 1.1154 | 1.7903 | 1.1215 | 1.1196 | 1.1065 | 1.1231 | 1.1254 |
| Gemma-3-1B-IT | 5.8774 | 1.4624 | 5.8276 | 5.9087 | 5.9528 | 5.8821 | 5.7899 |
| Qwen3-4B | 4.1623 | 1.1154 | 4.1623† | 3.9613 | 4.1794 | 4.1115 | 4.1443 |
| Qwen3-8B | 3.5806 | 1.1499 | 3.5806† | 3.4485 | 3.5456 | 3.5633 | 3.4920 |

### SFT 接续训练

每种组合都从该模型本轮的同一份 SFT 权重重新开始。两种起点下，同一模型同一算法使用相同的训练参数。RLHF 用训练样本的人工标签拟合奖励。

| 模型 | SFT | SFT → GRPO | SFT → PPO | SFT → DPO | SFT → RLHF | SFT → SAC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1.2282 | 1.1937 | 1.1999 | 1.2290 | 1.2674 | 1.2745 |
| DeepSeek-R1-1.5B | 1.7903 | 1.7462 | 1.7578 | 1.8676 | 1.7535 | 1.7346 |
| Gemma-3-1B-IT | 1.4624 | 1.4452 | 1.4416 | 1.4807 | 1.4502 | 1.4726 |
| Qwen3-4B | 1.1154 | 1.1212 | 1.1141 | 1.1089 | 1.1235 | 1.1221 |
| Qwen3-8B | 1.1499 | 1.1323 | 1.1370 | 1.1421 | 1.1574 | 1.1602 |

† 该次训练的 LoRA 权重未发生变化。

以四位小数比较，接续训练中 14 组 Log Loss 下降、0 组持平、11 组上升。

## 验证与训练图表

左图对比各方法从基座和从 SFT 起跑的验证 Log Loss，越低越好。横线标出基座和单独 SFT 的成绩。右图加入 SAC 策略损失和 Q 网络损失。两张 SAC 曲线图都显示两种起点各两次策略更新的记录。

| 模型 | 验证 Log Loss | 训练曲线 |
| :--- | :---: | :---: |
| Qwen3-0.6B | [![Qwen3-0.6B 验证 Log Loss](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png)](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-0.6B 训练曲线](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png)](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png) |
| DeepSeek-R1-1.5B | [![DeepSeek-R1-1.5B 验证 Log Loss](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png) | [![DeepSeek-R1-1.5B 训练曲线](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png) |
| Gemma-3-1B-IT | [![Gemma-3-1B-IT 验证 Log Loss](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png)](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png) | [![Gemma-3-1B-IT 训练曲线](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png)](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-4B | [![Qwen3-4B 验证 Log Loss](Qwen3-4B/Comparison/figures/matrix_model_comparison.png)](Qwen3-4B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-4B 训练曲线](Qwen3-4B/Comparison/figures/matrix_learning_curves.png)](Qwen3-4B/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-8B | [![Qwen3-8B 验证 Log Loss](Qwen3-8B/Comparison/figures/matrix_model_comparison.png)](Qwen3-8B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-8B 训练曲线](Qwen3-8B/Comparison/figures/matrix_learning_curves.png)](Qwen3-8B/Comparison/figures/matrix_learning_curves.png) |
