# Calculator

中文 · [English](README.en.md)

模型根据算术题或表格题生成计算器调用。校验器检查 JSON 格式、工具名、运算名、操作数及其顺序，执行结果也要与标准答案一致。 [评分代码](../../Datasets/calculator/task.py)

## 目录

[数据样例](#数据样例) · [实验结果](#实验结果) · [验证与训练图表](#验证与训练图表)

## 数据样例

模型根据 `prompt` 生成计算器调用。样本中的 `target` 是标准调用，`answer` 是标准答案。 [训练集](../../Datasets/calculator/train.jsonl) · [验证集](../../Datasets/calculator/val.jsonl)

```json
{
  "prompt": "Choose the tool call for 79 * -33. Use operands in this order.",
  "target": {"tool": "calculate", "op": "multiply", "args": [79, -33]},
  "answer": -2607
}
```

## 实验结果

每个模型使用相同的 64 条训练候选和前 32 条验证样本。SFT 更新 16 步，GRPO 和 PPO 各采样 2 轮，DPO 和 RLHF 各更新 2 步。Qwen3-4B 和 Qwen3-8B 的基座以 NF4 加载。评测种子为 42，每批 4 题，每题最多生成 128 token。

DPO、SimPO、ORPO、IPO 都用相同的 4 对样本更新 2 步，学习率为 `1e-5`。每对包括标准调用和一条经校验器判错的调用。

SAC 更新策略 2 步、评分器 64 步，熵权重 α = 0.02。只用训练集构造回放，每条包含标准调用和校验过的错误调用，奖励分别为 1 和 0。

### 独立微调

各方法从同一模型的未训练 LoRA 权重开始。

| 模型 | 基座 | SFT | GRPO | PPO | DPO | RLHF | SAC | SimPO | ORPO | IPO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 1/32 | 30/32 | 1/32† | 1/32† | 1/32 | 1/32 | 1/32 | 1/32 | 2/32 | 1/32 |
| DeepSeek-R1-1.5B | 0/32 | 4/32 | 0/32† | 0/32† | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 |
| Gemma-3-1B-IT | 9/32 | 20/32 | 9/32† | 8/32 | 9/32 | 8/32 | 8/32 | 9/32 | 10/32 | 8/32 |
| Qwen3-4B | 30/32 | 29/32 | 30/32 | 30/32 | 30/32 | 30/32 | 30/32 | 30/32 | 30/32 | 30/32 |
| Qwen3-8B | 32/32 | 32/32 | 32/32† | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 |

### SFT 接续训练

下表各列分别从同一模型的第 16 步 SFT 权重出发。

| 模型 | SFT | SFT → GRPO | SFT → PPO | SFT → DPO | SFT → RLHF | SFT → SAC | SFT → SimPO | SFT → ORPO | SFT → IPO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 30/32 | 30/32† | 31/32 | 30/32 | 30/32 | 30/32 | 30/32 | 30/32 | 30/32 |
| DeepSeek-R1-1.5B | 4/32 | 4/32 | 5/32 | 4/32 | 4/32 | 4/32 | 4/32 | 4/32 | 4/32 |
| Gemma-3-1B-IT | 20/32 | 20/32† | 20/32 | 20/32 | 20/32 | 20/32 | 20/32 | 20/32 | 20/32 |
| Qwen3-4B | 29/32 | 29/32† | 29/32 | 29/32 | 29/32 | 29/32 | 29/32 | 29/32 | 29/32 |
| Qwen3-8B | 32/32 | 32/32† | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 | 32/32 |

† 该次训练的 LoRA 权重未发生变化。

与单独 SFT 相比，2 组通过数增加，38 组持平，0 组减少。

Qwen3-8B 的初始模型和 SFT 都已通过 32/32 题。这组题无法再测出通过率提升。

### Qwen3-0.6B 学完 64 对的结果

各方法从同一份 SFT 权重重新训练 32 步，每对答案学一次。完整验证集包含前 32 条。只跑了一个随机种子，未使用留出测试集。

| 方法 | 前 32 题 | 完整验证集 | 比 SFT 改对 | 比 SFT 改错 |
| :--- | ---: | ---: | ---: | ---: |
| SFT | 30/32 | 58/64 | — | — |
| SFT → DPO | 29/32 | 58/64 | 1 | 1 |
| SFT → SimPO | 29/32 | 58/64 | 1 | 1 |
| SFT → ORPO | 31/32 | 62/64 | 4 | 0 |
| SFT → IPO | 29/32 | 58/64 | 1 | 1 |

题目 `-13 - 24` 中，SFT 给计算器传了 `[-13, -24]`，ORPO 改成了正确的 `[-13, 24]`。另外三种方法各修正了一道表格取数题，也都把 `69 + 59` 的合法操作 `add` 改成了工具不支持的 `sum`。

## 验证与训练图表

蓝色从初始模型开始，绿色从 SFT 开始。Qwen3-0.6B 图的下半部分单列学完 64 对的结果。不同算法的训练损失量纲不同，请看各自的变化。点击图片可放大。

| 模型 | 验证集通过率 | 训练曲线 |
| :--- | :---: | :---: |
| Qwen3-0.6B | [![Qwen3-0.6B 验证集通过率](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png)](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-0.6B 训练曲线](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png)](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png) |
| DeepSeek-R1-1.5B | [![DeepSeek-R1-1.5B 验证集通过率](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png) | [![DeepSeek-R1-1.5B 训练曲线](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png) |
| Gemma-3-1B-IT | [![Gemma-3-1B-IT 验证集通过率](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png)](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png) | [![Gemma-3-1B-IT 训练曲线](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png)](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-4B | [![Qwen3-4B 验证集通过率](Qwen3-4B/Comparison/figures/matrix_model_comparison.png)](Qwen3-4B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-4B 训练曲线](Qwen3-4B/Comparison/figures/matrix_learning_curves.png)](Qwen3-4B/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-8B | [![Qwen3-8B 验证集通过率](Qwen3-8B/Comparison/figures/matrix_model_comparison.png)](Qwen3-8B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-8B 训练曲线](Qwen3-8B/Comparison/figures/matrix_learning_curves.png)](Qwen3-8B/Comparison/figures/matrix_learning_curves.png) |
