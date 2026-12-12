# ToolACE

中文 · [English](README.en.md)

模型根据用户请求从候选工具中选出一个工具，并生成 JSON 调用。校验器核对 JSON 结构、工具名和参数。工具名、参数名、参数值及其类型都与参考调用一致才算通过。 [评分代码](../../Datasets/ToolACE/task.py)

## 目录

[数据样例](#数据样例) · [实验结果](#实验结果) · [验证与训练图表](#验证与训练图表)

## 数据样例

样本包含用户请求 `request`、候选工具 `tools` 及参考调用 `target`。示例中的工具定义仅展示名称和必填参数。 [训练集](../../Datasets/ToolACE/train.jsonl) · [验证集](../../Datasets/ToolACE/val.jsonl)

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

## 实验结果

本轮使用同一批 64 条训练样本和 32 道验证题。SFT 更新 16 步，GRPO 和 PPO 各采样 2 轮，DPO 和 RLHF 各更新 2 步。Qwen3-4B 和 Qwen3-8B 的基座以 NF4 加载。评测种子为 42，每批 4 题，每题最多生成 128 token。Qwen3-8B 的两组 PPO 每批生成 2 个候选。

SAC 更新策略 2 步、评分器 64 步，熵权重 α = 0.02。只用训练集构造回放，每条包含标准调用和校验过的错误调用，奖励分别为 1 和 0。10 组 ToolACE 训练的两次更新中，正确候选的平均概率均至少为 99.9%。LoRA 权重的 L2 变化量为 0 到 1.33e-09。

### 独立微调

独立实验从各自的基座模型开始。GRPO、PPO、DPO、RLHF 和 SAC 共用该模型未训练的 LoRA 初始化，初始策略与基座一致。

| 模型 | 基座 | SFT | GRPO | PPO | DPO | RLHF | SAC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 17/32 | 23/32 | 18/32 | 17/32 | 17/32 | 17/32 | 17/32 |
| DeepSeek-R1-1.5B | 0/32 | 0/32 | 0/32† | 0/32† | 0/32 | 0/32 | 0/32 |
| Gemma-3-1B-IT | 1/32 | 16/32 | 1/32† | 1/32† | 0/32 | 1/32 | 1/32 |
| Qwen3-4B | 22/32 | 27/32 | 22/32 | 21/32 | 22/32 | 22/32 | 22/32 |
| Qwen3-8B | 23/32 | 29/32 | 23/32† | 23/32 | 23/32 | 23/32 | 23/32 |

### SFT 接续训练

每个组合都从该模型本轮的同一份 SFT 权重重新开始。两种起点下，同一模型同一算法使用相同的训练参数。RLHF 的奖励拟合使用校验器构造的正确与错误调用对。

| 模型 | SFT | SFT → GRPO | SFT → PPO | SFT → DPO | SFT → RLHF | SFT → SAC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 23/32 | 23/32† | 23/32 | 23/32 | 23/32 | 23/32 |
| DeepSeek-R1-1.5B | 0/32 | 0/32† | 0/32† | 0/32 | 0/32 | 0/32 |
| Gemma-3-1B-IT | 16/32 | 17/32 | 16/32 | 16/32 | 16/32 | 16/32 |
| Qwen3-4B | 27/32 | 27/32† | 26/32 | 27/32 | 27/32 | 27/32 |
| Qwen3-8B | 29/32 | 29/32† | 29/32 | 29/32 | 29/32† | 29/32† |

† 该次训练的 LoRA 权重未发生变化。

相比单独 SFT，接续训练中 1 组通过题数增加、23 组持平、1 组减少。

## 验证与训练图表

左图对比各方法从基座和从 SFT 起跑的验证通过率，横线标出基座和单独 SFT 的成绩。右图加入 SAC 策略损失和 Q 网络损失。两张 SAC 曲线图都显示两种起点各两次策略更新的记录。

| 模型 | 验证集通过率 | 训练曲线 |
| :--- | :---: | :---: |
| Qwen3-0.6B | [![Qwen3-0.6B 验证集通过率](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png)](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-0.6B 训练曲线](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png)](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png) |
| DeepSeek-R1-1.5B | [![DeepSeek-R1-1.5B 验证集通过率](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png) | [![DeepSeek-R1-1.5B 训练曲线](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png) |
| Gemma-3-1B-IT | [![Gemma-3-1B-IT 验证集通过率](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png)](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png) | [![Gemma-3-1B-IT 训练曲线](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png)](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-4B | [![Qwen3-4B 验证集通过率](Qwen3-4B/Comparison/figures/matrix_model_comparison.png)](Qwen3-4B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-4B 训练曲线](Qwen3-4B/Comparison/figures/matrix_learning_curves.png)](Qwen3-4B/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-8B | [![Qwen3-8B 验证集通过率](Qwen3-8B/Comparison/figures/matrix_model_comparison.png)](Qwen3-8B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-8B 训练曲线](Qwen3-8B/Comparison/figures/matrix_learning_curves.png)](Qwen3-8B/Comparison/figures/matrix_learning_curves.png) |
