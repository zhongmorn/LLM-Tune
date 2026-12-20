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

每个模型使用相同的 64 条训练候选和前 32 条验证样本。SFT 更新 16 步，GRPO 和 PPO 各采样 2 轮，DPO 和 RLHF 各更新 2 步。Qwen3-4B 和 Qwen3-8B 的基座以 NF4 加载。评测种子为 42，每批 4 题，每题最多生成 128 token。Qwen3-8B 的两组 PPO 每批生成 2 个候选。

DPO、SimPO、ORPO、IPO 都用相同的 4 对样本更新 2 步，学习率为 `1e-5`。每对包括标准调用和一条经校验器判错的调用。Qwen3-8B 的三种新方法每次读 1 对，累计 2 对更新一次。

SAC 更新策略 2 步、评分器 64 步，熵权重 α = 0.02。只用训练集构造回放，每条包含标准调用和校验过的错误调用，奖励分别为 1 和 0。10 组 ToolACE 训练的两次更新中，正确候选的平均概率均至少为 99.9%。LoRA 权重的 L2 变化量为 0 到 1.33e-09。

### 独立微调

各方法从同一模型的未训练 LoRA 权重开始。

| 模型 | 基座 | SFT | GRPO | PPO | DPO | RLHF | SAC | SimPO | ORPO | IPO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 17/32 | 23/32 | 18/32 | 17/32 | 17/32 | 17/32 | 17/32 | 18/32 | 17/32 | 18/32 |
| DeepSeek-R1-1.5B | 0/32 | 0/32 | 0/32† | 0/32† | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 |
| Gemma-3-1B-IT | 1/32 | 16/32 | 1/32† | 1/32† | 0/32 | 1/32 | 1/32 | 1/32 | 1/32 | 1/32 |
| Qwen3-4B | 22/32 | 27/32 | 22/32 | 21/32 | 22/32 | 22/32 | 22/32 | 22/32 | 22/32 | 21/32 |
| Qwen3-8B | 23/32 | 29/32 | 23/32† | 23/32 | 23/32 | 23/32 | 23/32 | 23/32 | 23/32 | 23/32 |

### SFT 接续训练

下表各列分别从同一模型的第 16 步 SFT 权重出发。RLHF 用已判分的正误调用对拟合奖励。

| 模型 | SFT | SFT → GRPO | SFT → PPO | SFT → DPO | SFT → RLHF | SFT → SAC | SFT → SimPO | SFT → ORPO | SFT → IPO |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 23/32 | 23/32† | 23/32 | 23/32 | 23/32 | 23/32 | 23/32 | 24/32 | 23/32 |
| DeepSeek-R1-1.5B | 0/32 | 0/32† | 0/32† | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 | 0/32 |
| Gemma-3-1B-IT | 16/32 | 17/32 | 16/32 | 16/32 | 16/32 | 16/32 | 15/32 | 16/32 | 17/32 |
| Qwen3-4B | 27/32 | 27/32† | 26/32 | 27/32 | 27/32 | 27/32 | 26/32 | 26/32 | 26/32 |
| Qwen3-8B | 29/32 | 29/32† | 29/32 | 29/32 | 29/32† | 29/32† | 29/32 | 29/32 | 29/32 |

† 该次训练的 LoRA 权重未发生变化。

与单独 SFT 相比，3 组通过数增加，32 组持平，5 组减少。

DeepSeek-R1-1.5B 从 SFT 接续 SimPO、ORPO、IPO 都是 0/32。每组有 31 条输出无法解析为 JSON，30 条达到 128 个词元的生成上限。

### Qwen3-0.6B 学完 64 对的结果

各方法从同一份 SFT 权重重新训练 32 步，每对答案学一次。完整验证集包含前 32 条。只跑了一个随机种子，未使用留出测试集。

| 方法 | 前 32 题 | 完整验证集 | 比 SFT 改对 | 比 SFT 改错 |
| :--- | ---: | ---: | ---: | ---: |
| SFT | 23/32 | 72/100 | — | — |
| SFT → DPO | 23/32 | 69/100 | 1 | 4 |
| SFT → SimPO | 23/32 | 72/100 | 0 | 0 |
| SFT → ORPO | 26/32 | 76/100 | 4 | 0 |
| SFT → IPO | 22/32 | 69/100 | 1 | 4 |

用户要看 Reddit 过去一周的热门帖子，SFT 多填了 `cursor: "next"`，ORPO 去掉后答对了。另一题只要一个七个字母的单词，IPO 多填了 `category: "general"`，原本答对的题变成了错题。完整 100 题中，ORPO 的 JSON 格式错误从 5 次降到 1 次，参数错误仍有 21 次。

64 条训练错答里，51 条带有 `_incorrect` 后缀。五个 SFT 模型在前 32 题中都没有这样写。下一轮可用模型在训练题中实际填错的参数替换这类错答。

## 验证与训练图表

蓝色从初始模型开始，绿色从 SFT 开始。Qwen3-0.6B 图的下半部分单列学完 64 对的结果。不同算法的训练损失量纲不同，请看各自的变化。点击图片可放大。

| 模型 | 验证集通过率 | 训练曲线 |
| :--- | :---: | :---: |
| Qwen3-0.6B | [![Qwen3-0.6B 验证集通过率](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png)](Qwen3-0.6B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-0.6B 训练曲线](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png)](Qwen3-0.6B/Comparison/figures/matrix_learning_curves.png) |
| DeepSeek-R1-1.5B | [![DeepSeek-R1-1.5B 验证集通过率](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_model_comparison.png) | [![DeepSeek-R1-1.5B 训练曲线](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png)](DeepSeek-R1-1.5B/Comparison/figures/matrix_learning_curves.png) |
| Gemma-3-1B-IT | [![Gemma-3-1B-IT 验证集通过率](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png)](Gemma-3-1B-IT/Comparison/figures/matrix_model_comparison.png) | [![Gemma-3-1B-IT 训练曲线](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png)](Gemma-3-1B-IT/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-4B | [![Qwen3-4B 验证集通过率](Qwen3-4B/Comparison/figures/matrix_model_comparison.png)](Qwen3-4B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-4B 训练曲线](Qwen3-4B/Comparison/figures/matrix_learning_curves.png)](Qwen3-4B/Comparison/figures/matrix_learning_curves.png) |
| Qwen3-8B | [![Qwen3-8B 验证集通过率](Qwen3-8B/Comparison/figures/matrix_model_comparison.png)](Qwen3-8B/Comparison/figures/matrix_model_comparison.png) | [![Qwen3-8B 训练曲线](Qwen3-8B/Comparison/figures/matrix_learning_curves.png)](Qwen3-8B/Comparison/figures/matrix_learning_curves.png) |
