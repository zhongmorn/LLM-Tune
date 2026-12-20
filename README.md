# LLM-Tune

中文 · [English](README.en.md)

LLM-Tune 用 LoRA 做语言模型后训练，并在计算器调用、工具调用和人类偏好预测任务上评估。

## 目录

[目录结构](#目录结构) · [项目](#项目) · [数据集与实验结果](#数据集与实验结果) · [基座模型](#基座模型) · [微调方法](#微调方法) · [运行](#运行) · [许可证](#许可证)

## 目录结构

```text
LLM-Tune/
├── Datasets/            # 数据集与划分
├── Outputs/             # 实验结果与图表
├── Project/
│   └── LLM-Tune-Arena-RLHF/
├── LLM/
│   └── Models/         # 基座模型配置
├── Tune/
│   ├── RL/             # 强化学习与偏好优化
│   └── SL/
│       └── SFT/        # 监督微调
└── main.py             # 训练与评测入口
```

## 项目

Kaggle 人类偏好预测项目融合 Qwen3-4B 的 SFT 预测和 Qwen3-8B 的 RLHF 预测。截至 2026 年 11 月 26 日，项目在 LLM Classification Finetuning 比赛中排名 **第 70 名**。 [LLM-Tune-Arena-RLHF](Project/LLM-Tune-Arena-RLHF/README.md)

## 数据集与实验结果

五个模型、三个任务，每组比较 18 种设置，共 270 组验证结果。每个任务固定 64 条训练候选和前 32 条验证样本，比较初始模型、单独 SFT，以及从这两种起点分别训练的八种方法。

主表的 DPO、SimPO、ORPO、IPO 各更新 2 步，实际只学 **4 对答案**。另用 Qwen3-0.6B 做了 **64 对全学完** 的对照，并在全部验证题上复查。两组结果分开列在各数据集页面。

| 数据集 | 任务与指标 | 实验结果 | 来源 |
| :--- | :--- | :--- | :--- |
| [Calculator](Datasets/calculator/manifest.json) | 生成计算器调用，按验证通过题数评估 | [中文](Outputs/calculator/README.md) · [English](Outputs/calculator/README.en.md) | LLM-Tune 自建 |
| [ToolACE](Datasets/ToolACE/manifest.json) | 选择工具并填写参数，按验证通过题数评估 | [中文](Outputs/ToolACE/README.md) · [English](Outputs/ToolACE/README.en.md) | [Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) |
| [人类偏好预测](Datasets/human_preference/manifest.json) | 预测 A 胜、B 胜或平局，按验证 Log Loss 评估 | [中文](Outputs/human_preference/README.md) · [English](Outputs/human_preference/README.en.md) | [Kaggle LLM Classification Finetuning](https://www.kaggle.com/competitions/llm-classification-finetuning) |

### Qwen3-0.6B 学完 64 对后的完整验证结果

| 任务 | SFT | SFT → DPO | SFT → SimPO | SFT → ORPO | SFT → IPO |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Calculator ↑ | 58/64 | 58/64 | 58/64 | 62/64 | 58/64 |
| ToolACE ↑ | 72/100 | 69/100 | 72/100 | 76/100 | 69/100 |
| 偏好预测 Log Loss ↓ | 1.2278 | 1.3556 | 1.1972 | 1.1656 | 1.3295 |

各方法从 SFT 第 16 步开始，再训练 32 步，每步 2 对。ORPO 在两项工具任务上各改对 4 题，原本正确的题都保住了。偏好预测的 Log Loss 虽然下降，答对数却少了 1 条。五组损失均高于均匀分配概率的 1.0986。这里只用一个随机种子（42），结果来自验证集。

## 基座模型

| 模型 | 简介 | 来源 |
| :--- | :--- | :--- |
| [Qwen3-0.6B](LLM/Models/Qwen3-0.6B/model.json) | 千问 Qwen3 系列的 0.6B 语言模型 | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) |
| [DeepSeek-R1-1.5B](LLM/Models/DeepSeek-R1-1.5B/model.json) | DeepSeek-R1 的 1.5B 推理蒸馏模型，底座是 Qwen2.5-Math-1.5B | [deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) |
| [Gemma-3-1B-IT](LLM/Models/Gemma-3-1B-IT/model.json) | Google Gemma 3 的 1B 文本指令模型 | [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it) |
| [Qwen3-4B](LLM/Models/Qwen3-4B/model.json) | 千问 Qwen3 系列的 4B 语言模型 | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) |
| [Qwen3-8B](LLM/Models/Qwen3-8B/model.json) | 千问 Qwen3 系列的 8B 语言模型 | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |

## 微调方法

以表格题 `44 + (-30)` 为例。SFT 学习标准调用 `add(44, -30)`。做偏好优化时，同一题还配一份错答 `subtract(44, -30)`。训练目标是让模型更倾向于正确调用。验证时只给题目，让模型自己生成完整的 JSON。

| 方法 | 怎么学 | 实现与参数 |
| :--- | :--- | :--- |
| [SFT](Tune/SL/SFT/train.py) | 模仿正确答案，逐个预测答案里的词元 | [配置](Tune/SL/SFT/Configs/) |
| [DPO](Tune/RL/DPO/train.py) | 对比训练前后的分差，让正确答案相对错答更占优 | [配置](Tune/RL/DPO/Configs/) |
| [SimPO](Tune/RL/SimPO/train.py) | 按回答长度取平均分，要求正确答案领先一定幅度 | [配置](Tune/RL/SimPO/Configs/) · [论文](https://arxiv.org/abs/2405.14734) |
| [ORPO](Tune/RL/ORPO/train.py) | 既模仿正确答案，又通过胜算比拉开正误答案的差距 | [配置](Tune/RL/ORPO/Configs/) · [论文](https://arxiv.org/abs/2403.07691) |
| [IPO](Tune/RL/IPO/train.py) | 给训练前后的分差变化设定目标，超过目标也会受罚 | [配置](Tune/RL/IPO/Configs/) · [论文](https://arxiv.org/abs/2310.12036) |
| [GRPO](Tune/RL/GRPO/train.py) | 同一题采样多份回答，用组内相对奖励更新策略 | [配置](Tune/RL/GRPO/Configs/) |
| [PPO](Tune/RL/PPO/train.py) | 用价值估计判断回答好坏，限制单次策略更新幅度 | [配置](Tune/RL/PPO/Configs/) |
| [RLHF](Tune/RL/RLHF/train.py) | 本项目先拟合奖励，再用奖励优化有限候选上的策略 | [目标函数](Tune/RL/RLHF/run/discrete_reward.py) |
| [SAC](Tune/RL/SAC/train.py) | 在有限候选上训练两个评分网络，兼顾奖励与探索 | [配置](Tune/RL/SAC/Configs/) |

SimPO、ORPO、IPO 各自的 `train.py` 定义损失函数和训练入口，共用 [配对规则](Tune/RL/DPO/run/pairs.py) 和 [训练循环](Tune/RL/DPO/run/core.py)。工具任务取回答部分的平均对数概率，含结束符。人类偏好任务比较人工标签和一个错误标签，平局记作 C。SimPO 和 ORPO 直接用当前模型打分，IPO 先缓存初始模型的分数。

### 公开模型怎么做后训练

| 团队 | 公开的训练流程 |
| :--- | :--- |
| [Qwen3](https://arxiv.org/html/2505.09388v1#S4) | 大模型先学推理示范，再做推理强化学习、思考模式融合和通用强化学习。0.6B、4B、8B 等小模型主要向大模型学习，这叫蒸馏。 |
| [DeepSeek-R1](https://arxiv.org/html/2501.12948v1#S2) | 先用少量示范起步，做推理强化学习，再筛出高质量答案做 SFT，最后做综合强化学习。论文里的 1.5B 蒸馏版只做了监督微调。 |
| [Gemma 3](https://arxiv.org/html/2503.19786v1#S3) | 用更大的指令模型做老师，再结合强化学习微调。 |
| [Ai2 Tülu 3](https://allenai.org/blog/tulu-3-405b) | SFT → DPO → 可验证奖励强化学习。数学题可以按答案判分，工具调用可以按执行结果或参数判分。 |

本项目把不同方法分开比较。每个“SFT → 方法”都从相同的 SFT 权重出发。这里的“基座”指下载后、尚未在本项目微调的模型，部分模型发布前已做过后训练。

## 运行

使用 Python 3.11 和支持 CUDA BF16 的 PyTorch。在项目根目录运行以下命令。第一条训练命令会评估初始模型、完成 SFT，再接着做 ORPO。后两条各自读取同一份 SFT 权重。

```bash
python -m pip install -r requirements.txt
python main.py --dataset calculator --model Qwen3-0.6B --algorithm ORPO
python main.py --dataset calculator --model Qwen3-0.6B --step 3 --algorithm SimPO
python main.py --dataset calculator --model Qwen3-0.6B --step 3 --algorithm IPO
```

- 将 `calculator` 换为 `ToolACE` 即可跑工具调用。人类偏好任务用 `human_preference`，需要在 `Datasets/human_preference/raw/` 放入 Kaggle 的 `train.csv` 和 `test.csv`。
- 在各算法的 `Configs/` 里按数据集改参数，例如 [SimPO 的 ToolACE 配置](Tune/RL/SimPO/Configs/ToolACE.json)。三种方法常规训练每步 4 对，Calculator 和人类偏好跑 24 步，ToolACE 跑 48 步。学习率为 `1e-5`，SimPO 用 β = 2、γ = 1，ORPO 和 IPO 用 β = 0.1。
- Qwen3-4B 和 8B 用 NF4 量化节省显存。常规 SFT 复用同任务的 0.6B 配置，每次送入 1 条，累积梯度后再更新。请单独指定新算法。这两个型号缺少 GRPO、PPO、DPO 的常规配置。
- 其余三款模型的 `--algorithm all` 依次运行 GRPO、PPO、DPO、SAC、SimPO、ORPO、IPO。工具任务用 `--step test --algorithm ORPO` 评估已训练模型的完整留出测试集。
- 本机保留两种起点的实验记录时，可用 `python main.py --step compare --dataset ToolACE --model Qwen3-0.6B` 重画图表。训练日志和权重只保存在本地。

## 许可证

第三方模型和数据集遵循各自的许可条款。项目自有代码采用 [MIT 许可证](LICENSE)。
