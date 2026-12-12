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

本轮共 180 组评测。每个数据集用 64 条训练样本和 32 条验证样本。五个模型评估基座和 SFT，GRPO、PPO、DPO、RLHF、SAC 各从基座和同一份 SFT 权重起跑。

| 数据集 | 任务与指标 | 实验结果 | 来源 |
| :--- | :--- | :--- | :--- |
| [Calculator](Datasets/calculator/manifest.json) | 生成计算器调用，按验证通过题数评估 | [中文](Outputs/calculator/README.md) · [English](Outputs/calculator/README.en.md) | LLM-Tune 自建 |
| [ToolACE](Datasets/ToolACE/manifest.json) | 选择工具并填写参数，按验证通过题数评估 | [中文](Outputs/ToolACE/README.md) · [English](Outputs/ToolACE/README.en.md) | [Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) |
| [人类偏好预测](Datasets/human_preference/manifest.json) | 预测 A 胜、B 胜或平局，按验证 Log Loss 评估 | [中文](Outputs/human_preference/README.md) · [English](Outputs/human_preference/README.en.md) | [Kaggle LLM Classification Finetuning](https://www.kaggle.com/competitions/llm-classification-finetuning) |

## 基座模型

| 模型 | 简介 | 来源 |
| :--- | :--- | :--- |
| [Qwen3-0.6B](LLM/Models/Qwen3-0.6B/model.json) | 千问 Qwen3 系列的 0.6B 语言模型 | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) |
| [DeepSeek-R1-1.5B](LLM/Models/DeepSeek-R1-1.5B/model.json) | DeepSeek-R1 的 1.5B 推理蒸馏模型，底座是 Qwen2.5-Math-1.5B | [deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B) |
| [Gemma-3-1B-IT](LLM/Models/Gemma-3-1B-IT/model.json) | Google Gemma 3 的 1B 文本指令模型 | [google/gemma-3-1b-it](https://huggingface.co/google/gemma-3-1b-it) |
| [Qwen3-4B](LLM/Models/Qwen3-4B/model.json) | 千问 Qwen3 系列的 4B 语言模型 | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) |
| [Qwen3-8B](LLM/Models/Qwen3-8B/model.json) | 千问 Qwen3 系列的 8B 语言模型 | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |

## 微调方法

| 方法 | 所属模块 | 配置与代码 |
| :--- | :---: | :---: |
| [SFT](Tune/SL/SFT/train.py) | 监督学习 | [Configs](Tune/SL/SFT/Configs/) |
| [GRPO](Tune/RL/GRPO/train.py) | 强化学习 | [Configs](Tune/RL/GRPO/Configs/) |
| [PPO](Tune/RL/PPO/train.py) | 强化学习 | [Configs](Tune/RL/PPO/Configs/) |
| [DPO](Tune/RL/DPO/train.py) | 强化学习 | [Configs](Tune/RL/DPO/Configs/) |
| [RLHF](Tune/RL/RLHF/train.py) | 强化学习 | [策略优化目标](Tune/RL/RLHF/run/discrete_reward.py) |
| [SAC](Tune/RL/SAC/train.py) | 离散强化学习 | [Configs](Tune/RL/SAC/Configs/) |

## 运行

使用 Python 3.11 和支持 CUDA BF16 的 PyTorch。以下命令运行 Qwen3-0.6B 的 Calculator 实验，并评估留出测试集。

```bash
python -m pip install -r requirements.txt
python main.py --dataset calculator --model Qwen3-0.6B --algorithm DPO
python main.py --dataset calculator --model Qwen3-0.6B --step test --algorithm DPO
```

运行 ToolACE 时将数据集换成 `ToolACE`。已有基座评估和 SFT 权重时，可用 `--step 3 --algorithm DPO` 继续训练。`--algorithm all` 运行 GRPO、PPO、DPO 和 SAC。用 `--step 3 --algorithm SAC` 从已完成的 SFT 权重接着跑 SAC。

## 许可证

第三方模型和数据集遵循各自的许可条款。项目自有代码采用 [MIT 许可证](LICENSE)。
