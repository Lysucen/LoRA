# Part B 实验报告：Gemma 3 270M SVG 微调

## 1. 任务目标

根据《学生任务手册 Part B》，本任务需要完成以下内容：

- 使用给定数据对 Gemma 3 270M 进行 LoRA 微调；
- 使模型根据详细文本提示生成 SVG logo；
- 设计并说明 reward 函数；
- 比较微调模型和基座模型在验证集上的结果；
- 提交 LoRA adapter、评测结果和实验报告；
- 报告中需要说明相对基座模型的提升、可复现流程和失败原因分析。

## 2. 数据集

数据集目录为 `logo-detailed-prompt-main/`。

| 文件 | 用途 | 样本数 |
|---|---|---|
| `train.jsonl` | LoRA 微调 | 219 |
| `valid.jsonl` | 自评和对比 | 17 |

## 3. 方法和训练配置

本次使用 `transformers + PEFT` 框架在 ModelScope GPU Notebook 上完成 LoRA 微调。 配置如下：

| 项目 | 配置 |
|---|---|
| 基座模型 | Gemma 3 270M |
| 微调方法 | LoRA SFT |
| epoch | 20 |
| max length | 4096 |
| learning rate | 2e-4 |
| batch size | 1 |
| gradient accumulation steps | 4 |
| LoRA rank | 32 |
| LoRA alpha | 64 |
| LoRA dropout | 0.0 |
| target modules | `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj` |

训练完成后，将 adapter 保存为：

- `adapter/adapter_config.json`
- `adapter/adapter_model.safetensors`
- `adapter/training_summary.json`

其中 `adapter_model.safetensors` 是二进制权重文件。

## 4. Reward 设计

在 `student_kit/reward.py` 中实现了 reward 函数，reward 主要检查以下方面：

- 是否能提取完整的 `<svg>...</svg>`；
- SVG 是否能被 XML 解析；
- 是否包含合理的 `viewBox`；
- 是否包含基础矢量元素，例如 `path`、`circle`、`rect`、`line`、`polygon` 等；
- 颜色格式是否合理，颜色数量是否过少或过多；
- 坐标是否大致落在 256x256 画布附近；
- 是否出现明显退化输出，例如纯文本、过短输出、重复内容、外链、`script`、`foreignObject` 等；
- 是否粗略覆盖提示词中的形状关键词。

为了检查 reward 是否过于偏离任务，对验证集中的目标 SVG 做了评估。目标 SVG 的 reward 统计如下：

| 指标 | 数值 |
|---|---:|
| count | 17 |
| mean | 0.950988 |
| median | 0.953897 |
| min | 0.892167 |
| max | 0.986583 |

这个结果说明 reward 对验证集中的目标 SVG 基本给出高分，说明它至少能识别结构完整、格式正确的 SVG。

## 5. 调试过程

本次调试不是一次完成的，中间遇到了许多问题。

### 5.1 训练样本截断问题

模型经常生成很长但不闭合的 SVG，后续检查训练样本 token 长度时发现，`max_length` 对 SVG 学习影响很大：

| max length | 完整容纳训练样本数 |
|---|---:|
| 1024 | 55 / 219 |
| 2048 | 201 / 219 |
| 4096 | 219 / 219 |

如果大量 target 被截断，模型很难学到完整的 `</svg>` 闭合结构，因此配置使用 `max_length=4096`。

### 5.2 prompt mask 问题

先分别 tokenize `prompt + target` 和 `prompt`，再用 prompt token 数量做 label mask。这个方式在 tokenizer 边界上可能不严谨。后来改成显式拼接：

```python
prompt_ids = tokenizer(prompt, add_special_tokens=True)
target_ids = tokenizer(target, add_special_tokens=False)
full_ids = prompt_ids + target_ids
labels = [-100] * len(prompt_ids) + target_ids
```

这样可以更明确地只训练 target 部分，避免 prompt mask 边界不一致。

### 5.3 效果提升

解决完之前的问题之后，模型即使能训练完成，效果也比较差，甚至微调模型反而比基座模型差。
通过增加 LoRA 容量和训练强度,增强了微调效果：

- 将训练轮数提高到 `20`，让小数据集能被模型充分学习；
- 将 LoRA rank/alpha 提高到 `32/64`，增加 adapter 表达能力；
- 将 target modules 从少量注意力层扩展到 `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`；

## 6. 评测设置

最终评测使用 raw generation，没有使用 `--ensure-valid-svg` 之类的修复后处理。这样可以直接比较模型本身的输出能力。

提交的评测文件为：

- `base_predictions.jsonl`：基座模型在验证集上的生成结果；
- `tuned_predictions.jsonl`：微调模型在验证集上的生成结果；
- `results.json`：基座模型和微调模型的 reward 对比结果。

基座模型和微调模型使用相同验证集和相同评测脚本。

## 7. 实验结果

验证集上的 reward 结果如下：

| 模型 | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|
| Gemma 3 270M 基座模型 | 0.002941 | 0.000000 | 0.000000 | 0.050000 |
| LoRA 微调模型 | 0.298976 | 0.050000 | 0.000000 | 0.983529 |

平均 reward 提升为：

```text
+0.296035
```

结构检查结果如下：

| 模型 | 完整 `<svg>...</svg>` | XML 可解析 SVG |
|---|---:|---:|
| Gemma 3 270M 基座模型 | 1 / 17 | 0 / 17 |
| LoRA 微调模型 | 13 / 17 | 5 / 17 |

## 8. 结果分析

从结果看，微调后的模型主要提升在 SVG 结构上。基座模型经常输出长段描述文本、重复提示词，或者输出类似 `<svg ...>...</svg>` 的无效占位内容。微调后，模型更容易生成以 `<svg>` 开始、包含常见 SVG 元素的结果。

微调模型输出的 17 个结果中，只有 5 个可以通过 XML 解析，说明模型学到了 SVG 外形，但语法稳定性还不够。

分析问题原因以及改进：

- Gemma 3 270M 模型较小，对较长 XML/SVG 的稳定生成能力有限，考虑增加简单合法 SVG 样本，降低 SVG 复杂度；
- 训练集只有 219 条，容易过拟合到奇怪结构，考虑减少 epoch 或降低 learning rate；
- no-prefix raw generation 更能反映真实生成能力，但对格式错误很敏感，可以加入约束式生成或轻量修复，例如设置合适的停止条件、限制输出长度、增加 SVG 语法后处理；
- 当前 reward 对结构提升有效，但对视觉质量和语义匹配还不够，后续可以考虑增强；
- 在显存较大的前提下，考虑再次增加 LoRA 容量和训练强度。

## 9. 文件说明

- `adapter/`：最终 LoRA adapter；
- `report.md`：分析报告；
- `results.json`：自评结果；
- `train_config.yaml`：训练和生成配置；
- `reward.py`：reward 设计。

## 10. 结论

本次 LoRA 微调相对 Gemma 3 270M 基座模型有所提升，包括：

- reward mean 从 `0.002941` 提升到 `0.298976`；
- 完整 SVG 数量从 `1/17` 提升到 `13/17`；
- XML 可解析 SVG 数量从 `0/17` 提升到 `5/17`。

但微调模型仍然存在较多 SVG 语法错误和视觉质量问题。