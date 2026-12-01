<div align="center">

# AstraTag

**用 DINOv3 整理本地图库，为一张图标记多个角色。**

Local desktop workbench for multi-label character & visual tagging powered by DINOv3 + LoRA.

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![PySide6](https://img.shields.io/badge/UI-PySide6-41CD52?logo=qt&logoColor=white)
![DINOv3 + LoRA](https://img.shields.io/badge/Model-DINOv3%20%2B%20LoRA-075FCC)
[![MIT License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

[界面预览](#界面预览) · [快速开始](#快速开始) · [端到端工作流](#端到端工作流闭环) · [训练与显存参考](#训练与模型选择) · [命令行](#常用命令行) · [项目文档](#项目文档)

</div>

AstraTag 是面向动漫、游戏、同人和其他角色图库的本地打标工作台。用桌面端导入、筛选和批量标注图片，用 DINOv3 给新图提出标签建议，再把人工复核的结果用于下一轮训练。SQLite 图库、训练和归档都在本机运行。虽以人物与角色分类为核心场景，底层多标签分类头同样适用于服装、动物、物件或画风等自定义图库打标。

- **一图多标**。同框角色可以分别打标。图库支持按标签交集或并集、来源、状态和 `SFW` / `NSFW` 分级筛选，批量标注可撤销。
- **保留原图和来源**。按文件字节的 SHA-256 识别同一图片，记录多个来源路径。可拖入文件或目录，也可以登记已有图库并原地读取图片。
- **从建议到归档**。模型按标签阈值生成建议，人工在 Output 中补标、纠错，再归档原图。已确认没有在册角色的图片可归入 `OUTOFTAG`。
- **按分组迭代模型**。支持冻结 DINOv3、LoRA 微调、复用已有 LoRA 和经验回放。每次训练可查看逐标签的校准结果、训练总结和模型版本。

## 界面预览

| 手动分类归档 | 训练与推理 |
| :---: | :---: |
| ![手动分类归档](docs/images/library-workspace.png) | ![训练与推理](docs/images/model-workspace.png) |
| 标签分组筛选、拼音索引、多标签一图同标、内容分级与批量编辑 | 分组选择、LoRA 微调与回放策略配置、统一模型切换与校准总结 |

## 快速开始

### 1. 安装并启动

需要 **Python 3.12+**。以下命令在仓库根目录运行，桌面端可在 Windows、Linux 或 macOS 上使用。训练支持 CPU 和 NVIDIA CUDA。使用 CPU 可先跑冻结主干基线，LoRA 微调建议使用 CUDA。

```bash
uv sync --extra gui --extra training
uv run --no-sync python -m astratag.gui
```

使用虚拟环境中的 `pip` 时，可改用 `python -m pip install -e ".[gui,training]"` 安装，再运行 `python -m astratag.gui` 或 `python astratag_gui.py`。只需要导入、筛选和手工标注时，安装 `gui` extra 即可。

> [!TIP]
> Windows 下直接从默认 PyPI 安装往往会拿到 CPU 版 PyTorch。如果使用 NVIDIA 显卡训练，请按显卡驱动和系统环境安装对应的 [PyTorch CUDA 构建](https://pytorch.org/get-started/locally/)。

### 2. 准备 DINOv3 权重

首次训练或推理前，打开「设置与日志」中的「预训练主干 (DINOv3)」。默认优先选择本地已缓存的 ViT-L，找不到时选择 ViT-B。

| 加载方式 | 操作 |
| --- | --- |
| 在线下载 | 登录 Hugging Face，申请 [ViT-B](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m) 或 [ViT-L](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) 的访问权限。在虚拟环境中运行 `uv run hf auth login`（或激活环境后运行 `hf auth login`），也可直接设置环境变量 `HF_TOKEN`，填入对应模型 ID，并开启在线下载。 |
| 离线加载 | 在「预训练主干 (DINOv3)」中选择完整的本地模型目录，关闭在线下载。 |

### 3. 建立第一批标注

1. 进入「手动分类归档」，拖入一小批代表性图片，建立作品分组和角色标签，为同框图标记所有出现的在册角色。
2. 把同底图的表情、服装或裁剪差分绑定到同一**作品组**（`group_id`），让这些图片进入同一个数据划分。标签分组用于组织角色，作品组用于约束样本划分。
3. 在「训练与推理」选择标签分组，点击「检查训练样本」。从有独立作品正例和易混负例的分组开始，选择「更新统一模型」建立第一版模型。已有兼容的已注册模型时，可用「从已有模型接入」。
4. 将一小批新图放入 `input/`，选择「统一模型（当前版本）」并点击「推理 Input」。到「手动分类归档」按来源选择 **Output**，检查结果并归档。

## 端到端工作流闭环

```mermaid
flowchart TD
    accTitle: AstraTag tagging and training workflow
    accDescr: Review predictions, archive confirmed images, and use the updated model for the next batch.
    Input["准备 Input"] --> Predict["批量推理"]
    Predict --> Review["Output 人工复核"]
    Review --> Archive["归档原图 / OUTOFTAG"]
    Archive --> Train["训练与阈值校准"]
    Train --> Model["已激活的统一模型"]
    Model -.->|用于下一批推理| Predict
```

虚线表示**已激活的模型用于下一批推理**。每批图经人工复核后，新增标注可以进入下一轮训练。

| 阶段 | 数据怎样流转 |
| --- | --- |
| 准备 Input | 把待处理图片放入 `input/`，或从外部图池洗牌补图。临时目录也可以直接作为推理来源。 |
| 批量推理 | 使用当前统一模型或指定版本，将推理结果和标签建议写入图库的 Output 复核队列。未命中阈值的图片也会进入队列。 |
| 人工复核 | 核对并修正全部角色标签。没有有效标签的图片留在 Output。确认没有在册角色时可标为 `OUTOFTAG`。 |
| 归档 | 带角色标签的图按主导分组保存原图，图库保留全部标签。`OUTOFTAG` 会转为长边不超过 512 px 的 WebP，也可为角色训练提供负例。 |
| 训练与校准 | 训练读取符合条件的已标注样本，按作品组划分，并用独立校准集给各标签设定自动打标阈值。更新成功的统一模型用于下一批推理。 |

> [!IMPORTANT]
> 归档校验通过后，会清理默认 Input 中字节相同的副本，也可能清理临时推理目录中已登记的同字节源文件。若要保留原目录布局，请用副本做推理和归档。另请留意，「洗牌补图」会在默认 Input 和图池之间移动顶层 JPG / PNG，并移除同名且 SHA-256 相同的重复文件。

## 桌面操作与快捷键

| 任务 | 操作路径 |
| --- | --- |
| 导入与打标 | 在「手动分类归档」中拖入图片或目录。切到「打标」，选择分组并新建标签。双击缩略图可打开「图片预览与标注」。 |
| 批量修改 | 多选图片后点「批量编辑…」，可增删标签、修改分级，或把同底图的差分分配到同一作品组。批量标注改错时，点工具栏的「撤销」。 |
| 复核与归档 | 在「训练与推理 → 推理」点「查看 Output」。双击图片检查、补标或驳回建议，选中图片后点「归档所选」。 |
| 检查训练样本 | 在「训练与推理 → 训练」选中标签分组，点「检查训练样本」。运行训练后，可切换查看「运行日志」和「训练总结」。 |

| 操作 | 效果 |
| --- | --- |
| `Shift` + 单击缩略图 | 从上次选择位置连续多选。 |
| `Ctrl` + 单击缩略图，或中键单击 | 切换单张图片的选中状态。 |
| `Ctrl` + 滚轮 | 缩放缩略图或预览图。放大预览后可按住左键拖动。 |
| 筛选模式下单击 / 双击角色标签 | 单击只看该角色是唯一标签的图片。双击查看包含该角色的图片，可继续组合多个标签。 |
| 打标模式下中键 / 双击目标标签 | 中键追加标签。双击用目标标签替换所选图片已有的正标签。 |
| `Ctrl+Tab` / `Ctrl+Shift+Tab` | 切到下一个 / 上一个角色筛选项。 |
| `F2` | 重命名当前选中的标签分组。 |
| `Ctrl+S` | 在预览窗口保存当前标注。 |
| `Ctrl+Enter` | 在预览窗口确认并归档当前图片，进入下一张。 |
| 双击 `SFW` / `NSFW` | 为所选图片批量设置内容分级。 |

## 训练与模型选择

DINOv3 以等比补边的整图为输入，拼接 CLS、Patch 均值和 Patch 最大值特征。多标签分类头同时使用类别原型相似度和线性分数，允许同一张图命中多个角色。

| 训练强度 | 适合什么时候用 |
| --- | --- |
| 冻结主干 | 首次验证数据是否可训，或在 CPU 上建立分类头基线。 |
| LoRA 8 层 | 日常使用 CUDA 更新模型，微调 DINOv3 最后 8 层。 |
| LoRA 12 层 | 增加可训练层数，用于对照实验。 |
| 复用已有 LoRA | 有兼容的 LoRA 模型时，复用主干权重并只训练分类头。 |

- **样本覆盖**。检查每个标签在训练集和验证集里的正负作品组数。为容易混淆的角色、多角色同框和已有模型常漏标的图片补充标注。
- **看懂 95%**。默认 95% 是每个标签在校准集上的观测精确率目标。证据不足或未达标的标签可留待人工处理。用独立图片复核实际误标和漏标。
- **更新已有模型**。可为已达标标签设置经验回放比例，优先纳入人工修正和近期归档的图片，同时保留历史样本。
- **定位本轮变化**。训练总结 `summary.md` 和 `report.json` 可查看标签是否更新、哪些标签缺少样本，以及阈值校准结果。需要对照时，可在推理页选择仍保留的历史版本。

### 训练显存参考

下表为 NVIDIA CUDA 环境的保守试跑起点（并非逐卡压测基准），实际峰值显存取决于主干、分辨率、批量和训练层数。小显存设备可在「设置与日志」中显式选择 ViT-B。

| 显存容量 | 首轮可试配置 | 分辨率 | 训练批量 |
| --- | --- | --- | --- |
| 8 GB 左右 | ViT-B 冻结主干，跑通后试 LoRA 8 层 | 224 px | 1，稳定后试 2 |
| 12–16 GB | ViT-B + LoRA 8 层 | 320 px | 2，稳定后试 4 |
| 24 GB 及以上 | ViT-L + LoRA 8 层 | 384 px | 1–2，按实测上调 |

先用「独立训练」跑完一轮，覆盖训练、验证和校准三个阶段。可另开终端采样整卡显存占用。

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv -lms 500
```

- **训练时显存不足**：先减小批量，再降低分辨率或切换到冻结主干。CLI 可用 `--grad-accum` 在降低单步批量时维持有效批量。
- **验证或校准时显存不足**：当前 CUDA LoRA 实现按 `max(训练批量, 32)` 设置评估批量，剩余样本不足时按实际数量取批。训练批量已低于 32 时，优先降低分辨率或换用更小的主干。
- **续训时想换分辨率或主干**：兼容续训会继承已有模型的设置。可在「独立训练」中选择「从零开始（不使用底模）」试新配置。

## 常用命令行

以下示例使用示例分组 `example_series`。运行前替换为自己的分组和路径，原图映射参考 [示例配置](configs/legacy_label_maps/originals.example.json)。用 `uv` 安装时保留命令前的 `uv run --no-sync`，用已激活的 `pip` 虚拟环境时可直接从 `python` 开始运行。

```bash
# 原地登记原图，已有登记时可直接同步
uv run --no-sync python -m astratag.cli.workflow index-originals \
  --directory /path/to/datasets \
  --mapping configs/legacy_label_maps/originals.example.json
uv run --no-sync python -m astratag.cli.workflow sync-originals

# 检查标签的正负样本覆盖，训练并更新统一模型
uv run --no-sync python -m astratag.cli.multilabel review-status --namespace example_series
uv run --no-sync python -m astratag.cli.workflow train --group example_series --device auto

# 使用统一模型把默认 Input 中的新图加入 Output
uv run --no-sync python -m astratag.cli.workflow predict --model unified
```

推理可加 `--input-dir` 指定临时源目录，训练时可用 `--model-name` 指向预训练模型目录。训练和推理均支持 `--offline`。GUI 的自定义工作目录可通过 CLI 的 `--input-dir`、`--cache-root`、`--models-root` 等对应参数传入。完整选项见各子命令的 `--help`。

<details>
<summary>图库检查、备份与导出</summary>

```bash
uv run --no-sync python -m astratag.cli.library check
uv run --no-sync python -m astratag.cli.library backup /path/to/new_backup
uv run --no-sync python -m astratag.cli.library export /path/to/new_export --state archived
```

备份包含 SQLite 和图库引用的图像对象。模型权重及训练记录需单独备份。导出包含所选图片和 `labels.json`。备份和导出目标应是图库之外尚未创建的目录。

</details>

## 数据与文件位置

图库位置按优先级依次为 CLI 的 `--library PATH`（写在子命令前）、环境变量 `ASTRATAG_LIBRARY`、已初始化的 `datasets/library/`，最后是系统用户数据目录下的 `AstraTag/library/`。桌面设置保存在同一系统用户数据目录下的 `AstraTag/preferences.json`。

| 数据 | 默认位置 |
| --- | --- |
| 待推理图片 | `input/` |
| 已归档原图 | 已登记的原图目录，或 `datasets/archived/` |
| `OUTOFTAG` 图片 | `datasets/OUTOFTAG/` |
| 图像与特征缓存 | `cache/multilabel/` |
| 模型注册与训练记录 | `models/multilabel/` 和 `logs/multilabel-runs/` |

## 项目文档

- [多标签图库与训练操作手册](docs/multilabel_workflow.md) · 原图登记、桌面操作、旧缓存迁移和备份恢复。
- [角色多标签设计](docs/character-tagging/spec.md) · 数据、训练和多标签建议的设计规范。
- [评测协议](docs/character-tagging/evaluation.md) · 用独立作品检验标签精确率、召回率与复核成本。

<details>
<summary>源码入口与开发检查</summary>

| 路径 | 职责 |
| --- | --- |
| [`astratag/gui/`](astratag/gui/) | PySide6 桌面工作台 |
| [`astratag/library/`](astratag/library/) | SQLite 图库、标签事务、归档和 `OUTOFTAG` 压缩 |
| [`astratag/ml/`](astratag/ml/) | 图像编码、训练、校准、推理和模型注册 |
| [`astratag/cli/`](astratag/cli/) | 日常工作流、图库维护和快照诊断 |

```bash
uv sync --extra gui --extra training --extra dev
uv run --no-sync ruff check astratag tests astratag_gui.py
uv run --no-sync pytest
```

</details>
