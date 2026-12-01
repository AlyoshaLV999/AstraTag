"""Constants, training guide copy, and compact form widgets for ModelPage."""

from __future__ import annotations

import re
from collections.abc import Iterable

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QPaintEvent
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QStyle,
    QStyleOptionComboBox,
    QStyleOptionTabWidgetFrame,
    QStylePainter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

LOG_LINE_LIMIT = 2000
REPORT_BYTE_LIMIT = 2 * 1024 * 1024
_ANSI_CONTROL = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
STOP_GRACE_MS = 3000
DEVICES = (("自动", "auto"), ("GPU · CUDA", "cuda"), ("CPU", "cpu"))
TRAIN_STRENGTHS = (
    ("深度微调 · LoRA 8层（推荐）", "auto"),
    ("极限微调 · LoRA 12层", 12),
    ("复用已有 LoRA · 极速精修分类头", "reuse_lora"),
    ("快速训练 · 冻结主干", 0),
)
READY_REPLAY_RATIOS = (
    ("全量巩固（100%）", 1.0),
    ("均衡回放（25%）", 0.25),
    ("推荐回放（20%）", 0.20),
    ("轻快回放（15%）", 0.15),
    ("极简回放（10%）", 0.10),
    ("仅训未达标（0%）", 0.0),
)
READY_REPLAY_MINS = (0, 10, 20, 30, 50)
READY_REPLAY_MAXS = (
    ("不限", 0),
    ("60 张", 60),
    ("100 张", 100),
    ("120 张", 120),
    ("150 张", 150),
    ("200 张", 200),
)
EARLY_STOPPING_CHOICES = (
    ("关闭", 0),
    ("连续 3 轮", 3),
    ("连续 5 轮", 5),
    ("连续 8 轮", 8),
)
DEFERRED_CALIBRATION_CHOICES = (
    ("每轮即时校准（实时保存最佳）", False),
    ("延迟最终校准（省时）", True),
)
REALTIME_REGISTER_CHOICES = (
    ("开启（实时更新统一模型）", True),
    ("关闭（仅训练结束后更新）", False),
)
KEEP_MODEL_CHOICES = (
    ("保留最新 3 个", 3),
    ("保留最新 1 个", 1),
    ("保留最新 5 个", 5),
    ("保留最新 10 个", 10),
    ("全部保留", 0),
)
RESOLUTIONS = (224, 256, 320, 384, 448, 512)
BATCH_SIZES = (1, 2, 4, 8, 12, 16, 24, 32, 64)

TRAINING_GUIDE_MARKDOWN = """# 训练方案与效率优化说明

本页面汇总了所有可用的训练强度与效率优化策略，你可以根据「**平时快速补标**」「**常规增量巩固**」「**全量满血重训**」等不同场景自由搭配测试。

---

## 一、四种「训练强度」对比

| 训练强度 | 预计耗时（参考） | 精度表现 | 核心原理与适用场景 |
| :--- | :---: | :---: | :--- |
| **深度微调 · LoRA 8层（推荐）** | 全量约 2h / 回放约 35~45m | ★★★★★ | 对 DINOv3 最后 8 层注入低秩适配器（`r=16, alpha=32`），兼顾显存、速度与二次元细粒度特征学习，是**主力精训首选**。 |
| **极限微调 · LoRA 12层** | 比 8 层多约 40% | ★★★★★ | 解冻更深层注意力与 MLP，适合大规模新增画风/分组且不计耗时时压榨极限精度。 |
| **复用已有 LoRA · 极速精修分类头** *(方案 B)* | **约 1~2 分钟** | ★★★★☆ | 锁死当前统一模型里已经训好的 LoRA 主干权重并复用特征缓存，**只训练多标签分类头**；对已达标角色零遗忘风险，适合白天刚补了几十张新图想立刻上线推理。 |
| **快速训练 · 冻结主干** | 约 2~3 分钟 | ★★★☆☆ | 直接冻结原始 DINOv3 主干，仅训分类头，适合首次建库或无 GPU 时的快速基线测试。 |

---

## 二、达标标签（≥95%）动态回放策略 *(方案 A + 经验回放)*

在大图库中，往往有 **80%~90% 的训练图属于已经达到 ≥95% 校准精确率的成熟大户角色**。如果每次重训都全量反复跑这些图，算力开销极大；但若在 LoRA 模式下 100% 剔除它们，又会导致共享主干发生**灾难性遗忘**。

开启「**达标标签回放**」后（基于已有统一模型增量更新时生效）：
- **未达标 / 新增标签**：所有正样本 **100% 全量参与训练**，绝不漏图。
- **已达标（≥95%）标签**：每个 Epoch 按「**比例 + 保底/封顶**」从原图库里**优先纳入新归档与人工修正图，并搭配旧图随机锚点**，既大幅砍掉大户角色的冗余计算，又确保高价值新数据不被漏掉、旧风格不遗忘。
  - 计算公式：`每轮抽样数 = clamp(round(该标签训练图数 × 回放比例), 保底, 封顶)`。
  - **优先抽样策略**：相对上一版模型**新增归档或修改过标签的图**优先进入回放（其中**人工审查修正过的图**优先级最高，最多占本标签回放槽位的 75%），同时每轮至少保留 **25% 槽位从旧图库随机抽样**作为防遗忘锚点；若与上版相比无新增图，也会对最近一次归档批次适度倾斜（≤25% 槽位）。
  - 举例：大户角色 1,200 张图，按 **20% · 保底 20 · 封顶 120** 时，每轮只抽 120 张（新归档与人工修正图优先入选，其余从旧图随机轮换），15 轮下来既充分吸收最新修正数据，又几乎全图轮换巩固一遍，单轮算力直降约 **70%（提速 3× 以上）**。
- **模式档位说明**：
  - **`全量巩固（100%）`**：关闭回放裁剪，全量训练（适合首次建库或大版本满血重训）。
  - **`推荐回放（20%）` / `均衡回放（25%）`**：**日常增量 LoRA 微调最推荐**，兼顾 3× 提速与高精巩固。
  - **`轻快回放（15%）` / `极简回放（10%）`**：进一步压缩耗时，适合频繁微调测试。
  - **`仅训未达标（0%）`**：完全跳过纯达标角色图（仅保留未达标图与背景负样本）；**更建议搭配「复用已有 LoRA · 极速精修分类头」使用**，避免 LoRA 主干遗忘旧角色。

---

## 三、零损加速与模型管理 *(方案 C + 实时上线)*

1. **校准时机与实时上线**
   - **每轮即时校准 + 实时更新统一模型（默认开启）**：每次出现 `★ 新最佳` 时，立即完成原型校准、写入 `best.pt` 并**实时注册激活为当前统一模型**；即便你中途点击「停止任务」，此前已刷新的最佳模型也已经生效，随时可直接用于推理。
   - **延迟最终校准（省时）**：训练中途刷新最佳时仅轻量暂存权重，全部轮次结束后统一校准一次并上线，15～18 轮可省约 15～20 分钟（注意：若中途强制停止，需手动从 `latest.pt` 收尾）。
2. **续训底模与模型清理**
   - **续训底模**：可在「更新统一模型」或「独立训练」时自由指定从**当前统一模型**、**任意历史注册模型**接续训练，或选择 **从零开始**。
   - **保留最新模型**：训练上线后自动清理更早的冗余注册模型目录（始终保护当前激活的统一模型），默认保留最新 `3` 个，避免占用磁盘空间。
3. **自动早停（可选：连续 3 / 5 / 8 轮）**
   - 当验证集 `Val mAP` 连续 N 轮未刷新历史最高分时自动提前结束（LoRA 模式下会自动跳过前 2 轮预热期），避免后半程平台期空转。推荐设为 **「连续 5 轮」**。

---

## 四、不同场景的推荐参数配方

| 使用场景 | 训练强度 | 达标标签回放 | 轮数 / 批量 / 学习率 | 延迟校准 / 自动早停 |
| :--- | :--- | :--- | :--- | :--- |
| **白天快速补新图（分钟级）** | 复用已有 LoRA · 极速精修分类头 | 全量（100%）或 仅训未达标（0%） | `20` 轮 · 批量 `16` · LR `0.001` | 开启 / 连续 5 轮 |
| **日常增量巩固（~35 分钟，推荐）** | 深度微调 · LoRA 8层 | 推荐回放 `20%`（保底 `20` / 封顶 `120`） | `15` 轮 · 批量 `16` · LR `0.0006` | 开启 / 连续 5 轮 |
| **空闲全量满血重训（~2 小时）** | 深度微调 · LoRA 8层 | 全量巩固 `100%` | `15~18` 轮 · 批量 `16` · LR `0.0006` | 开启 / 关闭或 5 轮 |

> **小贴士**：
> - 使用 **LoRA 微调** 时，建议将所有常用主力分组一并勾选（避免共享主干偏向单一分组）。
> - `OUTOFTAG` 归档图即使**不勾选「未分组」**，也会自动作为全部角色的负样本参与训练与阈值校准，防止无关图误判。
"""


class _Choice(QComboBox):
    """Keep long registered names legible without stretching the form."""

    def paintEvent(self, event: QPaintEvent) -> None:
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        field = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox, option, QStyle.SubControl.SC_ComboBoxEditField, self
        )
        option.currentText = option.fontMetrics.elidedText(
            option.currentText, Qt.TextElideMode.ElideRight, field.width()
        )
        painter = QStylePainter(self)
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, option)
        painter.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, option)


class _TaskTabs(QTabWidget):
    """Fit the visible form and reserve the rest of the page for logs."""

    def sizeHint(self) -> QSize:
        return self.minimumSizeHint()

    def heightForWidth(self, width: int) -> int:
        form = self.currentWidget()
        if form is None:
            return super().heightForWidth(width)
        option = QStyleOptionTabWidgetFrame()
        self.initStyleOption(option)
        option.rect = QRect(0, 0, width, self.height())
        contents = self.style().subElementRect(
            QStyle.SubElement.SE_TabWidgetTabContents, option, self
        )
        minimum = form.minimumSizeHint().height()
        frame_height = self.minimumSizeHint().height() - minimum
        return frame_height + max(minimum, form.heightForWidth(contents.width()))


def _choice(
    caption: str, choices: Iterable[tuple[str, object]], default: object, *, width: int = 104
) -> QComboBox:
    control = _Choice()
    control.setAccessibleName(caption)
    control.setFixedWidth(width)
    for title, value in choices:
        control.addItem(title, value)
    control.setCurrentIndex(max(control.findData(default), 0))
    return control


def _numbers(caption: str, values: Iterable[int | float], default: float) -> QComboBox:
    return _choice(caption, ((str(value), value) for value in values), default)


def _field(text: str, widget: QWidget) -> QWidget:
    field = QWidget()
    layout = QVBoxLayout(field)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    label = QLabel(text)
    label.setBuddy(widget)
    layout.addWidget(label)
    layout.addWidget(widget)
    return field


def _row(layout: QVBoxLayout, *widgets: QWidget) -> None:
    row = QHBoxLayout()
    row.setSpacing(12)
    for widget in widgets:
        row.addWidget(widget, alignment=Qt.AlignmentFlag.AlignTop)
    row.addStretch()
    layout.addLayout(row)


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("secondaryLabel")
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    return label
