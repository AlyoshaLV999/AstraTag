"""Training run report serialization and Markdown summary generation."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from ..core.common import atomic_write_json
from .snapshot import Snapshot

LOG = logging.getLogger(__name__)


_STATUS_LABELS = {
    "ready": "可自动打标",
    "precision_or_coverage_target_unmet": "未达精度/覆盖阈值",
    "insufficient_calibration_support": "校准样本不足",
    "no_training_support": "样本过少未参训",
}

_OUTCOME_LABELS = {
    "added": "新增",
    "updated": "已更新",
    "retained": "沿用旧版",
    "not_selected": "本轮未选中",
    "unchanged_evidence": "样本无变化（沿用）",
    "retained_better_parent": "保留旧版（更优）",
    "retained_validation_regression": "保留旧版（防验证退化）",
    "retained_calibration_regression": "保留旧版（防校准退化）",
    "retained_no_validation": "保留旧版（无验证）",
    "insufficient_support": "暂缓（样本不足）",
    "insufficient_training_support": "暂缓（训练样本不足）",
    "insufficient_validation_support": "暂缓（验证样本不足）",
}


def _ap_grade(ap: float) -> str:
    """Map an AP score in [0, 1] to a plain-language Chinese quality grade."""
    if ap >= 0.90:
        return "优秀"
    if ap >= 0.80:
        return "良好"
    if ap >= 0.60:
        return "一般"
    return "较弱"


def _format_ap_cell(ap: float | None) -> str:
    if ap is None:
        return "—"
    return f"{ap * 100:.1f}% ({_ap_grade(ap)})"


def _extract_tag_counts(stats: Mapping[str, Any], tag_key: str) -> dict[str, int] | None:
    """Extract per-split positive image and work-group counts for a tag from snapshot stats."""
    found = False
    counts = {"train": 0, "val": 0, "calibration": 0, "test": 0}
    groups = {"train": 0, "val": 0, "calibration": 0, "test": 0}
    for split in ("train", "val", "calibration", "test"):
        entry = stats.get(split)
        if not isinstance(entry, Mapping):
            continue
        tags_map = entry.get("tags")
        if not isinstance(tags_map, Mapping):
            continue
        tag_entry = tags_map.get(tag_key)
        if not isinstance(tag_entry, Mapping):
            continue
        found = True
        counts[split] = int(tag_entry.get("positive", 0))
        groups[split] = int(tag_entry.get("positive_groups", 0))
    if not found:
        return None
    total = sum(counts.values())
    total_groups = sum(groups.values())
    return {
        **counts,
        "total": total,
        "total_groups": total_groups,
        "val_cal_groups": groups["val"] + groups["calibration"],
        "cal_groups": groups["calibration"],
    }


def _format_data_cell(
    counts: Mapping[str, int] | None, *, cal_positive: int, show_breakdown: bool
) -> str:
    if counts is None:
        return f"校准正例 {cal_positive} 张" if show_breakdown else "—"
    total = counts["total"]
    total_groups = counts["total_groups"]
    dup_heavy = total >= 10 and total_groups > 0 and total_groups < total * 0.6
    if show_breakdown:
        split_txt = f"训{counts['train']}/验{counts['val']}/校{counts['calibration']}"
        if dup_heavy:
            return f"{total} 张/{total_groups} 组 ({split_txt})"
        return f"{total} 张 ({split_txt})"
    if dup_heavy:
        return f"{total} 张/{total_groups} 组"
    return f"{total} 张"


def _format_val_perf(val_info: Mapping[str, Any], th: Mapping[str, Any]) -> str:
    """Format plain-language validation precision and recall, with calibration fallback."""
    prec = val_info.get("precision")
    rec = val_info.get("recall")
    if prec is None and rec is None:
        prec = th.get("best_precision")
        rec = th.get("best_recall")
    if isinstance(prec, (int, float)) and isinstance(rec, (int, float)):
        return f"精确率 {float(prec) * 100:.1f}% / 召回率 {float(rec) * 100:.1f}%"
    if prec is None and isinstance(rec, (int, float)) and float(rec) == 0.0:
        return "未命中（召回 0%）"
    return "—"


def _describe_attention_reason(
    status: str,
    th: Mapping[str, Any],
    *,
    target_precision: float,
    min_support: int,
    outcome: str | None,
) -> str:
    """Explain in plain Chinese why a tag did not qualify for automatic inference."""
    target_pct = f"{target_precision * 100:.0f}"
    pos_groups = th.get("positive_groups")
    cal_pos = int(th.get("positive", 0))
    max_covered = th.get("max_covered_groups")
    max_at_target = th.get("max_groups_at_target_precision")
    best_prec = th.get("best_precision")

    if status == "no_training_support":
        reason = "样本过少（未能同时分入训练集和验证集，未参与训练）"
    elif status == "insufficient_calibration_support":
        if isinstance(pos_groups, int):
            reason = f"校准样本不足（当前 {pos_groups} 组，需 ≥{min_support} 组）"
        else:
            reason = f"校准样本不足（校准正例 {cal_pos} 张，需 ≥{min_support} 组）"
    elif status == "precision_or_coverage_target_unmet":
        if isinstance(pos_groups, int) and pos_groups < min_support:
            reason = f"校准样本不足（验证+校准仅 {pos_groups} 组正例，需 ≥{min_support} 组）"
        elif isinstance(max_covered, int) and max_covered == 0:
            reason = "置信度过低/未过相似度门限（校准集无命中）"
        elif isinstance(max_at_target, int) and max_at_target > 0:
            if isinstance(best_prec, (int, float)):
                reason = (
                    f"高精度覆盖不足（≥{target_pct}% 精确率仅命中 {max_at_target}/{min_support} 组；"
                    f"覆盖达标时最高 {float(best_prec) * 100:.1f}%）"
                )
            else:
                reason = (
                    f"高精度覆盖不足（≥{target_pct}% 精确率仅命中 {max_at_target}/{min_support} 组）"
                )
        elif isinstance(best_prec, (int, float)):
            reason = (
                f"精确率未达标（覆盖达标时最高 {float(best_prec) * 100:.1f}%，需 ≥{target_pct}%）"
            )
        else:
            reason = _STATUS_LABELS.get(status, status)
    else:
        reason = _STATUS_LABELS.get(status, status)

    if outcome:
        reason = f"{reason}（{_OUTCOME_LABELS.get(outcome, outcome)}）"
    return reason


def _recommend_supplement(
    tag: Mapping[str, Any],
    status: str,
    th: Mapping[str, Any],
    counts: Mapping[str, int] | None,
    *,
    val_ap: float | None,
    min_support: int,
    eval_fraction: float,
) -> str:
    """Estimate actionable next steps and recommended sample additions for an unready tag."""
    pos_groups = th.get("positive_groups")
    if isinstance(pos_groups, int):
        eval_pos_groups = pos_groups
    elif counts is not None:
        eval_pos_groups = counts["val_cal_groups"]
    else:
        eval_pos_groups = int(th.get("positive", 0))

    dup_note = ""
    if (
        counts is not None
        and counts["total"] >= 12
        and counts["total_groups"] < counts["total"] * 0.6
        and eval_pos_groups < min_support
    ):
        dup_note = "（需不同作品，非同图变体）"

    is_out_of_tag = str(tag.get("name", "")).upper() == "OUTOFTAG" or tag.get("kind") == "other"
    if is_out_of_tag:
        if counts is not None:
            total = counts["total"]
            if total < 50:
                return f"建议补充约 +{50 - total} 张（多风格无关杂图，补至 ≥50 张）"
            return "样本已达标，建议补充多样化无关图或排查误标人物图"
        return "建议补充多风格无关杂图至 ≥50 张"

    if counts is None:
        cal_pos = int(th.get("positive", 0))
        if cal_pos < min_support:
            need = max(4, math.ceil((min_support - cal_pos) / eval_fraction))
            return f"建议补充约 +{need} 张（补足校准样本）"
        return "建议补充 15~30 张多样样本或排查错标"

    total = counts["total"]
    best_prec_raw = th.get("best_precision")
    strong = (val_ap is not None and val_ap >= 0.85) or (
        isinstance(best_prec_raw, (int, float)) and float(best_prec_raw) >= 0.90
    )
    close = (val_ap is not None and val_ap >= 0.85) or (
        isinstance(best_prec_raw, (int, float)) and float(best_prec_raw) >= 0.85
    )

    if status == "no_training_support" or total < 20:
        if strong:
            target = max(20, math.ceil((min_support + 1) / eval_fraction))
            need_cal = (
                math.ceil(max(0, min_support - eval_pos_groups) / eval_fraction)
                if eval_pos_groups < min_support
                else 0
            )
            need = max(4, target - total, need_cal)
            return f"建议补充约 +{need} 张（识别已好，补足样本量）{dup_note}"
        target = 20 if status == "no_training_support" else 30
        need = max(4, target - total)
        return f"建议补充约 +{need} 张（先补至约 {target} 张）{dup_note}"

    if total < 50:
        if eval_pos_groups < min_support:
            need = max(6, math.ceil((min_support - eval_pos_groups) / eval_fraction))
            return f"建议补充约 +{need} 张（补足校准组数）{dup_note}"
        if close:
            need = max(10, 50 - total)
            return f"建议补充约 +{need} 张（接近达标，补多样角度）"
        need = max(15, 60 - total)
        return f"建议补充约 +{need} 张（补至约 60 张并排查错标）"

    if eval_pos_groups < min_support:
        need = max(6, math.ceil((min_support - eval_pos_groups) / eval_fraction))
        return f"建议补充约 +{need} 张不同作品{dup_note}"
    if close:
        return "接近达标，优先排查错标/易混角色，或补 20~30 张难例"
    return "数据量已不低，优先排查错标/易混角色，或开启 LoRA 微调"


def _format_previous_comparison(
    artifact: Mapping[str, Any],
    previous_artifact: Mapping[str, Any],
    outcomes: Mapping[str, str] | None = None,
) -> list[str]:
    """Compare inference-readiness ('ready' status) transitions against the previous training run."""
    curr_tags: dict[int, Mapping[str, Any]] = {
        int(tag["id"]): tag for tag in artifact.get("tags", [])
    }
    prev_tags: dict[int, Mapping[str, Any]] = {
        int(tag["id"]): tag for tag in previous_artifact.get("tags", [])
    }
    curr_thresholds: Mapping[str, Mapping[str, Any]] = artifact.get("thresholds", {})
    prev_thresholds: Mapping[str, Mapping[str, Any]] = previous_artifact.get("thresholds", {})
    curr_per_tag: Mapping[str, Mapping[str, Any]] = artifact.get("validation", {}).get("per_tag", {})
    prev_per_tag: Mapping[str, Mapping[str, Any]] = previous_artifact.get("validation", {}).get(
        "per_tag", {}
    )

    curr_ready = {
        int(tag_id)
        for tag_id, th in curr_thresholds.items()
        if isinstance(th, Mapping) and th.get("status") == "ready"
    }
    prev_ready = {
        int(tag_id)
        for tag_id, th in prev_thresholds.items()
        if isinstance(th, Mapping) and th.get("status") == "ready"
    }

    unlocked_ids = curr_ready - prev_ready
    dropped_ids = (prev_ready & curr_tags.keys()) - curr_ready
    omitted_ready = prev_ready - curr_tags.keys()
    stayed_ready = len(curr_ready & prev_ready)

    curr_ap = artifact.get("validation", {}).get("macro_average_precision")
    prev_ap = previous_artifact.get("validation", {}).get("macro_average_precision")
    if isinstance(curr_ap, (int, float)) and isinstance(prev_ap, (int, float)):
        ap_delta = float(curr_ap) - float(prev_ap)
        ap_summary = (
            f"{float(prev_ap) * 100:.1f}% → **{float(curr_ap) * 100:.1f}%**"
            f"（`{ap_delta * 100:+.1f}%` · `{float(curr_ap):.4f}`）"
        )
    else:
        ap_summary = "—"

    ready_delta = len(curr_ready) - len(prev_ready)
    lines = [
        "",
        "## 与上次训练对比（仅汇报可推理状态变化）",
        "",
        "| 对比项 | 上次训练 → 本次训练 |",
        "| :--- | :--- |",
        (
            f"| 可推理标签数 | {len(prev_ready)} → **{len(curr_ready)}**（`{ready_delta:+d}`："
            f"新解锁 **+{len(unlocked_ids)}** · 跌出 **-{len(dropped_ids)}** · 保持稳定 {stayed_ready}） |"
        ),
        f"| 整体识别综合分 (Val mAP) | {ap_summary} |",
        "",
        (
            "> 仅汇报跨越「可自动打标/可推理门槛（ready）」的标签变化；"
            "持续保持可推理（如精确率 100%→95%）或持续未达标（如 AP 10%→20%）的微小波动不作汇报。"
        ),
    ]
    if omitted_ready:
        lines.append(
            f"> 注：另有 {len(omitted_ready)} 个上次可推理标签不在本轮训练分组范围内，未计入退化。"
        )

    def _ap_change(tag_id: int) -> str:
        key = str(tag_id)
        p_ap = prev_per_tag.get(key, {}).get("average_precision")
        c_ap = curr_per_tag.get(key, {}).get("average_precision")
        p_txt = f"{float(p_ap) * 100:.1f}%" if isinstance(p_ap, (int, float)) else "—"
        c_txt = f"{float(c_ap) * 100:.1f}%" if isinstance(c_ap, (int, float)) else "—"
        return f"{p_txt} → {c_txt}"

    if unlocked_ids:
        unlocked_rows: list[tuple[str, str, str, str, str, str]] = []
        for tag_id in unlocked_ids:
            tag = curr_tags.get(tag_id, {})
            key = str(tag_id)
            group = str(tag.get("namespace") or "未分组")
            name = str(tag.get("name", key))
            change_label = "未达标 → 可推理" if tag_id in prev_tags else "新增 → 可推理"
            th = curr_thresholds.get(key, {})
            obs_prec = th.get("observed_precision")
            prec_txt = f"{float(obs_prec) * 100:.1f}%" if isinstance(obs_prec, (int, float)) else "—"
            prob_th = th.get("threshold")
            prob_txt = f"{float(prob_th):.2f}" if isinstance(prob_th, (int, float)) else "—"
            unlocked_rows.append((group, name, change_label, _ap_change(tag_id), prec_txt, prob_txt))
        unlocked_rows.sort(key=lambda r: (r[0], r[1]))
        lines.extend(
            [
                "",
                f"### 新解锁可推理标签（+{len(unlocked_rows)} 个）",
                "",
                "| 分组 | 标签 | 状态变化 | 识别分变化 (Val AP) | 本轮校准精确率 | 概率阈值 |",
                "| :--- | :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        for group, name, change_label, ap_chg, prec_txt, prob_txt in unlocked_rows:
            lines.append(
                f"| {group} | {name} | {change_label} | {ap_chg} | {prec_txt} | {prob_txt} |"
            )

    if dropped_ids:
        dropped_rows: list[tuple[str, str, str, str, str]] = []
        for tag_id in dropped_ids:
            tag = curr_tags.get(tag_id) or prev_tags.get(tag_id) or {}
            key = str(tag_id)
            group = str(tag.get("namespace") or "未分组")
            name = str(tag.get("name", key))
            th = curr_thresholds.get(key, {})
            status = str(th.get("status", "no_training_support"))
            reason = _describe_attention_reason(
                status,
                th,
                target_precision=0.95,
                min_support=4,
                outcome=outcomes.get(key) if outcomes else None,
            )
            dropped_rows.append((group, name, "可推理 → 未达标", _ap_change(tag_id), reason))
        dropped_rows.sort(key=lambda r: (r[0], r[1]))
        lines.extend(
            [
                "",
                f"### 跌出可推理标签（-{len(dropped_rows)} 个）",
                "",
                "| 分组 | 标签 | 状态变化 | 识别分变化 (Val AP) | 退化原因 |",
                "| :--- | :--- | :--- | :---: | :--- |",
            ]
        )
        for group, name, change_label, ap_chg, reason in dropped_rows:
            lines.append(f"| {group} | {name} | {change_label} | {ap_chg} | {reason} |")

    if not unlocked_ids and not dropped_ids:
        lines.extend(
            [
                "",
                f"与上次训练相比，**没有标签跨越可推理门槛**（保持可推理 {stayed_ready} 个）。",
            ]
        )

    return lines


def format_training_summary_markdown(
    snapshot: Snapshot,
    artifact: dict[str, Any],
    history: list[dict[str, object]],
    *,
    outcomes: dict[str, str] | None = None,
    elapsed_seconds: float | None = None,
    previous_artifact: Mapping[str, Any] | None = None,
) -> str:
    """Render a human-readable Markdown summary for the completed training run."""
    encoder = artifact.get("encoder", {})
    validation = artifact.get("validation", {})
    per_tag_val: dict[str, dict[str, Any]] = validation.get("per_tag", {})
    thresholds: dict[str, dict[str, Any]] = artifact.get("thresholds", {})
    tags_meta: list[dict[str, Any]] = artifact.get("tags", [])
    sim_tensor = artifact.get("similarity_thresholds")
    sim_by_id: dict[int, float] = {}
    if isinstance(sim_tensor, torch.Tensor) and len(sim_tensor) == len(tags_meta):
        for tag, value in zip(tags_meta, sim_tensor.tolist(), strict=True):
            sim_by_id[int(tag["id"])] = float(value)

    policy = artifact.get("calibration_policy")
    target_precision = (
        float(policy["target_observed_precision"])
        if isinstance(policy, Mapping)
        and isinstance(policy.get("target_observed_precision"), (int, float))
        else 0.95
    )
    min_support = (
        int(policy["min_accepted_known_groups"])
        if isinstance(policy, Mapping)
        and isinstance(policy.get("min_accepted_known_groups"), int)
        else 4
    )

    stats = snapshot.stats()
    legacy_splits = stats.get("splits", {})

    def _split_count(name: str) -> int:
        entry = stats.get(name)
        if isinstance(entry, dict) and isinstance(entry.get("images"), int):
            return int(entry["images"])
        if isinstance(legacy_splits, dict) and isinstance(legacy_splits.get(name), int):
            return int(legacy_splits[name])
        return 0

    train_cnt = _split_count("train")
    val_cnt = _split_count("val")
    cal_cnt = _split_count("calibration")
    test_cnt = _split_count("test")
    total_cnt = train_cnt + val_cnt + cal_cnt + test_cnt
    eval_cnt = (val_cnt + cal_cnt) if (val_cnt + cal_cnt >= 32 and cal_cnt > 0) else cal_cnt
    eval_fraction = (
        max(0.10, min(0.50, eval_cnt / total_cnt)) if (total_cnt > 0 and eval_cnt > 0) else 0.30
    )

    ready_rows: list[
        tuple[
            str,
            str,
            str,
            float | None,
            float | None,
            float | None,
            float | None,
            float | None,
            int,
        ]
    ] = []
    attention_rows: list[tuple[str, str, str, str, float | None, str, str]] = []
    trained_count = 0
    no_support_count = 0

    for tag in tags_meta:
        tag_id = int(tag["id"])
        key = str(tag_id)
        group = str(tag.get("namespace") or "未分组")
        name = str(tag.get("name", key))
        th = thresholds.get(key, {})
        status = str(th.get("status", "no_training_support"))
        val_info = per_tag_val.get(key, {})
        val_ap_raw = val_info.get("average_precision")
        val_ap = float(val_ap_raw) if isinstance(val_ap_raw, (int, float)) else None
        counts = _extract_tag_counts(stats, key)
        outcome = outcomes.get(key) if outcomes else None

        if status != "no_training_support":
            trained_count += 1

        if status == "ready":
            ready_rows.append(
                (
                    group,
                    name,
                    _format_data_cell(
                        counts, cal_positive=int(th.get("positive", 0)), show_breakdown=False
                    ),
                    val_ap,
                    float(th["threshold"]) if th.get("threshold") is not None else None,
                    sim_by_id.get(tag_id),
                    float(th["observed_precision"])
                    if th.get("observed_precision") is not None
                    else None,
                    float(th["observed_recall"])
                    if th.get("observed_recall") is not None
                    else None,
                    int(th.get("accepted", 0)),
                )
            )
        elif status == "no_training_support" and not (
            counts is not None and counts["total"] > 0 and outcome not in {"not_selected", "retained"}
        ):
            no_support_count += 1
        else:
            data_cell = _format_data_cell(
                counts, cal_positive=int(th.get("positive", 0)), show_breakdown=True
            )
            val_perf = _format_val_perf(val_info, th)
            reason = _describe_attention_reason(
                status,
                th,
                target_precision=target_precision,
                min_support=min_support,
                outcome=outcome,
            )
            advice = _recommend_supplement(
                tag,
                status,
                th,
                counts,
                val_ap=val_ap,
                min_support=min_support,
                eval_fraction=eval_fraction,
            )
            attention_rows.append((group, name, data_cell, val_perf, val_ap, reason, advice))

    ready_rows.sort(key=lambda r: (r[0], -(r[3] if r[3] is not None else -1.0), r[1]))
    attention_rows.sort(key=lambda r: (r[0], -(r[4] if r[4] is not None else -1.0), r[1]))

    lora_cfg = artifact.get("lora_config")
    if isinstance(lora_cfg, dict) and lora_cfg.get("blocks"):
        mode_desc = (
            f"LoRA 端到端微调（最后 {len(lora_cfg['blocks'])} 层 · "
            f"r={lora_cfg.get('rank')} · alpha={lora_cfg.get('alpha')}）"
        )
    else:
        mode_desc = "冻结主干（快速模式）"

    macro_ap = validation.get("macro_average_precision")
    if isinstance(macro_ap, (int, float)):
        macro_ap_text = (
            f"**{float(macro_ap) * 100:.1f}%**（`{float(macro_ap):.4f}` · {_ap_grade(float(macro_ap))}）"
        )
    else:
        macro_ap_text = "—"

    macro_prec = validation.get("macro_precision")
    macro_rec = validation.get("macro_recall")
    total_epochs = len(history)
    best_epoch = artifact.get("selected_epoch", "—")
    epoch_text = f"Epoch {best_epoch} / {total_epochs}" if total_epochs else f"Epoch {best_epoch}"
    elapsed_text = f"{elapsed_seconds:.1f} 秒" if elapsed_seconds is not None else "—"

    lines = [
        "# 训练总结",
        "",
        "## 核心概览",
        "",
        "| 指标 | 结果 |",
        "| :--- | :--- |",
        f"| 编码器 | `{encoder.get('name', '—')}` |",
        f"| 训练模式 | {mode_desc} |",
        f"| 输入分辨率 | {encoder.get('input_size', '—')} px |",
        f"| 最佳轮次 | {epoch_text} |",
        f"| 整体识别综合分 (Val mAP) | {macro_ap_text} |",
    ]
    if isinstance(macro_prec, (int, float)) or isinstance(macro_rec, (int, float)):
        p_txt = f"{float(macro_prec) * 100:.1f}%" if isinstance(macro_prec, (int, float)) else "—"
        r_txt = f"{float(macro_rec) * 100:.1f}%" if isinstance(macro_rec, (int, float)) else "—"
        lines.append(f"| 验证平均精确率 / 召回率 | 精确率 **{p_txt}** · 召回率 **{r_txt}** |")
    lines.extend(
        [
            (
                f"| 自动打标达标门槛 | 校准精确率 ≥ **{target_precision * 100:.0f}%**，"
                f"且至少命中 **{min_support}** 组独立作品 |"
            ),
            f"| 训练耗时 | {elapsed_text} |",
            f"| 样本划分 | 训练集 {train_cnt:,} · 验证集 {val_cnt:,} · 校准集 {cal_cnt:,} |",
            (
                f"| 标签概况 | 共 {len(tags_meta)} 个（参与训练 {trained_count} · "
                f"**可自动打标 {len(ready_rows)}** · 未达标/需补数据 {len(attention_rows)} · "
                f"无样本 {no_support_count}） |"
            ),
        ]
    )
    if outcomes:
        updated_cnt = sum(1 for v in outcomes.values() if v in {"added", "updated"})
        deferred_cnt = sum(
            1 for v in outcomes.values() if v.startswith(("insufficient_", "retained_"))
        )
        lines.append(f"| 本轮增量更新 | 新增/更新 **{updated_cnt}** 个 · 暂缓/保留旧版 {deferred_cnt} 个 |")

    lines.extend(
        [
            "",
            "> **怎么看这些数字？**",
            "> - **识别分 (Val AP)**：综合排序能力，`≥90%` 优秀、`80%~90%` 良好、`60%~80%` 一般、`<60%` 较弱。",
            "> - **精确率（打准率）**：模型打上该标的图片中真正对的比例（`≥95%` 才允许自动打标，防止乱贴）。",
            "> - **召回率（找全率）**：该角色所有图里模型成功找出来的比例（过低说明保守/漏检，需补更多角度图）。",
        ]
    )

    if previous_artifact is not None:
        lines.extend(_format_previous_comparison(artifact, previous_artifact, outcomes))

    if attention_rows:
        lines.extend(
            [
                "",
                f"## 需关注的标签（{len(attention_rows)} 个未达自动打标标准）",
                "",
                "| 分组 | 标签 | 现有数据 | 验证表现 | 识别分 (Val AP) | 未达标原因 | 建议操作 |",
                "| :--- | :--- | :--- | :--- | :---: | :--- | :--- |",
            ]
        )
        for group, name, data_cell, val_perf, val_ap, reason, advice in attention_rows:
            lines.append(
                f"| {group} | {name} | {data_cell} | {val_perf} | {_format_ap_cell(val_ap)} | "
                f"{reason} | {advice} |"
            )

    if ready_rows:
        lines.extend(
            [
                "",
                f"## 可自动打标标签明细（{len(ready_rows)} 个）",
                "",
                "| 分组 | 标签 | 现有数据 | 识别分 (Val AP) | 校准精确率 | 校准召回率 | 校准命中 | 阈值 (概率/余弦) |",
                "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for group, name, data_cell, ap, prob_th, sim_th, obs_prec, obs_rec, accepted in ready_rows:
            prob_text = f"{prob_th:.2f}" if prob_th is not None else "—"
            sim_text = f"{sim_th:.2f}" if sim_th is not None else "—"
            prec_text = f"{obs_prec * 100:.1f}%" if obs_prec is not None else "—"
            rec_text = f"{obs_rec * 100:.1f}%" if obs_rec is not None else "—"
            lines.append(
                f"| {group} | {name} | {data_cell} | {_format_ap_cell(ap)} | "
                f"{prec_text} | {rec_text} | {accepted} | {prob_text} / {sim_text} |"
            )

    lines.append("")
    return "\n".join(lines)


def _write_report(
    run_dir: Path,
    snapshot: Snapshot,
    artifact: dict[str, Any],
    history: list[dict[str, object]],
    *,
    outcomes: dict[str, str] | None = None,
    elapsed_seconds: float | None = None,
    previous_artifact: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if outcomes is None:
        outcomes = artifact.get("update_outcomes")
    summary_md = format_training_summary_markdown(
        snapshot,
        artifact,
        history,
        outcomes=outcomes,
        elapsed_seconds=elapsed_seconds,
        previous_artifact=previous_artifact,
    )
    summary_path = run_dir / "summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")

    ready_count = sum(1 for th in artifact["thresholds"].values() if th["status"] == "ready")
    trained_ids = [
        int(tag_id)
        for tag_id, threshold in artifact["thresholds"].items()
        if threshold["status"] != "no_training_support"
    ]
    macro_ap = artifact["validation"].get("macro_average_precision")
    ap_text = f"{macro_ap:.4f}" if isinstance(macro_ap, (int, float)) else "—"
    elapsed_part = f"耗时 {elapsed_seconds:.1f}s | " if elapsed_seconds is not None else ""
    LOG.info(
        "[4/4 训练完成] %s最佳轮次 Epoch %s | Val mAP %s | 可自动打标 %d/%d",
        elapsed_part,
        artifact["selected_epoch"],
        ap_text,
        ready_count,
        len(trained_ids),
    )
    LOG.info("[总结] Markdown 训练总结已写入：%s", summary_path)

    report = {
        "snapshot_sha256": snapshot.sha256,
        "model_version": artifact["model_version"],
        "threshold_version": artifact["threshold_version"],
        "trained_tags": trained_ids,
        "best_epoch": artifact["selected_epoch"],
        "validation": artifact["validation"],
        "calibration": artifact["thresholds"],
        "history": history,
        "snapshot_stats": snapshot.stats(),
    }
    if outcomes is not None:
        report["update_outcomes"] = outcomes
        report["updated_tags"] = [
            int(tag_id) for tag_id, status in outcomes.items() if status in {"added", "updated"}
        ]
        report["previous_validation_ap"] = (
            artifact.get("previous_validation_ap", {}) if history else {}
        )
    atomic_write_json(run_dir / "report.json", report)
    return report
