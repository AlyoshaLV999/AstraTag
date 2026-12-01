"""Masked supervised loss, ranking metrics and held-out suggestion thresholds."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypedDict

import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F


class TagThreshold(TypedDict):
    status: str
    threshold: float | None
    positive: int
    negative: int
    positive_groups: int
    known_groups: int
    accepted: int
    accepted_groups: int
    observed_precision: float | None
    observed_recall: float | None
    observed_group_precision: float | None
    best_precision: float | None
    best_recall: float | None
    max_groups_at_target_precision: int
    max_covered_groups: int


def masked_bce(logits: torch.Tensor, targets: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """Calculate mean loss over known label pairs; an all-unknown batch gives zero gradient."""
    known_logits = logits[known]
    return F.binary_cross_entropy_with_logits(known_logits, targets[known], reduction="sum") / max(
        1, known_logits.numel()
    )


def asymmetric_masked_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    known: torch.Tensor,
    *,
    gamma_neg: float = 2.0,
    gamma_pos: float = 0.0,
    clip: float = 0.02,
) -> torch.Tensor:
    """Asymmetric multi-label loss over known entries to focus on hard negative characters."""
    known_logits = logits[known].float()
    if known_logits.numel() == 0:
        return logits.sum() * 0.0
    known_targets = targets[known].float()
    probs = known_logits.sigmoid()
    xs_pos = probs
    xs_neg = (1.0 - probs + clip).clamp(max=1.0)
    log_pos = xs_pos.clamp(min=1e-7).log()
    log_neg = xs_neg.clamp(min=1e-7).log()
    loss_pos = known_targets * log_pos * ((1.0 - xs_pos) ** gamma_pos)
    loss_neg = (1.0 - known_targets) * log_neg * ((1.0 - xs_neg) ** gamma_neg)
    return -(loss_pos + loss_neg).sum() / known_logits.numel()


def build_class_prototypes(
    embeddings: torch.Tensor,
    targets: torch.Tensor,
    known: torch.Tensor,
    trained: torch.Tensor,
    *,
    val_embeddings: torch.Tensor | None = None,
    val_targets: torch.Tensor | None = None,
    val_known: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute unit train prototypes and held-out validation cosine similarity gates."""
    num_tags = targets.shape[1]
    embed_dim = embeddings.shape[1]
    unit_train = F.normalize(embeddings.float(), dim=-1, eps=1e-6)
    unit_val = (
        F.normalize(val_embeddings.float(), dim=-1, eps=1e-6)
        if val_embeddings is not None and len(val_embeddings) > 0
        else None
    )
    prototypes = torch.zeros((num_tags, embed_dim), dtype=torch.float32)
    gates = torch.zeros(num_tags, dtype=torch.float32)
    for column in range(num_tags):
        if not trained[column]:
            continue
        pos_mask = known[:, column] & targets[:, column].bool()
        if not pos_mask.any():
            continue
        pos_feats = unit_train[pos_mask]
        proto = F.normalize(pos_feats.mean(dim=0), dim=0, eps=1e-6)
        prototypes[column] = proto
        # Fit the cosine gate on held-out validation positives to avoid train-split memorization inflation.
        if (
            unit_val is not None
            and val_targets is not None
            and val_known is not None
        ):
            val_pos = val_known[:, column] & val_targets[:, column].bool()
            if int(val_pos.sum()) >= 3:
                val_sims = unit_val[val_pos] @ proto
                gate = float(torch.quantile(val_sims, 0.05).item()) - 0.05
                gates[column] = max(0.30, min(0.65, gate))
                continue
        count = len(pos_feats)
        if count >= 5:
            loo = F.normalize(
                pos_feats.sum(dim=0, keepdim=True) - pos_feats, dim=-1, eps=1e-6
            )
            sims = (pos_feats * loo).sum(dim=-1)
            gate = float(torch.quantile(sims, 0.05).item()) - 0.12
            gates[column] = max(0.30, min(0.65, gate))
        else:
            gates[column] = 0.35
    return prototypes.cpu(), gates.cpu()


def _best_validation_metrics(
    probabilities: torch.Tensor, truth: torch.Tensor
) -> tuple[float | None, float, float]:
    """Compute best validation precision, recall, and F1 over thresholds >= 0.50."""
    positive = int(truth.sum())
    if positive == 0:
        return None, 0.0, 0.0
    active = probabilities >= 0.50
    if not bool(active.any()):
        return None, 0.0, 0.0
    active_scores = probabilities[active]
    active_truth = truth[active]
    best_rank: tuple[float, float, int] | None = None
    best_metrics: tuple[float, float, float] = (0.0, 0.0, 0.0)
    for step in range(50, 100):
        chosen = active_scores >= (step / 100)
        pred_count = int(chosen.sum())
        if pred_count == 0:
            break
        tp = int((chosen & active_truth).sum())
        prec = float(tp) / pred_count
        rec = float(tp) / positive
        f1 = (2.0 * prec * rec) / max(1e-8, prec + rec)
        rank = (round(f1, 4), round(prec, 4), step)
        if best_rank is None or rank >= best_rank:
            best_rank = rank
            best_metrics = (prec, rec, f1)
    return best_metrics


def ranking_report(
    logits: torch.Tensor,
    targets: torch.Tensor,
    known: torch.Tensor,
    tag_ids: Sequence[int],
    trained: torch.Tensor,
) -> dict[str, object]:
    """Measure average precision and validation precision/recall over supported tags."""
    per_tag: dict[str, dict[str, int | float | None]] = {}
    values: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    for column, tag_id in enumerate(tag_ids):
        observed = known[:, column]
        truth = targets[observed, column]
        positive = int(truth.sum())
        negative = truth.numel() - positive
        ap: float | None = None
        val_precision: float | None = None
        val_recall: float | None = None
        val_f1: float | None = None
        if trained[column] and positive and negative:
            ap = float(average_precision_score(truth.numpy(), logits[observed, column].numpy()))
            values.append(ap)
            val_precision, val_recall, val_f1 = _best_validation_metrics(
                logits[observed, column].sigmoid(), truth.bool()
            )
            if val_precision is not None:
                precisions.append(val_precision)
            recalls.append(val_recall)
            f1s.append(val_f1)
        per_tag[str(tag_id)] = {
            "positive": positive,
            "negative": negative,
            "average_precision": ap,
            "precision": val_precision,
            "recall": val_recall,
            "f1": val_f1,
        }
    return {
        "macro_average_precision": sum(values) / len(values) if values else None,
        "macro_precision": sum(precisions) / len(precisions) if precisions else None,
        "macro_recall": sum(recalls) / len(recalls) if recalls else None,
        "macro_f1": sum(f1s) / len(f1s) if f1s else None,
        "supported_tags": len(values),
        "total_tags": len(tag_ids),
        "per_tag": per_tag,
    }


def calibrate_thresholds(
    logits: torch.Tensor,
    targets: torch.Tensor,
    known: torch.Tensor,
    groups: Sequence[str],
    tag_ids: Sequence[int],
    trained: torch.Tensor,
    *,
    precision: float,
    min_support: int,
) -> dict[str, TagThreshold]:
    """Pick the lowest supported cutoff on calibration groups only.

    Group precision counts an accepted group as correct only when all its known
    accepted images are positive. Observed scores are descriptive and are not
    calibrated probabilities or guarantees on new images.
    """
    if len(groups) != logits.shape[0]:
        raise ValueError("Calibration groups must match evaluated rows")
    results: dict[str, TagThreshold] = {}
    probabilities = logits.sigmoid()
    for column, tag_id in enumerate(tag_ids):
        observed = known[:, column]
        truth = targets[observed, column].bool()
        known_groups = [
            group for group, eligible in zip(groups, observed.tolist(), strict=True) if eligible
        ]
        positive = int(truth.sum())
        negative = truth.numel() - positive
        pos_group_count = len(
            {group for group, is_pos in zip(known_groups, truth.tolist(), strict=True) if is_pos}
        )
        result: TagThreshold = {
            "status": "no_training_support"
            if not trained[column]
            else "insufficient_calibration_support",
            "threshold": None,
            "positive": positive,
            "negative": negative,
            "positive_groups": pos_group_count,
            "known_groups": len(set(known_groups)),
            "accepted": 0,
            "accepted_groups": 0,
            "observed_precision": None,
            "observed_recall": None,
            "observed_group_precision": None,
            "best_precision": None,
            "best_recall": None,
            "max_groups_at_target_precision": 0,
            "max_covered_groups": 0,
        }
        if trained[column] and positive and negative and len(set(known_groups)) >= min_support:
            result["status"] = "precision_or_coverage_target_unmet"
            scores = probabilities[observed, column]
            min_step = 65 if min_support >= 10 else 50
            best_choice: tuple[tuple[float, float, int], dict[str, int | float | str]] | None = None
            best_supported: tuple[tuple[float, float, int], tuple[float, float]] | None = None
            best_any: tuple[tuple[float, float, int], tuple[float, float]] | None = None
            max_groups_at_target_precision = 0
            max_covered_groups = 0
            for step in range(min_step, 100):
                threshold = step / 100
                chosen = scores >= threshold
                if not chosen.any():
                    break
                chosen_groups = {
                    group
                    for group, include in zip(known_groups, chosen.tolist(), strict=True)
                    if include
                }
                count = int(chosen.sum())
                false_positive = chosen & ~truth
                error_groups = {
                    group
                    for group, failed in zip(known_groups, false_positive.tolist(), strict=True)
                    if failed
                }
                tp = int((chosen & truth).sum())
                image_precision = float(tp) / count
                group_precision = 1 - len(error_groups) / len(chosen_groups)
                effective_precision = min(image_precision, group_precision)
                recall = float(tp) / positive
                f1 = (2.0 * effective_precision * recall) / max(
                    1e-8, effective_precision + recall
                )
                max_covered_groups = max(max_covered_groups, len(chosen_groups))
                if effective_precision >= precision:
                    max_groups_at_target_precision = max(
                        max_groups_at_target_precision, len(chosen_groups)
                    )
                any_rank = (round(f1, 4), round(effective_precision, 4), step)
                if best_any is None or any_rank >= best_any[0]:
                    best_any = (any_rank, (effective_precision, recall))
                if len(chosen_groups) >= min_support:
                    sup_rank = (round(effective_precision, 4), round(recall, 4), step)
                    if best_supported is None or sup_rank >= best_supported[0]:
                        best_supported = (sup_rank, (effective_precision, recall))
                    if effective_precision >= precision:
                        # Target precision is already enforced above; maximize F1 to preserve recall without loose 0.50 cutoffs.
                        rank = (round(f1, 4), round(effective_precision, 4), min(step, 82))
                        candidate_update: dict[str, int | float | str] = {
                            "status": "ready",
                            "threshold": threshold,
                            "accepted": count,
                            "accepted_groups": len(chosen_groups),
                            "observed_precision": image_precision,
                            "observed_recall": recall,
                            "observed_group_precision": group_precision,
                        }
                        if best_choice is None or rank >= best_choice[0]:
                            best_choice = (rank, candidate_update)
            result["max_covered_groups"] = max_covered_groups
            result["max_groups_at_target_precision"] = max_groups_at_target_precision
            if best_choice is not None:
                result.update(best_choice[1])
                result["best_precision"] = float(best_choice[1]["observed_precision"])
                result["best_recall"] = float(best_choice[1]["observed_recall"])
            elif best_supported is not None:
                result["best_precision"], result["best_recall"] = best_supported[1]
            elif best_any is not None:
                result["best_precision"], result["best_recall"] = best_any[1]
            else:
                result["best_precision"] = None
                result["best_recall"] = 0.0
        results[str(tag_id)] = result
    return results
