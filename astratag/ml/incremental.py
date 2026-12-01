"""Plan and validate selective updates to a frozen encoder's independent label rows."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import torch
from torch.nn import functional as F

from .artifacts import ARTIFACT_FORMAT_V1
from .metrics import ranking_report
from .snapshot import Snapshot


def learned_columns(artifact: dict[str, Any]) -> dict[int, int]:
    """Identify genuinely trained rows by stable label ID, including manual-only rows."""
    return {
        tag["id"]: column
        for column, tag in enumerate(artifact["tags"])
        if artifact["thresholds"][str(tag["id"])]["status"] != "no_training_support"
    }


def _evidence_digests(snapshot: Snapshot, selected: set[int]) -> dict[str, str]:
    digests = {tag_id: hashlib.sha256() for tag_id in selected}
    for row in snapshot.rows:
        if row.split not in {"train", "val", "calibration"}:
            continue
        # Path changes and unrelated labels do not alter a label's evidence.
        evidence = json.dumps([row.sha256, row.group_id, row.split]).encode()
        for ids, polarity in ((row.positive_tag_ids, b"+"), (row.negative_tag_ids, b"-")):
            for tag_id in ids:
                if tag_id in digests:
                    digests[tag_id].update(evidence + polarity)
    return {str(tag_id): digest.hexdigest() for tag_id, digest in digests.items()}


@dataclass(frozen=True)
class IncrementalUpdate:
    """The eligible columns, prior model and evidence needed for a selective revision."""

    parent: dict[str, Any] | None
    trained: torch.Tensor
    evidence: dict[str, str]
    outcomes: dict[str, str]
    previous_columns: dict[int, int]

    @classmethod
    def plan(
        cls,
        snapshot: Snapshot,
        selected: set[int],
        parent: dict[str, Any] | None,
        train_support: torch.Tensor,
        val_support: torch.Tensor,
        *,
        shared_representation: bool = False,
    ) -> IncrementalUpdate:
        ids = {tag.id for tag in snapshot.tags}
        if not selected or selected - ids:
            raise ValueError("Incremental training requires valid selected snapshot tag IDs")
        previous_columns = learned_columns(parent) if parent is not None else {}
        if previous_columns.keys() - ids:
            raise ValueError("Incremental snapshot must include every previously trained tag")
        previous_evidence = parent.get("training_evidence", {}) if parent is not None else {}
        active_scope = (selected | set(previous_columns)) if shared_representation else selected
        evidence = _evidence_digests(snapshot, active_scope)
        trained = train_support & val_support
        outcomes: dict[str, str] = {}
        for column, tag in enumerate(snapshot.tags):
            key = str(tag.id)
            if tag.id not in selected:
                if shared_representation and tag.id in previous_columns and trained[column]:
                    # Shared projection/LoRA models must keep previously learned tags active so
                    # their classifier rows stay aligned with the updated feature space.
                    outcomes[key] = "retained"
                else:
                    trained[column] = False
                    outcomes[key] = "retained" if tag.id in previous_columns else "not_selected"
            elif not shared_representation and previous_evidence.get(key) == evidence[key]:
                trained[column] = False
                outcomes[key] = "unchanged_evidence"
            elif not train_support[column]:
                outcomes[key] = "insufficient_training_support"
            elif not val_support[column]:
                outcomes[key] = "insufficient_validation_support"
        return cls(parent, trained, evidence, outcomes, previous_columns)

    def finish(
        self,
        artifact: dict[str, Any],
        *,
        logits: torch.Tensor,
        parent_logits: torch.Tensor | None,
        targets: torch.Tensor,
        known: torch.Tensor,
        tag_ids: list[int],
        parent_validation: dict[str, Any] | None,
    ) -> None:
        """Record dispositions; splice unchanged/regressed rows only for independent v1 linear heads."""
        outcomes = self.outcomes.copy()
        parent = self.parent
        evidence = parent.get("training_evidence", {}).copy() if parent is not None else {}
        trained = self.trained.clone()
        previous_ap: dict[str, float] = {}
        can_splice_rows = (
            artifact.get("format") == ARTIFACT_FORMAT_V1
            and parent is not None
            and parent.get("format") == ARTIFACT_FORMAT_V1
        )
        for column, tag_id in enumerate(tag_ids):
            key = str(tag_id)
            previous_column = self.previous_columns.get(tag_id)
            if self.trained[column]:
                if previous_column is not None and parent_validation is not None:
                    previous_ap[key] = parent_validation["per_tag"][key]["average_precision"]
                if can_splice_rows and previous_column is not None:
                    assert parent is not None and parent_logits is not None
                    observed = known[:, column]
                    reason = _regression(
                        targets[observed, column],
                        logits[observed, column],
                        parent_logits[observed, column],
                        artifact["validation"]["per_tag"][key]["average_precision"],
                        previous_ap[key],
                        artifact["thresholds"][key]["threshold"],
                        parent["thresholds"][key]["threshold"],
                    )
                    if reason:
                        outcomes[key] = reason
                if key not in outcomes:
                    outcomes[key] = "updated" if previous_column is not None else "added"
                    evidence[key] = self.evidence[key]
                    continue
            if can_splice_rows and previous_column is not None:
                assert parent is not None and parent_logits is not None
                for name, tensor in artifact["head_state"].items():
                    tensor[column].copy_(parent["head_state"][name][previous_column])
                artifact["thresholds"][key] = parent["thresholds"][key]
                logits[:, column] = parent_logits[:, column]
                trained[column] = True
        artifact["training_evidence"] = evidence
        artifact["update_outcomes"] = outcomes
        artifact["previous_validation_ap"] = previous_ap
        artifact["validation"] = ranking_report(logits, targets, known, tag_ids, trained)


def _regression(
    targets: torch.Tensor,
    candidate: torch.Tensor,
    parent: torch.Tensor,
    candidate_ap: float,
    parent_ap: float,
    candidate_cutoff: float | None,
    parent_cutoff: float | None,
) -> str | None:
    if candidate_ap < parent_ap or (
        candidate_ap == parent_ap
        and F.binary_cross_entropy_with_logits(candidate, targets)
        > F.binary_cross_entropy_with_logits(parent, targets)
    ):
        return "retained_validation_regression"
    if parent_cutoff is None:
        return None
    if candidate_cutoff is None:
        return "retained_calibration_regression"
    positives = targets.bool()
    old_matches = parent.sigmoid() >= parent_cutoff
    new_matches = candidate.sigmoid() >= candidate_cutoff
    old_total = int(old_matches.sum())
    new_total = int(new_matches.sum())
    old_hits = int((old_matches & positives).sum())
    new_hits = int((new_matches & positives).sum())
    old_precision = old_hits / old_total if old_total else 0.0
    if old_precision >= 0.9 and (
        new_hits < old_hits or new_hits * old_total < old_hits * new_total
    ):
        return "retained_validation_regression"
    return None
