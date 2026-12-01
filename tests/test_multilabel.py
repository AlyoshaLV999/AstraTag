"""Exercise the multi-label pipeline without real pictures or pretrained weights."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from torch import nn

from astratag.library import SnapshotAsset, Tag
from astratag.library.models import Asset
from astratag.ml import encoding
from astratag.ml.artifacts import read_artifact, stamp_artifact
from astratag.ml.inference import predict
from astratag.ml.metrics import calibrate_thresholds, masked_bce
from astratag.ml.snapshot import build_snapshot, load_snapshot, write_snapshot
from astratag.ml.training import BaselineConfig, train

_CATALOG_ID = "f3e23b9a-7ede-460a-ba0d-7e40045bfbcc"


def _tag(tag_id: int) -> Tag:
    return Tag(id=tag_id, kind="character", namespace="fiction", name=f"Tag {tag_id}", active=True)


def _asset(
    sha256: str,
    path: str,
    *,
    group: str | None = None,
    role: str = "archived",
    originals: tuple[str, ...] = (),
    annotations: dict[int, str] | None = None,
) -> SnapshotAsset:
    return SnapshotAsset(
        asset=Asset(sha256, 1, role, "unknown", group, path, 0),
        original_sha256s=originals,
        annotations=annotations or {},
        reviewed_scope=frozenset(annotations or {}),
    )


def test_snapshot_preserves_transitive_lineage_and_refuses_revision_overwrite(
    tmp_path: Path,
) -> None:
    source, variant, edited, other = (digit * 64 for digit in "abcd")
    rows = [
        _asset(source, "source.png", annotations={2: "present"}),
        _asset(variant, "variant.png", group="work", originals=(source,), role="excluded"),
        _asset(edited, "edited.png", group="work", annotations={2: "absent"}),
        _asset(other, "other.png"),
    ]
    arguments = {
        "legacy_split_by_sha": {variant: "train", edited: "val"},
        "catalog_id": _CATALOG_ID,
    }
    first = build_snapshot(rows, [_tag(7), _tag(2)], **arguments)
    second = build_snapshot(reversed(rows), [_tag(2), _tag(7)], **arguments)
    assert first.sha256 == second.sha256
    assert first.catalog_id == _CATALOG_ID
    assert [(row.sha256, row.split) for row in first.rows if row.sha256 != other] == [
        (source, "quarantine"),
        (edited, "quarantine"),
    ]
    uncovered = first.stats()["quarantine"]["tags"]["7"]
    assert uncovered["unknown"] == 2
    assert uncovered["positive_groups"] == uncovered["negative_groups"] == 0
    path = tmp_path / "snapshot.json"
    write_snapshot(first, path)
    write_snapshot(second, path)
    assert load_snapshot(path) == first
    with pytest.raises(ValueError, match="another revision"):
        write_snapshot(build_snapshot(rows, [_tag(2)], **arguments), path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["tags"][0]["name"] = "Edited after export"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 does not match"):
        load_snapshot(path)


def test_split_fills_support_holes_with_unlocked_groups_only() -> None:
    fractions = {"train": 0.9, "val": 0.1, "calibration": 0.0, "test": 0.0}
    entries = [_asset(f"{i:064x}", f"{i}.png") for i in range(40)]
    unlabeled = build_snapshot(entries, [_tag(1)], fractions=fractions)
    four_train = [row for row in unlabeled.rows if row.split == "train"][:4]
    observed = [
        _asset(row.sha256, row.relative_path, annotations={1: "present" if index < 2 else "absent"})
        for index, row in enumerate(four_train)
    ]
    locked = {observed[0].asset.sha256: "train"}
    balanced = build_snapshot(observed, [_tag(1)], fractions=fractions, legacy_split_by_sha=locked)
    assert {row.sha256: row.split for row in balanced.rows}[observed[0].asset.sha256] == "train"
    for split in ("train", "val"):
        support = balanced.stats()[split]["tags"]["1"]
        assert support["positive_groups"] == support["negative_groups"] == 1


def test_masked_bce_does_not_train_on_unknown_labels() -> None:
    logits = torch.tensor([[0.0, float("nan"), 0.0]], requires_grad=True)
    targets = torch.tensor([[1.0, 0.0, 0.0]])
    known = torch.tensor([[True, False, True]])
    loss = masked_bce(logits, targets, known)
    assert loss.item() == pytest.approx(0.69314718)
    loss.backward()
    assert logits.grad.tolist() == [[-0.25, 0.0, 0.25]]
    assert masked_bce(logits, targets, torch.zeros_like(known)).item() == 0


def test_calibration_counts_independent_groups() -> None:
    logits = torch.tensor([[9.0], [9.0], [9.0], [-9.0], [20.0]])
    targets = torch.tensor([[1.0], [1.0], [1.0], [0.0], [0.0]])
    known = torch.tensor([[True], [True], [True], [True], [False]])
    trained = torch.tensor([True])
    duplicate = calibrate_thresholds(
        logits,
        targets,
        known,
        ["a", "a", "a", "b", "unknown"],
        [1],
        trained,
        precision=0.9,
        min_support=2,
    )
    independent = calibrate_thresholds(
        logits,
        targets,
        known,
        ["a", "a", "c", "b", "unknown"],
        [1],
        trained,
        precision=0.9,
        min_support=2,
    )
    assert duplicate["1"]["threshold"] is None
    assert independent["1"]["accepted_groups"] == 2
    assert independent["1"]["observed_precision"] == 1


def test_local_dinov3_encoder_loads_synthetic_weights(tmp_path: Path) -> None:
    from transformers import AutoModel, DINOv3ViTConfig

    tiny_config = DINOv3ViTConfig(
        image_size=32,
        patch_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_register_tokens=1,
    )
    AutoModel.from_config(tiny_config).save_pretrained(tmp_path)
    device = torch.device("cpu")
    encoder = encoding.load_encoder(str(tmp_path), None, device=device, local_files_only=True)
    features = encoding.stack_features(encoder, [torch.zeros(3, 32, 32)])
    assert encoder.identity.startswith("weights:")
    assert features.shape == (1, 16)
    assert not features.requires_grad
    assert not encoder.model.training


class _PixelEncoder(nn.Module):
    def forward(self, *, pixel_values: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(last_hidden_state=pixel_values.mean(dim=(2, 3))[:, None, :])


def _synthetic_encoder(
    model_name: str,
    revision: str | None,
    *,
    device: torch.device,
    local_files_only: bool,
) -> encoding.Encoder:
    assert device.type == "cpu"
    assert local_files_only
    return encoding.Encoder(_PixelEncoder().to(device).eval(), device, "synthetic", "synthetic", 3)


def test_baseline_resume_and_inference_with_synthetic_cpu_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(encoding, "load_encoder", _synthetic_encoder)
    library_root = tmp_path / "library"
    library_root.mkdir()
    rows = []
    prior = {}
    first_image = library_root / "train-0.png"
    for split_index, split in enumerate(("train", "val", "calibration")):
        for index in range(4):
            path = library_root / f"{split}-{index}.png"
            present = index < 2
            rgb = (220 if present else 15, split_index * 4 + index, 15 if present else 220)
            Image.new("RGB", (32, 32), rgb).save(path)
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(
                _asset(sha256, path.name, annotations={1: "present" if present else "absent"})
            )
            prior[sha256] = split
    # The held-out test row points to a nonexistent object: training must never read it.
    test_hash = "1" * 64
    rows.append(_asset(test_hash, "missing-test.png", annotations={1: "present"}))
    prior[test_hash] = "test"
    snapshot = build_snapshot(
        rows, [_tag(1), _tag(2)], legacy_split_by_sha=prior, catalog_id=_CATALOG_ID
    )
    config = BaselineConfig(
        model_name="synthetic",
        input_size=32,
        batch_size=2,
        epochs=1,
        learning_rate=0.1,
        device="cpu",
        min_calibration_support=2,
        local_files_only=True,
    )
    run_dir = tmp_path / "run"
    first = train(snapshot, library_root=library_root, run_dir=run_dir, config=config)
    assert first["trained_tags"] == [1]
    assert first["validation"]["supported_tags"] == 1
    (run_dir / "best.pt").unlink()
    extended_config = replace(config, epochs=3)
    resumed = train(
        snapshot, library_root=library_root, run_dir=run_dir, config=extended_config, resume=True
    )
    uninterrupted = train(
        snapshot, library_root=library_root, run_dir=tmp_path / "fresh", config=extended_config
    )
    assert resumed == uninterrupted
    latest = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=True)
    continuous = torch.load(tmp_path / "fresh" / "latest.pt", map_location="cpu", weights_only=True)
    assert torch.equal(latest["head_state"]["weight"], continuous["head_state"]["weight"])
    artifact = read_artifact(run_dir / "best.pt")
    assert artifact["catalog_id"] == _CATALOG_ID
    assert artifact["thresholds"]["2"]["status"] == "no_training_support"

    # Use a known response to the synthetic red image to exercise score emission
    # here, independently of the best AP epoch or precision policy above.
    artifact["head_state"]["weight"].zero_()
    artifact["head_state"]["bias"][0] = 10
    artifact["thresholds"]["1"].update(status="ready", threshold=0.5)
    stamp_artifact(artifact)
    artifact_path = tmp_path / "proposal.pt"
    torch.save(artifact, artifact_path)
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"not a picture")
    result, failure = predict(
        [first_image, broken],
        checkpoint_path=artifact_path,
        device="cpu",
        local_files_only=True,
    )
    assert result.status == "ready"
    assert set(result.scores) == {1}
    assert result.sha256 == hashlib.sha256(first_image.read_bytes()).hexdigest()
    assert failure.status == "error"
    assert failure.sha256 == hashlib.sha256(b"not a picture").hexdigest()


def test_calibration_prefers_higher_precision_and_margin_over_minimum_cutoff() -> None:
    # Ten strong positives (logit 4.0 -> ~0.982), one borderline false positive (logit 0.2 -> ~0.55),
    # and ten clear negatives (logit -4.0). At 0.50 precision is 10/11 (~0.909), while >=0.65 gets 10/10 (1.0).
    logits = torch.tensor([[4.0]] * 10 + [[0.2]] + [[-4.0]] * 10)
    targets = torch.tensor([[1.0]] * 10 + [[0.0]] * 11)
    known = torch.ones_like(targets, dtype=torch.bool)
    groups = [f"g{i}" for i in range(21)]
    calibrated = calibrate_thresholds(
        logits,
        targets,
        known,
        groups,
        [1],
        torch.tensor([True]),
        precision=0.9,
        min_support=10,
    )
    assert calibrated["1"]["status"] == "ready"
    assert calibrated["1"]["observed_precision"] == 1.0
    assert calibrated["1"]["threshold"] is not None and calibrated["1"]["threshold"] >= 0.75


def test_v2_prototype_gate_rejects_ood_and_feature_cache_roundtrips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(encoding, "load_encoder", _synthetic_encoder)
    library_root = tmp_path / "library"
    library_root.mkdir()
    rows = []
    prior = {}
    pos_image = library_root / "train-0.png"
    neg_image = library_root / "train-3.png"
    for split_index, split in enumerate(("train", "val", "calibration")):
        for index in range(4):
            path = library_root / f"{split}-{index}.png"
            present = index < 2
            rgb = (220 if present else 15, split_index * 4 + index, 15 if present else 220)
            Image.new("RGB", (32, 32), rgb).save(path)
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(
                _asset(sha256, path.name, annotations={1: "present" if present else "absent"})
            )
            prior[sha256] = split
    snapshot = build_snapshot(rows, [_tag(1)], legacy_split_by_sha=prior, catalog_id=_CATALOG_ID)
    cache_root = tmp_path / "cache"
    config = BaselineConfig(
        model_name="synthetic",
        input_size=32,
        batch_size=2,
        epochs=2,
        learning_rate=0.05,
        device="cpu",
        min_calibration_support=2,
        local_files_only=True,
    )
    run_dir = tmp_path / "run"
    train(snapshot, library_root=library_root, run_dir=run_dir, config=config, cache_root=cache_root)
    cached_features = list((cache_root / "features").rglob("*.pt"))
    assert len(cached_features) == 12

    artifact = read_artifact(run_dir / "best.pt")
    artifact["head_state"]["weight"].zero_()
    artifact["head_state"]["bias"][0] = 10.0
    artifact["thresholds"]["1"].update(status="ready", threshold=0.5)
    # Require high similarity to the positive prototype so an opposite-color OOD input is rejected.
    artifact["similarity_thresholds"][0] = 0.99
    stamp_artifact(artifact)
    gated_path = tmp_path / "gated.pt"
    torch.save(artifact, gated_path)

    pos_pred, neg_pred = predict(
        [pos_image, neg_image], checkpoint_path=gated_path, device="cpu", local_files_only=True
    )
    assert pos_pred.status == "ready" and set(pos_pred.scores) == {1}
    assert neg_pred.status == "review" and neg_pred.scores == {}


def test_inference_reuses_feature_cache_and_batches_database_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeat inference skips image decode and encoder forward pass via feature cache."""
    from astratag.library import Library

    monkeypatch.setattr(encoding, "load_encoder", _synthetic_encoder)
    library_root = tmp_path / "library"
    library_root.mkdir()
    rows = []
    prior = {}
    for split_index, split in enumerate(("train", "val", "calibration")):
        for index in range(4):
            path = library_root / f"{split}-{index}.png"
            present = index < 2
            rgb = (220 if present else 15, split_index * 4 + index, 15 if present else 220)
            Image.new("RGB", (32, 32), rgb).save(path)
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(
                _asset(sha256, path.name, annotations={1: "present" if present else "absent"})
            )
            prior[sha256] = split
    snapshot = build_snapshot(rows, [_tag(1)], legacy_split_by_sha=prior, catalog_id=_CATALOG_ID)
    config = BaselineConfig(
        model_name="synthetic",
        input_size=32,
        batch_size=2,
        epochs=2,
        learning_rate=0.05,
        device="cpu",
        min_calibration_support=2,
        local_files_only=True,
    )
    run_dir = tmp_path / "run"
    train(snapshot, library_root=library_root, run_dir=run_dir, config=config)

    # Create fresh input images and a corrupt file to exercise import_workflow_inputs + predict cache.
    input_dir = tmp_path / "inputs"
    input_dir.mkdir()
    inputs = []
    for idx in range(5):
        img_path = input_dir / f"in-{idx}.png"
        rgb = (220, idx, 15) if idx % 2 == 0 else (15, idx, 220)
        Image.new("RGB", (32, 32), rgb).save(img_path)
        inputs.append(img_path)
    corrupt = input_dir / "broken.png"
    corrupt.write_bytes(b"not-an-image")

    catalog = Library(tmp_path / "catalog")
    tag = catalog.get_or_create_tag("character", "hsr", "流萤")
    imported, errors = catalog.import_workflow_inputs([*inputs, corrupt])
    assert len(imported) == 5
    assert len(errors) == 1 and errors[0][0] == corrupt

    # Second import_workflow_inputs fast-paths existing objects without errors.
    imported_again, errors_again = catalog.import_workflow_inputs(inputs)
    assert [a.sha256 for _, a in imported_again] == [a.sha256 for _, a in imported]
    assert errors_again == []

    known_shas = {path: asset.sha256 for path, asset in imported}
    infer_cache = tmp_path / "infer_cache"

    # First run encodes all 5 images and populates feature cache across multiple prefetched batches.
    first_preds = list(
        predict(
            inputs,
            checkpoint_path=run_dir / "best.pt",
            device="cpu",
            batch_size=2,
            local_files_only=True,
            cache_root=infer_cache,
            known_shas=known_shas,
        )
    )
    assert [p.path for p in first_preds] == inputs
    assert len(list((infer_cache / "features").rglob("*.pt"))) == 5

    # Second run with cache_root + known_shas must NOT call read_image or stack_features at all!
    def forbid_decode(*_args, **_kwargs):
        raise AssertionError("Expected feature cache hit without decoding image")

    def forbid_encode(*_args, **_kwargs):
        raise AssertionError("Expected feature cache hit without running encoder")

    monkeypatch.setattr(encoding, "read_image", forbid_decode)
    monkeypatch.setattr(encoding, "stack_features", forbid_encode)

    second_preds = list(
        predict(
            inputs,
            checkpoint_path=run_dir / "best.pt",
            device="cpu",
            batch_size=2,
            local_files_only=True,
            cache_root=infer_cache,
            known_shas=known_shas,
        )
    )
    assert [p.sha256 for p in second_preds] == [p.sha256 for p in first_preds]

    # Batch suggestion recording stages Output and counts untagged items accurately.
    batch_entries = [
        (
            asset.sha256,
            "m1",
            "t1",
            {tag.id: 0.95} if idx < 3 else {},
            "ready" if idx < 3 else "review",
            "",
        )
        for idx, (_path, asset) in enumerate(imported)
    ]
    queued, untagged = catalog.record_suggestions_batch(batch_entries, to_output=True)
    assert queued == 5 and untagged == 2
    assert len(catalog.list_assets(output_view="tagged")) == 3


def test_end_to_end_dinov3_lora_training_resume_and_merged_inference(tmp_path: Path) -> None:
    """Train DINOv3 with PEFT LoRA + EMA, resume cleanly, and run merged zero-overhead inference."""
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    encoder_dir = tmp_path / "tiny_dinov3"
    DINOv3ViTModel(
        DINOv3ViTConfig(
            image_size=32,
            patch_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=2,
            num_hidden_layers=2,
            num_register_tokens=1,
        )
    ).save_pretrained(encoder_dir)

    library_root = tmp_path / "library"
    library_root.mkdir()
    rows = []
    prior = {}
    sample_paths = []
    for split_index, split in enumerate(("train", "val", "calibration")):
        for index in range(4):
            path = library_root / f"{split}-{index}.png"
            present = index < 2
            rgb = (230 if present else 20, split_index * 10 + index, 20 if present else 230)
            Image.new("RGB", (32, 32), rgb).save(path)
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(
                _asset(sha256, path.name, annotations={1: "present" if present else "absent"})
            )
            prior[sha256] = split
            sample_paths.append(path)

    snapshot = build_snapshot(rows, [_tag(1)], legacy_split_by_sha=prior, catalog_id=_CATALOG_ID)
    cache_root = tmp_path / "cache"
    config = BaselineConfig(
        model_name=str(encoder_dir),
        input_size=32,
        batch_size=2,
        epochs=2,
        learning_rate=0.002,
        device="cpu",
        min_calibration_support=2,
        local_files_only=True,
        lora_blocks=1,
        lora_rank=4,
        lora_alpha=8,
        grad_accum=2,
    )
    run_dir = tmp_path / "lora_run"
    report = train(
        snapshot, library_root=library_root, run_dir=run_dir, config=config, cache_root=cache_root
    )
    assert report["trained_tags"] == [1]
    assert (run_dir / "summary.md").is_file()
    summary_text = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "LoRA 端到端微调" in summary_text
    assert "训练集 4" in summary_text

    artifact = read_artifact(run_dir / "best.pt")
    assert "lora_config" in artifact and "lora_state" in artifact
    assert artifact["lora_config"]["blocks"] == [1]

    # Resume to epoch 3 works cleanly with saved LoRA + EMA state.
    resumed = train(
        snapshot,
        library_root=library_root,
        run_dir=run_dir,
        config=replace(config, epochs=3),
        resume=True,
        cache_root=cache_root,
    )
    assert len(resumed["history"]) == 3

    # Inference merges LoRA into DINOv3 and caches LoRA-specific features cleanly.
    preds_1 = list(
        predict(
            sample_paths[:3],
            checkpoint_path=run_dir / "best.pt",
            device="cpu",
            batch_size=2,
            local_files_only=True,
            cache_root=cache_root,
        )
    )
    preds_2 = list(
        predict(
            sample_paths[:3],
            checkpoint_path=run_dir / "best.pt",
            device="cpu",
            batch_size=2,
            local_files_only=True,
            cache_root=cache_root,
        )
    )
    assert [p.sha256 for p in preds_1] == [p.sha256 for p in preds_2]


def test_replay_priority_tiers_anchor_reserve_and_negative_prioritization() -> None:
    """Verify prioritized ready-tag replay puts corrected/fresh rows first and reserves old anchors."""
    from astratag.ml.replay import (
        ReplayPriority,
        format_replay_priority_note,
        select_replay_indices,
    )
    from astratag.ml.snapshot import SnapshotRow

    # 100 ready-only rows for tag 1:
    # 0..79 baseline (80), 80..89 fresh (10), 90..94 corrected (5), 95..99 recent (5).
    rows = [
        SnapshotRow(f"{i:064x}", f"r{i}.png", f"g{i}", "train", (1,), (), ())
        for i in range(100)
    ]
    priority = ReplayPriority(
        corrected_shas=frozenset(f"{i:064x}" for i in range(90, 95)),
        fresh_shas=frozenset(f"{i:064x}" for i in range(80, 90)),
        recent_shas=frozenset(f"{i:064x}" for i in range(95, 100)),
    )

    # k = 20: anchor_reserve = 5, delta_budget = 15. All 5 corrected + all 10 fresh fit!
    picked = select_replay_indices(
        rows,
        {1},
        ratio=0.20,
        min_per_tag=20,
        max_per_tag=20,
        rng=torch.Generator().manual_seed(7),
        priority=priority,
    )
    assert len(picked) == 20
    assert set(range(80, 95)).issubset(picked)
    # Remaining 5 slots come from old pool (recent + baseline).
    old_picked = [idx for idx in picked if idx < 80 or idx >= 95]
    assert len(old_picked) == 5

    # Huge delta burst (30 corrected + 30 fresh, 40 baseline) with k = 20:
    # anchor_reserve = 5 -> delta_budget = 15 -> all 15 delta slots from corrected, 5 from baseline!
    burst_priority = ReplayPriority(
        corrected_shas=frozenset(f"{i:064x}" for i in range(70, 100)),
        fresh_shas=frozenset(f"{i:064x}" for i in range(40, 70)),
    )
    picked_burst_1 = select_replay_indices(
        rows,
        {1},
        ratio=0.20,
        min_per_tag=20,
        max_per_tag=20,
        rng=torch.Generator().manual_seed(11),
        priority=burst_priority,
    )
    picked_burst_2 = select_replay_indices(
        rows,
        {1},
        ratio=0.20,
        min_per_tag=20,
        max_per_tag=20,
        rng=torch.Generator().manual_seed(12),
        priority=burst_priority,
    )
    assert len(picked_burst_1) == 20
    assert sum(1 for idx in picked_burst_1 if 70 <= idx < 100) == 15
    assert sum(1 for idx in picked_burst_1 if idx < 40) == 5
    # Different epoch seeds rotate across the oversized corrected tier and old anchors.
    assert picked_burst_1 != picked_burst_2

    # Tiny k = 1, 2, 3 edge cases: delta wins (anchor_reserve = k // 4 == 0).
    for tiny_k in (1, 2, 3):
        picked_tiny = select_replay_indices(
            rows,
            {1},
            ratio=0.01,
            min_per_tag=tiny_k,
            max_per_tag=tiny_k,
            rng=torch.Generator().manual_seed(3),
            priority=priority,
        )
        assert len(picked_tiny) == tiny_k
        assert all(90 <= idx < 95 for idx in picked_tiny)

    # Already-seen recent archive only (no delta): capped at 25% of k so baseline keeps >=75%.
    recent_only_priority = ReplayPriority(
        recent_corrected_shas=frozenset(f"{i:064x}" for i in range(80, 90)),
        recent_shas=frozenset(f"{i:064x}" for i in range(90, 100)),
    )
    picked_recent = select_replay_indices(
        rows,
        {1},
        ratio=0.20,
        min_per_tag=20,
        max_per_tag=20,
        rng=torch.Generator().manual_seed(19),
        priority=recent_only_priority,
    )
    assert len(picked_recent) == 20
    # 20 // 4 == 5 slots from recent_corrected, 15 slots from baseline (0..79).
    assert sum(1 for idx in picked_recent if 80 <= idx < 90) == 5
    assert sum(1 for idx in picked_recent if idx < 80) == 15

    # Ratio 0.0 still skips ready-only rows completely.
    picked_zero = select_replay_indices(
        rows,
        {1},
        ratio=0.0,
        min_per_tag=20,
        max_per_tag=20,
        rng=torch.Generator().manual_seed(7),
        priority=priority,
    )
    # No unready or negative rows exist here so fallback returns all rows.
    assert len(picked_zero) == 100

    # Capped negatives (>512) also prioritize newly archived / corrected OUTOFTAG hard negatives.
    neg_rows = [
        SnapshotRow(f"{i:064x}", f"n{i}.png", f"gn{i}", "train", (), (1,), ())
        for i in range(600)
    ]
    neg_priority = ReplayPriority(
        corrected_shas=frozenset(f"{i:064x}" for i in range(590, 600)),
        fresh_shas=frozenset(f"{i:064x}" for i in range(580, 590)),
    )
    picked_neg = select_replay_indices(
        neg_rows,
        {1},
        ratio=0.20,
        min_per_tag=20,
        max_per_tag=120,
        rng=torch.Generator().manual_seed(21),
        priority=neg_priority,
    )
    assert len(picked_neg) == 512
    assert set(range(580, 600)).issubset(picked_neg)

    # Summary note formatting matches the active pool and respects ratio=0.0 / 1.0.
    assert "优先纳入新增/修正图 15 张（含人工修正 5 张）" == format_replay_priority_note(
        rows, {1}, priority
    ).lstrip(" |")
    assert "优先倾斜最近归档 20 张" == format_replay_priority_note(
        rows, {1}, recent_only_priority
    ).lstrip(" |")
    assert format_replay_priority_note(rows, {1}, priority, ratio=0.0) == ""
    assert format_replay_priority_note(rows, {1}, priority, ratio=1.0) == ""
    assert "优先纳入新增/修正图 20 张（含人工修正 10 张）" == format_replay_priority_note(
        neg_rows, {1}, neg_priority, ratio=0.0
    ).lstrip(" |")
    assert ReplayPriority.from_dict(priority.to_dict()) == priority
    assert ReplayPriority.from_dict(None).is_empty()
    assert ReplayPriority.from_dict({"corrected_shas": None}).is_empty()


def test_build_replay_priority_and_catalog_metadata(tmp_path: Path) -> None:
    """Verify snapshot delta detection ignores vocab churn and catalog tracks manual edits & last archive."""
    import sqlite3

    from astratag.ml.replay import build_replay_priority
    from astratag.ml.snapshot import Snapshot, SnapshotRow, SnapshotTag

    s0, s1, s2, s3, s4 = (f"{i:064x}" for i in range(1, 6))
    prior = Snapshot(
        tags=(SnapshotTag(1, "character", "g", "A"), SnapshotTag(2, "character", "g", "B")),
        rows=(
            SnapshotRow(s0, "0.png", "g0", "train", (1,), (2,), ()),
            SnapshotRow(s1, "1.png", "g1", "train", (1,), (2,), ()),
            SnapshotRow(s2, "2.png", "g2", "train", (1,), (2,), ()),
        ),
        seed=3407,
        fractions=(0.6, 0.2, 0.1, 0.1),
        catalog_id=_CATALOG_ID,
    )
    # Current snapshot adds brand-new tag 3 (causing broad negative 3 on old rows),
    # changes s1's positive tag from 1 -> 2, adds unseen s3 (edited) and s4 (unedited).
    current_rows = (
        SnapshotRow(s0, "0.png", "g0", "train", (1,), (2, 3), ()),
        SnapshotRow(s1, "1.png", "g1", "train", (2,), (1, 3), ()),
        SnapshotRow(s2, "2.png", "g2", "train", (1,), (2, 3), ()),
        SnapshotRow(s3, "3.png", "g3", "train", (1,), (2, 3), ()),
        SnapshotRow(s4, "4.png", "g4", "train", (1,), (2, 3), ()),
    )
    val_sha = f"{99:064x}"
    priority = build_replay_priority(
        (
            *current_rows,
            SnapshotRow(val_sha, "val.png", "gv", "val", (1,), (2, 3), ()),
        ),
        prior,
        current_tag_ids={1, 2, 3},
        manually_edited_shas=frozenset({s3, val_sha}),
        recent_archive_shas=frozenset({s2, s3, s4, val_sha}),
    )
    # s0 is unchanged despite gaining negative tag 3 -> baseline.
    # s1 had positive tag changed vs prior -> corrected.
    # s2 is unchanged vs prior but was in latest archive -> recent.
    # s3 is unseen + manually edited -> corrected.
    # s4 is unseen + unedited -> fresh.
    # val_sha is not in the train split -> ignored defensively.
    assert priority.corrected_shas == frozenset({s1, s3})
    assert priority.fresh_shas == frozenset({s4})
    assert priority.recent_shas == frozenset({s2})
    assert priority.recent_corrected_shas == frozenset()

    # Catalog replay_priority_metadata: distinguishes genuine manual edits from archive_output
    # confirmation, ignores undone edits, and isolates the latest contiguous archive session.
    from astratag.library import Library

    lib = Library(tmp_path / "lib")
    assert lib.replay_priority_metadata() == (frozenset(), frozenset())
    with pytest.raises(ValueError, match="session_gap_seconds"):
        lib.replay_priority_metadata(session_gap_seconds=-1.0)
    tag_a = lib.get_or_create_tag("character", "g", "A")
    tag_b = lib.get_or_create_tag("character", "g", "B")
    imported = []
    for idx in range(4):
        img = tmp_path / f"img_{idx}.png"
        Image.new("RGB", (16, 16), (idx * 50, 20, 40)).save(img)
        imported.append(lib.import_file(img).asset.sha256)

    old_sha, confirm_sha, edited_sha, undone_sha = imported
    # 1. Old archive session (will be backdated by 2 hours).
    lib.apply_batch([old_sha], present=[tag_a.id], state="archived", source="manual")
    with sqlite3.connect(lib.db_path) as conn:
        conn.execute("UPDATE batches SET created_at = '2026-01-01T00:00:00+00:00'")

    # 2. Model output staged on confirm_sha, edited_sha, undone_sha.
    for sha in (confirm_sha, edited_sha, undone_sha):
        lib.record_suggestions(
            sha,
            model_version="m1",
            threshold_version="t1",
            status="ready",
            scores={tag_a.id: 0.99},
            to_output=True,
        )
    # Manually edit edited_sha (change tag A -> tag B).
    lib.apply_batch([edited_sha], present=[tag_b.id], replace_present=True, source="manual")
    # Manually edit undone_sha then undo it.
    undone_batch = lib.apply_batch(
        [undone_sha], present=[tag_b.id], replace_present=True, source="manual"
    )
    assert undone_batch is not None
    lib.undo_batch(undone_batch)
    # Archive all three in the latest session via archive_output (pure confirmation for confirm_sha & undone_sha).
    archived_count, remaining = lib.archive_output()
    assert archived_count == 3 and remaining == 0

    edited_shas, recent_shas = lib.replay_priority_metadata(session_gap_seconds=600.0)
    assert edited_sha in edited_shas
    assert old_sha in edited_shas  # present=[tag_a] added during manual archive
    assert confirm_sha not in edited_shas  # pure model_output confirmation is NOT a manual edit
    assert undone_sha not in edited_shas  # undone edit is excluded
    assert recent_shas == frozenset({confirm_sha, edited_sha, undone_sha})
    assert old_sha not in recent_shas

    # Also test file-backed output_archive (dataset_archive source) for both unedited and edited files.
    input_dir = tmp_path / "input"
    dataset_dir = tmp_path / "dataset"
    input_dir.mkdir()
    dataset_dir.mkdir()
    file_unedited = input_dir / "unedited.png"
    file_edited = input_dir / "edited.png"
    Image.new("RGB", (16, 16), (10, 200, 30)).save(file_unedited)
    Image.new("RGB", (16, 16), (200, 10, 30)).save(file_edited)
    sha_file_unedited = lib.import_file(file_unedited, source_kind="workflow_input").asset.sha256
    sha_file_edited = lib.import_file(file_edited, source_kind="workflow_input").asset.sha256
    for sha in (sha_file_unedited, sha_file_edited):
        lib.record_suggestions(
            sha,
            model_version="m1",
            threshold_version="t1",
            status="ready",
            scores={tag_a.id: 0.99},
            to_output=True,
        )
    lib.apply_batch([sha_file_edited], present=[tag_b.id], replace_present=True, source="manual")
    # Backdate earlier archive session so dataset_archive forms a distinct newest session.
    with sqlite3.connect(lib.db_path) as conn:
        conn.execute("UPDATE batches SET created_at = '2026-01-02T00:00:00+00:00'")
    from astratag.library.output_archive import archive_output_to_dataset

    archive_res = archive_output_to_dataset(lib, input_root=input_dir, dataset_root=dataset_dir)
    assert archive_res.archived == 2 and not archive_res.errors
    edited_shas_2, recent_shas_2 = lib.replay_priority_metadata(session_gap_seconds=600.0)
    assert sha_file_edited in edited_shas_2
    assert sha_file_unedited not in edited_shas_2
    assert recent_shas_2 == frozenset({sha_file_unedited, sha_file_edited})

    # Verify post-rebuild filtering, GUI non-archive confirmation exclusion, and suggestion edits.
    with sqlite3.connect(lib.db_path) as conn:
        max_batch = conn.execute("SELECT MAX(id) FROM batches").fetchone()[0]
        conn.execute(
            "INSERT OR REPLACE INTO library_metadata(key, value) VALUES ('label_rebuild_batch', ?)",
            (str(max_batch),),
        )
    # Earlier manual edits before label_rebuild_batch are no longer counted as active edits.
    edited_after_rebuild, _ = lib.replay_priority_metadata(session_gap_seconds=600.0)
    assert edited_after_rebuild == frozenset()

    gui_confirm_path = tmp_path / "gui_confirm.png"
    suggestion_fix_path = tmp_path / "suggestion_fix.png"
    Image.new("RGB", (16, 16), (40, 80, 120)).save(gui_confirm_path)
    Image.new("RGB", (16, 16), (120, 80, 40)).save(suggestion_fix_path)
    sha_gui_confirm = lib.import_file(gui_confirm_path).asset.sha256
    sha_suggestion_fix = lib.import_file(suggestion_fix_path).asset.sha256
    for sha in (sha_gui_confirm, sha_suggestion_fix):
        lib.record_suggestions(
            sha,
            model_version="m1",
            threshold_version="t1",
            status="ready",
            scores={tag_a.id: 0.99},
            to_output=True,
        )
    # Mirror Library GUI "保存并归档" without tag edits: unlabeled -> review (model_output -> manual).
    lib.apply_batch([sha_gui_confirm], present=[tag_a.id], state="review", source="manual")
    # Reject a wrong model suggestion via review_suggestion (source='suggestion').
    sug_id = lib.get_suggestions(sha_suggestion_fix)[0].suggestions[0].id
    lib.review_suggestion(sug_id, accept=False, confirm_absent=True)

    edited_post, _ = lib.replay_priority_metadata(session_gap_seconds=600.0)
    assert sha_gui_confirm not in edited_post
    assert sha_suggestion_fix in edited_post


def test_replay_priority_end_to_end_training_and_resume(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify train() persists replay_priority in latest.pt (weights_only=True) and resumes cleanly."""
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    from astratag.ml.artifacts import load_weights
    from astratag.ml.replay import ReplayPriority

    encoder_dir = tmp_path / "tiny_dinov3"
    DINOv3ViTModel(
        DINOv3ViTConfig(
            image_size=32,
            patch_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=2,
            num_hidden_layers=2,
            num_register_tokens=1,
        )
    ).save_pretrained(encoder_dir)

    library_root = tmp_path / "library"
    library_root.mkdir()
    rows = []
    prior_splits = {}
    for split_index, split in enumerate(("train", "val", "calibration")):
        for index in range(4):
            path = library_root / f"{split}-{index}.png"
            present = index < 2
            rgb = (230 if present else 20, split_index * 10 + index, 20 if present else 230)
            Image.new("RGB", (32, 32), rgb).save(path)
            sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            rows.append(
                _asset(sha256, path.name, annotations={1: "present" if present else "absent"})
            )
            prior_splits[sha256] = split

    prior_snapshot = build_snapshot(
        rows, [_tag(1)], legacy_split_by_sha=prior_splits, catalog_id=_CATALOG_ID
    )
    run_v1 = tmp_path / "run_v1"
    base_cfg = BaselineConfig(
        model_name=str(encoder_dir),
        input_size=32,
        batch_size=2,
        epochs=2,
        learning_rate=0.002,
        device="cpu",
        min_calibration_support=2,
        local_files_only=True,
    )
    train(prior_snapshot, library_root=library_root, run_dir=run_v1, config=base_cfg)

    # Add two newly archived training images and train v2 with replay enabled.
    new_shas = []
    for idx in range(2):
        path = library_root / f"new-train-{idx}.png"
        Image.new("RGB", (32, 32), (240, 10 + idx, 10)).save(path)
        sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(_asset(sha256, path.name, annotations={1: "present"}))
        prior_splits[sha256] = "train"
        new_shas.append(sha256)

    v2_snapshot = build_snapshot(
        rows,
        [_tag(1)],
        legacy_split_by_sha=prior_splits,
        catalog_id=_CATALOG_ID,
        previous=prior_snapshot,
    )
    run_v2 = tmp_path / "run_v2"
    v2_cfg = replace(base_cfg, epochs=2, ready_replay_ratio=0.5, ready_replay_min=1, ready_replay_max=4)
    # Deliberately omit prior_snapshot so _resolve_replay_priority auto-loads run_v1/snapshot.json.
    train(
        v2_snapshot,
        library_root=library_root,
        run_dir=run_v2,
        config=v2_cfg,
        initialize_from=run_v1 / "best.pt",
    )
    ckpt = load_weights(run_v2 / "latest.pt")
    assert isinstance(ckpt, dict)
    saved_priority = ReplayPriority.from_dict(ckpt.get("replay_priority"))
    assert saved_priority.fresh_shas == frozenset(new_shas)
    assert ckpt.get("ready_tag_ids") == [1]

    # Resuming standalone continued training preserves BOTH ready_tag_ids and replay_priority.
    caplog.clear()
    with caplog.at_level("INFO", logger="astratag.ml.training"):
        resumed = train(
            v2_snapshot,
            library_root=library_root,
            run_dir=run_v2,
            config=replace(v2_cfg, epochs=3),
            resume=True,
        )
    assert len(resumed["history"]) == 3
    assert "优先纳入新增归档图 2 张" in caplog.text
    assert "未检测到已有达标标签" not in caplog.text
    resumed_ckpt = load_weights(run_v2 / "latest.pt")
    assert isinstance(resumed_ckpt, dict)
    assert resumed_ckpt.get("ready_tag_ids") == [1]
    assert ReplayPriority.from_dict(resumed_ckpt.get("replay_priority")) == saved_priority

    # Also verify the LoRA training path persists ready_tag_ids + replay_priority and resumes cleanly.
    run_lora_v2 = tmp_path / "run_lora_v2"
    lora_cfg = replace(
        v2_cfg,
        epochs=2,
        lora_blocks=1,
        lora_rank=4,
        lora_alpha=8,
        grad_accum=1,
    )
    explicit_priority = ReplayPriority(
        corrected_shas=frozenset({new_shas[0]}),
        fresh_shas=frozenset({new_shas[1]}),
    )
    train(
        v2_snapshot,
        library_root=library_root,
        run_dir=run_lora_v2,
        config=lora_cfg,
        initialize_from=run_v1 / "best.pt",
        prior_snapshot=prior_snapshot,
        replay_priority=explicit_priority,
    )
    lora_ckpt = load_weights(run_lora_v2 / "latest.pt")
    assert isinstance(lora_ckpt, dict)
    assert lora_ckpt.get("ready_tag_ids") == [1]
    assert ReplayPriority.from_dict(lora_ckpt.get("replay_priority")) == explicit_priority
    caplog.clear()
    with caplog.at_level("INFO", logger="astratag.ml.lora_trainer"):
        lora_resumed = train(
            v2_snapshot,
            library_root=library_root,
            run_dir=run_lora_v2,
            config=replace(lora_cfg, epochs=3),
            resume=True,
        )
    assert len(lora_resumed["history"]) == 3
    assert "优先纳入新增/修正图 2 张（含人工修正 1 张）" in caplog.text
    assert "未检测到已有达标标签" not in caplog.text
    lora_resumed_ckpt = load_weights(run_lora_v2 / "latest.pt")
    assert isinstance(lora_resumed_ckpt, dict)
    assert lora_resumed_ckpt.get("ready_tag_ids") == [1]
    assert ReplayPriority.from_dict(lora_resumed_ckpt.get("replay_priority")) == explicit_priority


def test_train_catalog_wires_replay_priority_end_to_end(tmp_path: Path) -> None:
    """Verify train_catalog() passes catalog edit/archive metadata into ReplayPriority and latest.pt."""
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    from astratag.library import Library
    from astratag.library.output_archive import archive_output_to_dataset
    from astratag.ml.artifacts import load_weights
    from astratag.ml.registry import activate_unified_model, register_model, registry_path
    from astratag.ml.replay import ReplayPriority
    from astratag.ml.snapshot import load_snapshot
    from astratag.ml.workflow import train_catalog

    encoder_dir = tmp_path / "tiny_dinov3"
    DINOv3ViTModel(
        DINOv3ViTConfig(
            image_size=32,
            patch_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=2,
            num_hidden_layers=2,
            num_register_tokens=1,
        )
    ).save_pretrained(encoder_dir)

    project = tmp_path / "project"
    lib = Library(project / "datasets" / "library")
    tag_a = lib.get_or_create_tag("character", "grp", "A")
    tag_b = lib.get_or_create_tag("character", "grp", "B")

    # Seed v1 dataset with well-separated colors for A vs B across train/val/calibration.
    seed_dir = tmp_path / "seed"
    seed_dir.mkdir()
    prior_splits: dict[str, str] = {}
    for split_idx, split in enumerate(("train", "val", "calibration")):
        for idx in range(4):
            is_a = idx < 2
            path = seed_dir / f"{split}_{idx}.png"
            rgb = (235 if is_a else 15, split_idx * 15 + idx, 15 if is_a else 235)
            Image.new("RGB", (32, 32), rgb).save(path)
            sha = lib.import_file(path).asset.sha256
            lib.apply_batch(
                [sha],
                present=[tag_a.id if is_a else tag_b.id],
                absent=[tag_b.id if is_a else tag_a.id],
                state="archived",
                source="legacy_confirmed",
            )
            prior_splits[sha] = split

    tags, snap_assets = lib.snapshot_data(training_only=True, accepted_labels=True)
    v1_snapshot = build_snapshot(
        snap_assets,
        tags,
        legacy_split_by_sha=prior_splits,
        catalog_id=lib.catalog_id,
        accepted_labels=True,
    )
    run_v1 = project / "logs" / "multilabel-runs" / "unified-v1"
    v1_cfg = BaselineConfig(
        model_name=str(encoder_dir),
        input_size=32,
        batch_size=2,
        epochs=2,
        learning_rate=0.002,
        device="cpu",
        min_calibration_support=2,
        local_files_only=True,
    )
    train(v1_snapshot, library_root=lib.root, run_dir=run_v1, config=v1_cfg)
    reg = registry_path(project, lib.catalog_id)
    v1_model = register_model(reg, lib.catalog_id, run_v1, name="unified-v1")
    activate_unified_model(reg, v1_model)

    # Archive a fresh batch of Output images: 4 unedited, 4 GUI-confirmed, 4 manually corrected.
    input_dir = tmp_path / "input"
    dataset_dir = tmp_path / "dataset"
    input_dir.mkdir()
    dataset_dir.mkdir()
    unedited_shas: set[str] = set()
    confirmed_shas: set[str] = set()
    corrected_shas: set[str] = set()
    for idx in range(4):
        for bucket, color_g, target_set in (
            ("unedited", 60 + idx, unedited_shas),
            ("confirmed", 110 + idx, confirmed_shas),
            ("corrected", 160 + idx, corrected_shas),
        ):
            p = input_dir / f"{bucket}_{idx}.png"
            Image.new("RGB", (32, 32), (240, color_g, 15)).save(p)
            sha = lib.import_file(p, source_kind="workflow_input").asset.sha256
            lib.record_suggestions(
                sha,
                model_version="v1",
                threshold_version="t1",
                status="ready",
                scores={tag_a.id: 0.99},
                to_output=True,
            )
            if bucket == "confirmed":
                lib.apply_batch([sha], present=[tag_a.id], state="review", source="manual")
            elif bucket == "corrected":
                lib.apply_batch(
                    [sha], present=[tag_b.id], replace_present=True, source="manual"
                )
            target_set.add(sha)

    res = archive_output_to_dataset(lib, input_root=input_dir, dataset_root=dataset_dir)
    assert res.archived == 12 and not res.errors

    report = train_catalog(
        lib,
        project,
        epochs=2,
        batch_size=2,
        device="cpu",
        lora_blocks=0,
        ready_replay_ratio=0.2,
        ready_replay_min=1,
        ready_replay_max=10,
        realtime_register=False,
    )
    run_v2 = Path(str(report["run_dir"]))
    v2_snap = load_snapshot(run_v2 / "snapshot.json")
    v2_train_shas = {row.sha256 for row in v2_snap.rows if row.split == "train"}
    ckpt = load_weights(run_v2 / "latest.pt")
    assert isinstance(ckpt, dict)
    saved_priority = ReplayPriority.from_dict(ckpt.get("replay_priority"))

    expected_corrected = corrected_shas & v2_train_shas
    expected_fresh = (unedited_shas | confirmed_shas) & v2_train_shas
    assert expected_corrected, "expected at least one corrected image in train split"
    assert expected_fresh, "expected at least one fresh image in train split"
    assert saved_priority.corrected_shas == expected_corrected
    assert saved_priority.fresh_shas == expected_fresh
    assert set(ckpt.get("ready_tag_ids", ())) == {tag_a.id, tag_b.id}


def test_ranking_report_and_calibration_diagnostic_fields() -> None:
    """Verify ranking_report and calibrate_thresholds populate plain-language diagnostics."""
    from astratag.ml.metrics import ranking_report

    # Tag 1: clear separation; Tag 2: zero hits >= 0.50 on val.
    val_logits = torch.tensor(
        [
            [4.0, -3.0],
            [3.0, -2.5],
            [-3.0, -1.0],
            [-4.0, -4.0],
        ]
    )
    val_targets = torch.tensor(
        [
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
        ]
    )
    val_known = torch.ones_like(val_targets, dtype=torch.bool)
    report = ranking_report(val_logits, val_targets, val_known, [1, 2], torch.tensor([True, True]))
    tag1 = report["per_tag"]["1"]
    tag2 = report["per_tag"]["2"]
    assert tag1["precision"] == 1.0
    assert tag1["recall"] == 1.0
    assert tag1["f1"] == 1.0
    assert tag2["precision"] is None
    assert tag2["recall"] == 0.0
    assert tag2["f1"] == 0.0
    assert report["macro_precision"] == 1.0
    assert report["macro_recall"] == 0.5
    assert report["macro_f1"] == 0.5

    # Calibration diagnostics across:
    # Tag 1 (ready), Tag 2 (only 2 positive groups vs min_support=4),
    # Tag 3 (low precision), Tag 4 (zero covered groups above cutoff).
    cal_logits = torch.tensor(
        [
            [4.0, 4.0, 1.0, -4.0],
            [3.5, 4.0, 1.0, -4.0],
            [3.2, -4.0, 1.0, -4.0],
            [3.1, -4.0, 1.0, -4.0],
            [-4.0, -4.0, 1.0, -4.0],
            [-4.0, -4.0, 1.0, -4.0],
            [-4.0, -4.0, -4.0, -4.0],
            [-4.0, -4.0, -4.0, -4.0],
        ]
    )
    cal_targets = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ]
    )
    cal_known = torch.ones_like(cal_targets, dtype=torch.bool)
    cal_groups = [f"g{i}" for i in range(8)]
    cal = calibrate_thresholds(
        cal_logits,
        cal_targets,
        cal_known,
        cal_groups,
        [1, 2, 3, 4],
        torch.tensor([True, True, True, True]),
        precision=0.95,
        min_support=4,
    )
    assert cal["1"]["status"] == "ready"
    assert cal["1"]["positive_groups"] == 4
    assert cal["1"]["observed_recall"] == 1.0
    assert cal["1"]["best_precision"] == 1.0
    assert cal["1"]["best_recall"] == 1.0
    assert cal["1"]["max_groups_at_target_precision"] == 4
    assert cal["1"]["max_covered_groups"] == 4

    assert cal["2"]["status"] == "precision_or_coverage_target_unmet"
    assert cal["2"]["positive_groups"] == 2
    assert cal["2"]["observed_recall"] is None
    assert cal["2"]["max_groups_at_target_precision"] == 2
    assert cal["2"]["best_precision"] == 1.0

    assert cal["3"]["status"] == "precision_or_coverage_target_unmet"
    assert cal["3"]["positive_groups"] == 2
    assert cal["3"]["max_groups_at_target_precision"] == 0
    assert cal["3"]["max_covered_groups"] == 6
    assert cal["3"]["best_precision"] is not None and cal["3"]["best_precision"] < 0.5

    assert cal["4"]["status"] == "precision_or_coverage_target_unmet"
    assert cal["4"]["max_covered_groups"] == 0
    assert cal["4"]["best_precision"] is None
    assert cal["4"]["best_recall"] == 0.0




