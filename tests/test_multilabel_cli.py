"""Run the real local encoder, trainer and suggestion commands on synthetic images."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from astratag.core.image_files import sha256_file
from astratag.library import Library
from astratag.library.legacy_import import ORIGINAL_LABEL_MAP
from astratag.library.output_archive import archive_output_to_dataset
from astratag.ml.registry import (
    activate_unified_model,
    get_unified_model,
    list_models,
    register_model,
    registry_path,
)
from astratag.ml.snapshot import build_snapshot, load_snapshot, write_snapshot
from astratag.ml.workflow import infer_input, train_catalog

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _command(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "-1",
        "HF_HUB_OFFLINE": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONUTF8": "1",
    }
    return subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "astratag" / "cli" / "multilabel.py"),
            "--library",
            str(root),
            *args,
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=75,
    )


def _success(result: subprocess.CompletedProcess[str]) -> dict[str, object]:
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_reviewed_pilot_inherits_splits_without_an_active_model(tmp_path: Path) -> None:
    catalog = Library(tmp_path / "library")
    foreign = Library(tmp_path / "other")
    tag = catalog.get_or_create_tag("character", "demo", "Actor")
    path = tmp_path / "image.png"
    Image.new("RGB", (8, 8)).save(path)
    sha = catalog.import_file(path).asset.sha256
    catalog.apply_batch([sha], present=[tag.id], reviewed_scope=[tag.id])
    tags, rows = catalog.snapshot_data()
    logs = tmp_path / "logs"
    previous = logs / "multilabel-runs" / "old" / "snapshot.json"
    trial = logs / "character-trials" / catalog.catalog_id / "pilot" / "snapshot.json"
    unrelated = logs / "multilabel-runs" / "other" / "snapshot.json"
    for target, identity, split in (
        (previous, catalog.catalog_id, "val"),
        (unrelated, foreign.catalog_id, "train"),
    ):
        write_snapshot(
            build_snapshot(rows, tags, catalog_id=identity, legacy_split_by_sha={sha: split}),
            target,
        )
    args = ("--legacy-project", str(tmp_path))
    report = _success(_command(catalog.root, "review-status", *args))
    assert report["tags"][0]["val"]["positive_groups"] == 1
    assert report["tags"][0]["train"]["positive_groups"] == 0
    write_snapshot(
        build_snapshot(
            rows, tags, catalog_id=catalog.catalog_id, legacy_split_by_sha={sha: "train"}
        ),
        trial,
    )
    frozen = tmp_path / "conflict.json"
    _success(_command(catalog.root, "snapshot", "--reviewed-only", "--output", str(frozen), *args))
    assert load_snapshot(frozen).rows[0].split == "quarantine"
    rejected = _command(catalog.root, "review-status", "--previous", str(unrelated), *args)
    assert rejected.returncode == 2 and "another catalog" in rejected.stderr


def test_review_status_counts_accepted_labels_and_strict_snapshot_uses_reviewed_only(
    tmp_path: Path,
) -> None:
    catalog = Library(tmp_path / "library")
    tag = catalog.get_or_create_tag("character", "demo", "Actor")
    other = catalog.get_or_create_tag("character", "demo", "DirectoryTagged")
    outside = catalog.get_or_create_tag("character", "", "OUTOFTAG")
    shas = []
    for index in range(6):
        path = tmp_path / f"sample-{index}.png"
        Image.new("RGB", (12, 12), (index, 0, 0)).save(path)
        shas.append(catalog.import_file(path).asset.sha256)
    catalog.apply_batch(shas[:2], present=[tag.id], reviewed_scope=[tag.id], group_id="variants")
    catalog.apply_batch([shas[2]], reviewed_scope=[tag.id])
    catalog.apply_batch([shas[3]], present=[tag.id], reviewed_scope=[tag.id])
    catalog.apply_batch([shas[4]], present=[other.id], source="original_folder")
    catalog.apply_batch([shas[5]], present=[outside.id], reviewed_scope=[outside.id])
    manifest = tmp_path / "logs" / "previous-single-label" / "split_manifest.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        "".join(
            json.dumps({"sha256": sha, "split": "train" if index < 3 else "val"}) + "\n"
            for index, sha in enumerate(shas)
        ),
        encoding="utf-8",
    )
    common = ("--legacy-project", str(tmp_path))
    status = _success(_command(catalog.root, "review-status", *common))
    assert status["evidence_policy"] == "accepted_labels"
    assert [item["id"] for item in status["tags"]] == [tag.id, other.id]
    assert status["tags"][0]["train"] == {"positive_groups": 1, "negative_groups": 1}
    assert status["tags"][0]["val"] == {"positive_groups": 1, "negative_groups": 2}
    assert status["tags"][0]["missing"] == []
    assert status["can_trial_train"]
    assert status["tags"][1]["val"] == {"positive_groups": 1, "negative_groups": 1}
    assert set(status["tags"][1]["missing"]) == {"train.positive_groups", "train.negative_groups"}
    assert all("test" not in item and "calibration" not in item for item in status["tags"])
    rejected = _command(catalog.root, "review-status", *common, "--tag-id", str(outside.id))
    assert rejected.returncode == 2
    trial_dir = tmp_path / "trial"
    trial = _command(
        catalog.root,
        "trial-train",
        *common,
        "--tag-id",
        str(other.id),
        "--run-dir",
        str(trial_dir),
    )
    assert trial.returncode == 2 and "review-status" in trial.stderr
    assert not trial_dir.exists()

    path = tmp_path / "strict.json"
    _success(
        _command(catalog.root, "snapshot", "--reviewed-only", "--output", str(path), *common)
    )
    snapshot = load_snapshot(path)
    assert snapshot.reviewed_only
    unknown = [row for row in snapshot.rows if row.sha256 in shas[4:]]
    assert len(unknown) == 2
    assert all(not row.positive_tag_ids and not row.negative_tag_ids for row in unknown)


def test_full_cli_handoff_uses_local_encoder_and_keeps_suggestions_separate(tmp_path: Path) -> None:
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    root = tmp_path / "catalog"
    catalog = Library(root)
    tag = catalog.get_or_create_tag("character", "demo", "Character A")
    evidence = []
    for split_idx, split in enumerate(("train", "val", "calibration", "test")):
        for present in (False, True):
            path = tmp_path / f"{split}-{present}.png"
            image = Image.new("RGB", (36, 28), color=(100 + split_idx, 130, 160))
            ImageDraw.Draw(image).rectangle(
                (2, 2, 15, 25) if present else (19, 2, 32, 25), fill="yellow"
            )
            image.save(path)
            sha = catalog.import_file(path).asset.sha256
            annotations = {"present": [tag.id]} if present else {"absent": [tag.id]}
            catalog.apply_batch([sha], **annotations, reviewed_scope=[tag.id], state="review")
            evidence.append({"sha256": sha, "split": split})

    manifest = tmp_path / "logs" / "old" / "split_manifest.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("".join(json.dumps(row) + "\n" for row in evidence), encoding="utf-8")
    encoder = tmp_path / "tiny_encoder"
    DINOv3ViTModel(
        DINOv3ViTConfig(
            image_size=32,
            patch_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_attention_heads=2,
            num_hidden_layers=1,
            num_register_tokens=1,
        )
    ).save_pretrained(encoder)

    snapshot = tmp_path / "snapshot.json"
    frozen = _success(
        _command(root, "snapshot", "--legacy-project", str(tmp_path), "--output", str(snapshot))
    )
    assert frozen["legacy_manifests"] == 1
    run = tmp_path / "run"
    cache_root = tmp_path / "cache" / "multilabel"
    result = _success(
        _command(
            root,
            "train",
            "--snapshot",
            str(snapshot),
            "--run-dir",
            str(run),
            "--cache-root",
            str(cache_root),
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--input-size",
            "32",
            "--batch-size",
            "2",
            "--model-name",
            str(encoder),
            "--min-calibration-support",
            "1",
            "--threshold-precision",
            "0.5",
        )
    )
    assert result["snapshot_sha256"] == frozen["sha256"]
    assert result["trained_tags"] == [tag.id]
    assert (run / "latest.pt").is_file()
    assert len(list(cache_root.rglob("*.webp"))) == 6
    registry = registry_path(tmp_path, catalog.catalog_id)
    registered = register_model(registry, catalog.catalog_id, run)
    activate_unified_model(registry, registered)
    original_weights = sha256_file(registered.checkpoint)

    partial = catalog.get_or_create_tag("character", "pilot", "Partial evidence")
    # Both polarities exist in train, but validation has no reviewed negative.
    catalog.apply_batch([evidence[0]["sha256"]], absent=[partial.id], reviewed_scope=[partial.id])
    catalog.apply_batch(
        [evidence[1]["sha256"], evidence[3]["sha256"]],
        present=[partial.id],
        reviewed_scope=[partial.id],
    )
    scope = (
        "--tag-id",
        str(tag.id),
        "--tag-id",
        str(partial.id),
        "--previous",
        str(snapshot),
        "--legacy-project",
        str(tmp_path),
    )
    status = _success(_command(root, "review-status", *scope))
    missing = {item["id"]: item["missing"] for item in status["tags"]}
    assert missing == {tag.id: [], partial.id: ["val.negative_groups"]}
    trial_run = tmp_path / "trial-run"
    trial = _success(
        _command(
            root,
            "trial-train",
            *scope,
            "--run-dir",
            str(trial_run),
            "--cache-root",
            str(cache_root),
            "--device",
            "cpu",
            "--epochs",
            "1",
            "--input-size",
            "32",
            "--batch-size",
            "2",
            "--model-name",
            str(encoder),
        )
    )
    strict = load_snapshot(trial_run / "snapshot.json")
    assert strict.evidence_policy == "accepted_labels"
    assert trial["snapshot_sha256"] == status["snapshot_sha256"] == strict.sha256
    assert trial["validation"]["supported_tags"] == 1
    assert Path(trial["run_dir"]) == trial_run
    report = json.loads((trial_run / "report.json").read_text(encoding="utf-8"))
    assert report["trained_tags"] == [tag.id]
    assert report["calibration"][str(partial.id)]["status"] == "no_training_support"
    assert (trial_run / "best.pt").is_file() and (trial_run / "latest.pt").is_file()
    assert get_unified_model(registry) == registered
    assert list_models(registry) == [registered]
    assert sha256_file(registered.checkpoint) == original_weights

    target = evidence[3]["sha256"]
    original = catalog.get_annotations(target)
    alias = tmp_path / "val-True-excluded.png"
    shutil.copyfile(tmp_path / "train-True.png", alias)
    excluded = catalog.import_file(alias).asset.sha256
    assert excluded != target
    catalog.apply_batch((excluded,), state="excluded")
    predicted = _success(
        _command(
            root,
            "predict",
            "--checkpoint",
            str(run / "best.pt"),
            "--state",
            "all",
            "--dataset",
            "demo",
            "--tag-id",
            str(tag.id),
            "--source-query",
            "val-True",
            "--limit",
            "1",
            "--device",
            "cpu",
        )
    )
    assert predicted["statuses"]["ready"] + predicted["statuses"]["review"] == 1
    assert catalog.get_annotations(target) == original
    assert catalog.get_suggestions(target)[0].model_version == result["model_version"]
    assert catalog.get_suggestions(excluded) == []

    another = Library(tmp_path / "different_catalog")
    another.get_or_create_tag("character", "demo", "Character A")
    rejected = _command(
        another.root, "predict", "--checkpoint", str(run / "best.pt"), "--device", "cpu"
    )
    assert rejected.returncode == 2
    assert "checkpoint belongs to another catalog" in rejected.stderr

    for row in evidence:
        catalog.apply_batch((row["sha256"],), state="archived")
    new_input = tmp_path / "input" / "new.png"
    new_input.parent.mkdir()
    Image.new("RGB", (37, 31), "violet").save(new_input)
    shutil.copyfile(new_input, new_input.with_name("duplicate.png"))
    predicted = infer_input(
        catalog, tmp_path, registered.id, device="cpu", batch_size=2, fallback_candidates=1
    )
    digest = sha256_file(new_input)
    suggestions = catalog.get_suggestions(digest, output_only=True)[0]
    tagged = bool(suggestions.suggestions) and suggestions.status == "ready"
    assert predicted["output"] == 1 and predicted["duplicates"] == 1
    assert predicted["no_tags"] == int(not tagged)
    output = catalog.list_assets(output_view="all")
    assert [asset.sha256 for asset in output] == [digest]
    assert catalog.get_annotations(digest) == {}
    assert suggestions.suggestions
    other = catalog.get_or_create_tag("character", "other", "Character B")
    catalog.apply_batch((target,), present=(other.id,))
    mapping = tmp_path / ORIGINAL_LABEL_MAP
    mapping.parent.mkdir(parents=True)
    mapping.write_text(
        json.dumps(
            [
                {
                    "dataset": "band",
                    "folder": "example",
                    "tags": [{"kind": tag.kind, "namespace": tag.namespace, "name": tag.name}],
                }
            ]
        ),
        encoding="utf-8",
    )
    continued = train_catalog(
        catalog,
        tmp_path,
        from_model=registered.id,
        groups=["band"],
        epochs=1,
        batch_size=2,
        device="cpu",
    )
    new_snapshot = load_snapshot(Path(continued["run_dir"]) / "snapshot.json")
    previous_roles = {row.sha256: row.split for row in load_snapshot(run / "snapshot.json").rows}
    assert continued["trained_tags"] == 1
    assert [entry.id for entry in new_snapshot.tags] == [tag.id]
    assert (registry / continued["model"] / "best.pt").is_file()
    assert digest not in {row.sha256 for row in new_snapshot.rows}
    assert all(previous_roles[row.sha256] == row.split for row in new_snapshot.rows)

    # Registered weights remain usable immediately after deleting their trained label.
    catalog.delete_tag(tag.id)
    predicted = infer_input(
        catalog, tmp_path, registered.id, device="cpu", batch_size=2, fallback_candidates=1
    )
    assert predicted["output"] == 1
    assert predicted["no_tags"] == 1
    assert catalog.get_suggestions(digest, output_only=True)[0].suggestions == ()
    assert (registry / registered.id / "best.pt").is_file()
    # Review an abstention, archive the corrected original, then find it in the dataset.
    assert [asset.sha256 for asset in catalog.list_assets(output_view="untagged")] == [digest]
    catalog.apply_batch([digest], present=[other.id])
    dataset_root = tmp_path / "f-datasets"
    dataset_root.mkdir()
    archived = archive_output_to_dataset(
        catalog, input_root=new_input.parent, dataset_root=dataset_root,
        out_of_tag_root=tmp_path / "datasets",
    )
    assert (archived.archived, archived.remaining, archived.removed_inputs, archived.errors) == (
        1, 0, 2, ()
    )
    assert sha256_file(catalog.asset_path(digest)) == digest
    assert catalog.asset_path(digest).parent == dataset_root / other.namespace
    assert digest in {asset.sha256 for asset in catalog.training_assets(other.namespace)}
