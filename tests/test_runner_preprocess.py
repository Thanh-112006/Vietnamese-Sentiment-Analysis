import csv
import json
import re
import sys
from hashlib import sha256
from unittest.mock import Mock, call

import pytest
import yaml

from scripts import run_experiment
from sentiment.models.base import BaseSentimentModel
from sentiment.models.tfidf_lr import TfidfLogisticRegression
from sentiment.preprocess import segment
from sentiment.train import predict_condition
from sentiment.utils.config import load_config


def _write_examples(path, split, rows, *, processed):
    columns = ["id", "split", "text", "label_id"]
    if processed:
        columns.insert(2, "text_raw")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for sample_id, text, label in rows:
            row = {"id": sample_id, "split": split, "text": text, "label_id": label}
            if processed:
                row["text_raw"] = f"  {text}  "
            writer.writerow(row)


@pytest.mark.parametrize("use_segment", [False, True])
def test_runner_passes_csv_text_to_fit_and_predict_once_per_sample(tmp_path, monkeypatch, use_segment):
    processed = tmp_path / "processed"
    noisy = tmp_path / "noisy"
    processed.mkdir()
    noisy.mkdir()
    config_path = tmp_path / "model.yaml"
    config_path.write_text(yaml.safe_dump({
        "model_name": "tfidf_lr",
        "use_segment": use_segment,
        "paths": {
            "processed_data": str(processed), "noisy_data": str(noisy),
            "experiments": str(tmp_path / "experiments"),
        },
    }), encoding="utf-8")

    train = [("train_000001", "Giảng viên tốt.", 2), ("train_000002", "Chưa ổn.", 0)]
    dev = [("dev_000001", "Cần cải thiện.", 0)]
    _write_examples(processed / "train.csv", "train", train, processed=True)
    _write_examples(processed / "dev.csv", "dev", dev, processed=True)

    # Đầu ra giả có dấu hiệu riêng để phát hiện cả tách hai lần và bỏ qua kết quả tách.
    tokenizer = Mock(side_effect=lambda text: f"seg({text})")
    monkeypatch.setattr(segment, "segment_text", tokenizer)
    model = Mock(spec=BaseSentimentModel)
    model.predict_proba.return_value = [[0.8, 0.1, 0.1]]
    monkeypatch.setattr("sentiment.models.tfidf_lr.TfidfLogisticRegression", lambda *, seed: model)
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--config", str(config_path)])
    run_experiment.main()

    def expected_texts(rows):
        return [f"seg({text})" if use_segment else text for _, text, _ in rows]

    model.fit.assert_called_once_with(
        expected_texts(train), [2, 0], dev_texts=expected_texts(dev), dev_labels=[0]
    )
    model.predict_proba.assert_called_once_with(expected_texts(dev))
    assert model.save.call_args.args[0].is_dir()
    assert tokenizer.call_args_list == ([call(text) for _, text, _ in dev + train] if use_segment else [])

    config = load_config(config_path, base_path="configs/base.yaml")
    conditions = {
        "clean": ("Không tốt!", "Được."),
        "no_accent": ("Khong tot!", "Duoc."),
        "teencode": ("Ko tốt!", "Đc."),
        "mixed": ("Ko tot!", "Dc."),
    }
    model.predict_proba.return_value = [[0.8, 0.1, 0.1], [0.1, 0.2, 0.7]]
    for condition, (first, second) in conditions.items():
        # Thứ tự ID trong tệp cố ý khác thứ tự từ điển.
        rows = [("test_000002", first, 0), ("test_000001", second, 2)]
        _write_examples(noisy / f"{condition}.csv", "test", rows, processed=False)
        tokenizer.reset_mock()
        model.predict_proba.reset_mock()
        predictions = predict_condition(model, config, condition=condition)
        assert tokenizer.call_args_list == ([call(first), call(second)] if use_segment else [])
        model.predict_proba.assert_called_once_with(expected_texts(rows))
        assert [(p["id"], p["y_true"], p["y_pred"], p["condition"]) for p in predictions] == [
            ("test_000002", 0, 0, condition), ("test_000001", 2, 2, condition)
        ]


def test_tfidf_runner_saves_a_separate_checkpoint_and_metrics_for_each_run(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    processed.mkdir()
    experiments = tmp_path / "experiments"
    config_path = tmp_path / "tfidf_lr.yaml"
    config_path.write_text(yaml.safe_dump({
        "model_name": "tfidf_lr",
        "seed": 17,
        "use_segment": False,
        "paths": {"processed_data": str(processed), "experiments": str(experiments)},
    }), encoding="utf-8")
    _write_examples(processed / "train.csv", "train", [
        ("train_000001", "quá tệ", 0),
        ("train_000002", "bình thường", 1),
        ("train_000003", "rất hay", 2),
    ], processed=True)
    _write_examples(processed / "dev.csv", "dev", [
        ("dev_000001", "bình thường", 1),
    ], processed=True)
    manifest = b'{"version": "fixture"}'
    (processed / "manifest.json").write_bytes(manifest)
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--config", str(config_path)])

    run_experiment.main()
    first_run, = experiments.iterdir()
    run_experiment.main()

    runs = list(experiments.iterdir())
    assert len(runs) == 2
    assert first_run in runs
    for run in runs:
        assert re.fullmatch(r"tfidf_lr_\d{8}T\d{6}_\d{6}Z", run.name)
        assert {path.name for path in run.iterdir()} == {"checkpoint", "config.yaml", "metrics.json"}
        assert (run / "checkpoint" / "pipeline.joblib").is_file()
        config = load_config(run / "config.yaml")
        assert config["use_segment"] is False
        assert config["paths"]["experiments"] == str(experiments)
        raw_report = (run / "metrics.json").read_bytes()
        assert raw_report.endswith(b"\n") and b"\r" not in raw_report
        report = json.loads(raw_report.decode("utf-8"))
        assert set(report) == {"dev", "metadata"}
        metrics = report["dev"]
        assert {"macro_f1", "accuracy", "confusion_matrix"} <= metrics.keys()
        assert sum(map(sum, metrics["confusion_matrix"])) == 1
        metadata = report["metadata"]
        assert metadata["model_name"] == "tfidf_lr"
        assert metadata["seed"] == 17
        assert metadata["data_manifest_sha256"] == sha256(manifest).hexdigest()
        assert metadata["preprocess"]["use_segment"] is False
        loaded = TfidfLogisticRegression.load(run / "checkpoint")
        assert loaded.seed == 17


def test_bilstm_runner_saves_to_run_checkpoint_directory(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    processed.mkdir()
    for split in ("train", "dev"):
        _write_examples(processed / f"{split}.csv", split, [
            (f"{split}_000001", "bình thường", 1),
        ], processed=True)
    experiments = tmp_path / "experiments"
    checkpoint = experiments / "bilstm.pt"
    config_path = tmp_path / "bilstm.yaml"
    config_path.write_text(yaml.safe_dump({
        "model_name": "bilstm",
        "checkpoint_path": str(checkpoint),
        "paths": {"processed_data": str(processed), "experiments": str(experiments)},
    }), encoding="utf-8")
    model = Mock(spec=BaseSentimentModel)
    model.predict_proba.return_value = [[0.1, 0.8, 0.1]]

    def save_checkpoint(path):
        assert path.is_dir()
        (path / "bilstm.pt").write_bytes(b"trained model")

    model.save.side_effect = save_checkpoint
    monkeypatch.setattr(run_experiment, "train_model", Mock(return_value=model))
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--config", str(config_path)])

    run_experiment.main()

    run_dir, = (path for path in experiments.iterdir() if path.is_dir())
    assert (run_dir / "checkpoint" / "bilstm.pt").read_bytes() == b"trained model"
    assert not checkpoint.exists()
    model.save.assert_called_once_with(run_dir / "checkpoint")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["dev"]["accuracy"] == 1.0


def test_segment_text_uses_underthesea_without_token_normalization(monkeypatch):
    backend = Mock()
    backend.word_tokenize.return_value = "giảng_viên ko đến ."
    monkeypatch.setitem(sys.modules, "underthesea", backend)
    assert segment.segment_text("giảng viên ko đến.") == "giảng_viên ko đến ."
    backend.word_tokenize.assert_called_once_with(
        "giảng viên ko đến.", format="text", use_token_normalize=False
    )


def test_underthesea_joins_compound_and_preserves_teencode():
    pytest.importorskip("underthesea")
    tokens = segment.segment_text("giảng viên ko đến.").split()
    assert "giảng_viên" in tokens
    assert "ko" in tokens
