import json
from pathlib import Path

import numpy as np
import pytest

from scripts.compare_absa import summarize
from scripts.train_absa import evaluate_test, train
from sentiment.absa.data import ASPECTS, load_batch
from sentiment.absa.metrics import evaluate
from sentiment.absa.models.tfidf_lr import TfidfAspectClassifier
from sentiment.absa.predict import read_predictions
from sentiment.data.artifacts import sha256_file
from sentiment.utils.config import load_config, save_config


def test_sparse_classes_keep_correct_columns():
    texts = ["pin lâu", "pin lâu", "camera đẹp", "camera đẹp"]
    labels = np.zeros((4, 10), dtype=int)
    labels[:2, 0] = 3
    labels[:, 1] = 2
    model = TfidfAspectClassifier()
    model.fit(texts, labels)
    scores = model.predict_proba(texts)
    assert scores.shape == (4, 10, 4)
    assert scores[0, 0, 3] > scores[-1, 0, 3]
    assert not scores[:, 0, 1:3].any()
    assert (scores[:, 1, 2] == 1).all()
    assert (scores[:, 2:, 0] == 1).all()


@pytest.mark.parametrize("segmented", [False, True])
def test_run_and_checkpoint(tmp_path, monkeypatch, segmented):
    # Bốn trạng thái cho cả 10 khía cạnh. Test chỉ được đọc sau khi chọn checkpoint.
    monkeypatch.setattr("sentiment.absa.data.VISFD_COUNTS", {"train": 8, "dev": 4, "test": 4})
    calls = []

    def segment(text):
        calls.append(text)
        return text.replace("điện thoại", "điện_thoại")

    monkeypatch.setattr("sentiment.preprocess.segment.segment_text", segment)
    manifest = {"domain": "smartphone", "splits": {}}
    for split, count in [("train", 8), ("dev", 4), ("test", 4)]:
        path = tmp_path / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for i in range(count):
                label = [None, "negative", "neutral", "positive"][i % 4]
                row = dict(id=f"smartphone_{split}_{i}", source_id=str(i), split=split,
                           domain="smartphone", text=f"điện thoại {split} {label}",
                           opinions=[dict(aspect=a, sentiment=label) for a in ASPECTS] if label else [],
                           others=label is None)
                print(json.dumps(row), file=f)
        manifest["splits"][split] = dict(sha256=sha256_file(path), reviews=count, labeled=True)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    held_out = (tmp_path / "test.jsonl").rename(tmp_path / "held_out")
    variant = "tfidf_lr_segment" if segmented else "tfidf_lr"
    cfg = load_config(Path(f"configs/absa/{variant}.yaml"))
    cfg.update(data_dir=str(tmp_path), exclude_train_ids=[])
    save_config(cfg, tmp_path / "config.yaml")
    run = train(tmp_path / "config.yaml", tmp_path / "runs")
    assert len(calls) == (12 if segmented else 0)
    assert not (run / "test_predictions.csv").exists()
    restored = TfidfAspectClassifier.load(run / "checkpoint")
    assert "dev" not in restored.vectorizer.vocabulary_
    assert ("điện_thoại" in restored.vectorizer.vocabulary_) == segmented
    dev = load_batch(tmp_path, "dev", use_segment=segmented)
    scores = read_predictions(run / "dev_predictions.csv", dev.ids)
    np.testing.assert_allclose(restored.predict_proba(dev.texts), scores)
    report = json.loads((run / "metrics.json").read_text())
    assert report["dev"]["pair_micro"] == evaluate(dev.targets, scores)["pair_micro"]
    held_out.rename(tmp_path / "test.jsonl")
    evaluate_test(run)
    assert (run / "test_metrics.json").is_file()
    summary = summarize([run], include_test=True)
    assert [(r["split"], r["selected"]) for r in summary] == [("dev", True), ("test", True)]
    assert summary[0]["pair_f1"] == report["dev"]["pair_micro"]["f1"]
    report["dev"]["pair_micro"]["tp"] += 1
    (run / "metrics.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="SHA-256"):
        summarize([run])
    with pytest.raises(FileExistsError):
        evaluate_test(run)
