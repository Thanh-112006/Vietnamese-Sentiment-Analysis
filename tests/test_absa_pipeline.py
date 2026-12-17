import hashlib
import json

import numpy as np
import pytest

from sentiment.absa.data import ASPECTS, STATES, encode, load_batch
from sentiment.absa.metrics import evaluate
from sentiment.absa.predict import predict_texts, read_predictions, write_predictions


def test_decode_multi_aspect_and_others():
    class FixedModel:
        def predict_proba(self, texts):
            assert texts == ["Pin tốt, camera mờ.", "Đã mua."]
            probs = np.zeros((2, 10, 4))
            probs[:, :, 0] = 1
            probs[0, ASPECTS.index("BATTERY")] = [0.1, 0.1, 0, 0.8]
            probs[0, ASPECTS.index("CAMERA")] = [0, 0.7, 0.2, 0.1]
            return probs

    results = predict_texts(FixedModel(), ["Pin  tốt,\ncamera mờ.", "Đã mua."], use_segment=False)
    assert results == [[
        {"aspect": "BATTERY", "sentiment": "positive", "confidence": 0.8},
        {"aspect": "CAMERA", "sentiment": "negative", "confidence": 0.7},
    ], []]
    assert not encode([], True).any()


def test_wrong_polarity_missing_and_spurious_aspects():
    gold = np.zeros((2, 10), dtype=int)
    gold[0, :3] = [3, 1, 2]
    guess = np.zeros_like(gold)
    guess[0, :2] = [3, 2]  # đúng BATTERY, sai cảm xúc CAMERA, thiếu DESIGN
    guess[1, 0] = 3  # thêm BATTERY vào mẫu chỉ có OTHERS
    result = evaluate(gold, np.eye(4)[guess])
    assert result["aspect_micro"]["f1"] == pytest.approx(2 / 3)
    assert result["pair_micro"]["f1"] == pytest.approx(1 / 3)
    assert result["pair_micro"]["fp"] == result["pair_micro"]["fn"] == 2
    assert result["per_aspect"]["CAMERA"]["aspect"]["f1"] == 1
    assert result["per_aspect"]["CAMERA"]["pair"]["f1"] == 0
    assert result["per_sentiment"]["neutral"]["fp"] == 1
    assert result["per_sentiment"]["negative"]["fn"] == 1
    assert result["exact_match"] == 0


def test_no_predictions_do_not_earn_f1_for_absent():
    empty = np.zeros((1, 10), dtype=int)
    result = evaluate(empty, np.eye(4)[empty])
    assert result["exact_match"] == 1
    assert result["pair_micro"]["f1"] == result["aspect_micro"]["f1"] == 0


@pytest.mark.parametrize("bad", [[np.nan, 0, 0, 1], [0, 0, 0, 0.8], [-1, 1, 0, 1]])
def test_invalid_probabilities(bad):
    with pytest.raises(ValueError):
        evaluate(np.zeros((1, 10), dtype=int), np.tile(bad, (1, 10, 1)))


def test_prediction_handoff(tmp_path):
    path = tmp_path / "predictions.csv"
    ids = ["a", "b"]
    probs = np.eye(4)[np.arange(20).reshape(2, 10) % 4]
    write_predictions(path, ids, probs)
    header, *lines = path.read_text().splitlines()
    path.write_text("\n".join([header, *reversed(lines)]))
    np.testing.assert_allclose(read_predictions(path, ids), probs)
    for invalid in [lines[1:], lines + lines[:1], [lines[0].replace("a,", "unknown,"), *lines[1:]]]:
        path.write_text("\n".join([header, *invalid]))
        with pytest.raises(ValueError):
            read_predictions(path, ids)


def test_loader_filters_only_train_and_checks_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr("sentiment.absa.data.VISFD_COUNTS", {"train": 2, "dev": 2})
    meta = {}
    for split in ("train", "dev"):
        path = tmp_path / f"{split}.jsonl"
        records = [
            dict(id=f"smartphone_{split}_{i}", domain="smartphone", split=split, source_id=str(i),
                 text="Pin bình thường", opinions=[{"aspect": "BATTERY", "sentiment": "neutral"}], others=False)
            for i in range(2)
        ]
        path.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
        meta[split] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), labeled=True, reviews=2)
    (tmp_path / "manifest.json").write_text(json.dumps(dict(domain="smartphone", splits=meta)))
    skip = ["smartphone_train_0"]
    train = load_batch(tmp_path, "train", exclude_train_ids=skip)
    assert train.ids == ["smartphone_train_1"]
    assert train.targets[0, ASPECTS.index("BATTERY")] == STATES.index("neutral")
    assert len(load_batch(tmp_path, "dev", exclude_train_ids=skip).ids) == 2
    (tmp_path / "dev.jsonl").write_text("")
    with pytest.raises(ValueError, match="SHA-256"):
        load_batch(tmp_path, "dev")


def test_conflicting_polarities_are_not_silently_overwritten():
    with pytest.raises(ValueError, match="lặp"):
        encode([{"aspect": "PRICE", "sentiment": s} for s in ("negative", "positive")], False)
