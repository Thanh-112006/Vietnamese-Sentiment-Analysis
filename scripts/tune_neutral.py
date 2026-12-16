"""Chọn hệ số trên dev sạch rồi chấm dự đoán test đã lưu theo ID."""
import csv
import json
from pathlib import Path

import numpy as np

from sentiment.data.loaders import load_examples_csv
from sentiment.metrics import compute_metrics
from sentiment.neutral import LABELS, decide, select_weight
from sentiment.predict import load_model, predict_texts
from sentiment.utils.config import load_config

RUNS = (
    "tfidf_lr_20261209T104747_677519Z", "bilstm_20261209T142815_083471Z",
    "phobert_20261209T133148_913053Z", "tfidf_lr_20261209T121638_615472Z",
    "bilstm_20261209T141731_382041Z", "phobert_20261209T145615_370722Z",
)
ENSEMBLE = "mean_selected_three"


def infer_dev(run, rows):
    folder = Path("experiments") / run
    cfg = load_config(folder / "config.yaml", base_path="configs/base.yaml")
    model = load_model(cfg["model_name"], folder / "checkpoint")
    ordered = sorted(range(len(rows)), key=lambda i: len(rows[i].text))
    p = np.empty((len(rows), 3))
    for start in range(0, len(rows), 128):
        ids = ordered[start:start + 128]
        preds = predict_texts(model, [rows[i].text for i in ids], labels=LABELS,
                              use_segment=cfg["use_segment"])
        p[ids] = [[pred["probabilities"][j] for j in LABELS] for pred in preds]
    return p


def saved(run, condition, rows):
    path = Path("experiments") / run / "predictions.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        records = [r for r in csv.DictReader(f) if r["condition"] == condition]
    indexed = {r["id"]: r for r in records}
    if len(records) != len(rows) or set(indexed) != {r.id for r in rows}:
        raise ValueError(f"ID sai trong {path}")
    ordered = [indexed[r.id] for r in rows]
    if [int(r["y_true"]) for r in ordered] != [r.label_id for r in rows]:
        raise ValueError(f"Nhãn sai trong {path}")
    p = np.array([[float(r[k]) for k in ("p_negative", "p_neutral", "p_positive")] for r in ordered])
    if decide(p, 1) != [int(r["y_pred"]) for r in ordered]:
        raise ValueError(f"Dự đoán không khớp xác suất trong {path}")
    return p


def with_mean(probs):
    probs[ENSEMBLE] = np.mean([probs[k] for k in RUNS[:3]], axis=0)
    return probs


def summarize(split, rows, probs, weights):
    for run, p in probs.items():
        for mode, w in [("base", 1.0), ("tuned", weights[run])]:
            m = compute_metrics([r.label_id for r in rows], decide(p, w), labels=LABELS)
            n = m["per_class"][1]
            hits = m["confusion_matrix"][1][1]
            fp = sum(row[1] for row in m["confusion_matrix"]) - hits
            yield dict(run=run, split=split, mode=mode, weight=w, hits=hits, false_neutral=fp,
                       precision=n["precision"], recall=n["recall"], f1=n["f1"],
                       macro_f1=m["macro_f1"], accuracy=m["accuracy"])


def main():
    dev = load_examples_csv("data/processed/dev.csv", split="dev")
    probs = {}
    for run in RUNS:
        print("Dev", run, flush=True)
        probs[run] = infer_dev(run, dev)
    weights = {run: select_weight([r.label_id for r in dev], p)
               for run, p in with_mean(probs).items()}
    print(weights, flush=True)
    results = list(summarize("dev", dev, probs, weights))
    for split in ("clean", "no_accent", "teencode", "mixed"):
        rows = load_examples_csv(f"data/noisy/{split}.csv", split="test")
        test = with_mean({k: saved(k, split, rows) for k in RUNS})
        results.extend(summarize(split, rows, test, weights))
    config = {"weights": weights, "ensemble_members": RUNS[:3]}
    Path("configs/neutral.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    with Path("reports/neutral.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
