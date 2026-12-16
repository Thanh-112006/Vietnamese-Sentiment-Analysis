"""Đánh giá các quy tắc trên một checkpoint cố định, không gọi fit."""
import argparse
import csv
import sys
from pathlib import Path

from sentiment.data.loaders import load_examples_csv
from sentiment.metrics import compute_metrics
from sentiment.predict import load_model, predict_texts
from sentiment.preprocess.normalize import Normalizer
from sentiment.utils.config import load_config

MODES = {
    "N0": None,
    "N1": dict(teencode=True, accents=False, repeated=False),
    "N2": dict(teencode=False, accents=True, repeated=False),
    "N3": dict(teencode=True, accents=True, repeated=False),
    "N4": dict(teencode=True, accents=True, repeated=True),
}


def evaluate(run, modes, writer):
    config = load_config(run / "config.yaml", base_path="configs/base.yaml")
    paths = config["paths"]
    normalizer = Normalizer.from_train(
        Path(paths["processed_data"]) / "train.csv", **load_config("configs/normalization.yaml")
    )
    model = load_model(config["model_name"], run / "checkpoint")
    cache = {}
    baseline = {}
    for condition in ("clean", "no_accent", "teencode", "mixed"):
        rows = load_examples_csv(Path(paths["noisy_data"]) / f"{condition}.csv", split="test")
        expected = {row.id: row.label_id for row in rows}
        if condition == "clean":
            reference = expected
        elif expected != reference:
            raise ValueError(f"ID hoặc nhãn của {condition} khác tập sạch.")
        raw = [row.text for row in rows]
        for mode in modes:
            opts = MODES[mode]
            texts = [normalizer(t, **opts) for t in raw] if opts else raw
            # Mỗi văn bản giống hệt nhau chỉ cần suy luận một lần.
            missing = list(dict.fromkeys(t for t in texts if t not in cache))
            for start in range(0, len(missing), 128):
                batch = missing[start:start + 128]
                preds = predict_texts(model, batch, labels=(0, 1, 2), use_segment=config["use_segment"])
                cache.update((t, p["label"]) for t, p in zip(batch, preds, strict=True))
            result = compute_metrics(
                [r.label_id for r in rows], [cache[t] for t in texts], labels=(0, 1, 2)
            )
            score = result["macro_f1"]
            if mode == "N0":
                baseline[condition] = score
            loss = baseline["clean"] - baseline[condition]
            change = score - baseline[condition]
            writer.writerow([
                run.name, condition, mode, len(rows), sum(a != b for a, b in zip(raw, texts)),
                round(100 * score, 4), round(100 * result["accuracy"], 4),
                round(100 * result["per_class"][1]["f1"], 4), round(100 * change, 4),
                round(100 * change / loss, 2) if loss > 0 else "",
            ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Thư mục có config.yaml và checkpoint/")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--output", type=Path, help="CSV mới, mặc định in ra stdout")
    args = parser.parse_args()
    stream = args.output.open("x", encoding="utf-8", newline="") if args.output else sys.stdout
    try:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["run", "condition", "mode", "samples", "changed", "macro_f1_pct",
                         "accuracy_pct", "neutral_f1_pct", "delta_pp", "recovery_pct"])
        evaluate(args.run, list(dict.fromkeys(["N0", *args.modes])), writer)
    finally:
        if args.output:
            stream.close()


if __name__ == "__main__":
    main()
