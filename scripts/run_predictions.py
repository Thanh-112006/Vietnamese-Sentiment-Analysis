import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from sentiment.data.loaders import load_examples_csv
from sentiment.evaluate import evaluate_predictions
from sentiment.metrics import Metrics
from sentiment.models.base import BaseSentimentModel
from sentiment.train import predict_condition
from sentiment.utils.config import load_config


def _load_checkpoint(model_name: str, checkpoint: Path) -> BaseSentimentModel:
    if model_name == "tfidf_lr":
        from sentiment.models.tfidf_lr import TfidfLogisticRegression

        return TfidfLogisticRegression.load(checkpoint)
    if model_name == "bilstm":
        from sentiment.models.bilstm import BiLSTMClassifier

        return BiLSTMClassifier.load(checkpoint)
    raise ValueError(f"Mô hình chưa được hỗ trợ để chấm test: {model_name!r}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm checkpoint trên bốn điều kiện test.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, required=True,
        help="Thư mục checkpoint hoặc tệp .pt rời của BiLSTM.",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config, base_path=Path("configs/base.yaml"))
    model_name = config["model_name"]
    model = _load_checkpoint(model_name, args.checkpoint)
    print(f"[Predict] Loaded checkpoint: {args.checkpoint}", flush=True)
    vocabulary = getattr(model, "vocabulary", None)
    if vocabulary is not None:
        print(f"[Predict] Vocabulary size: {len(vocabulary)}", flush=True)

    rows = []
    test_metrics: dict[str, Metrics] = {}
    for condition in ("clean", "no_accent", "teencode", "mixed"):
        condition_rows = predict_condition(model, config, condition=condition)
        rows.extend(condition_rows)
        probabilities = np.asarray([
            [row["p_negative"], row["p_neutral"], row["p_positive"]]
            for row in condition_rows
        ])
        print(
            f"[Predict] {condition}: {len(condition_rows)} samples; "
            f"shape={probabilities.shape}; probability_sum_range="
            f"=({probabilities.sum(axis=1).min():.6f}, {probabilities.sum(axis=1).max():.6f})",
            flush=True,
        )
        expected = load_examples_csv(
            Path(config["paths"]["noisy_data"]) / f"{condition}.csv", split="test"
        )
        metrics = evaluate_predictions(
            expected, condition_rows, labels=(0, 1, 2), condition=condition
        )
        test_metrics[condition] = metrics
        print(
            f"[Predict] {condition}: macro_f1={metrics['macro_f1']:.4f}; "
            f"accuracy={metrics['accuracy']:.4f}; "
            f"confusion_matrix={metrics['confusion_matrix']}",
            flush=True,
        )

    output = args.output
    if output is None:
        if model_name == "tfidf_lr":
            output = args.checkpoint.parent / "predictions.csv"
        else:
            output = Path(config["paths"].get("experiments", "experiments")) / "predictions.csv"
    checkpoint = args.checkpoint
    metrics_path = (
        checkpoint.parent / "metrics.json"
        if checkpoint.is_dir()
        else checkpoint.with_name(f"{checkpoint.stem}_metrics.json")
    )
    if output.resolve() == metrics_path.resolve():
        parser.error("--output phải trỏ đến đường dẫn khác file JSON lưu điểm.")
    report = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    report["test"] = test_metrics
    output.parent.mkdir(parents=True, exist_ok=True)

    fields = ["id", "y_true", "y_pred", "p_negative", "p_neutral", "p_positive", "condition"]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[Predict] Saved {len(rows)} predictions to {output}", flush=True)

    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=metrics_path.parent, delete=False
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary_path.replace(metrics_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    print(f"[Predict] Saved test metrics to {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
