import argparse
from pathlib import Path

import numpy as np

from sentiment.data.loaders import load_examples_csv
from sentiment.evaluate import evaluate_predictions
from sentiment.models.bilstm import BiLSTMClassifier
from sentiment.train import predict_condition
from sentiment.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy checkpoint BiLSTM trên bốn điều kiện test.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config, base_path=Path("configs/base.yaml"))
    model = BiLSTMClassifier.load(args.checkpoint)
    print(f"[Predict] Loaded checkpoint: {args.checkpoint}", flush=True)
    print(f"[Predict] Vocabulary size: {len(model.vocabulary)}", flush=True)

    rows = []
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
        print(
            f"[Predict] {condition}: macro_f1={metrics['macro_f1']:.4f}; "
            f"accuracy={metrics['accuracy']:.4f}; "
            f"confusion_matrix={metrics['confusion_matrix']}",
            flush=True,
        )

    output = args.output or Path(config["paths"].get("experiments", "experiments")) / "predictions.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    import csv

    fields = ["id", "y_true", "y_pred", "p_negative", "p_neutral", "p_positive", "condition"]
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[Predict] Saved {len(rows)} predictions to {output}", flush=True)


if __name__ == "__main__":
    main()