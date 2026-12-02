import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from sentiment.data.artifacts import sha256_file
from sentiment.data.loaders import load_examples_csv
from sentiment.metrics import compute_metrics
from sentiment.predict import predict_texts
from sentiment.preprocess.segment import prepare_model_texts
from sentiment.train import train_model
from sentiment.utils.config import Config, load_config, save_config

def _collect_metadata(config: Config, processed: Path) -> dict[str, object]:
    manifest = processed / "manifest.json"
    return {
        "model_name": config["model_name"],
        "seed": config["seed"],
        "preprocess": {**config["preprocess"], "use_segment": config["use_segment"]},
        "data_manifest_sha256": sha256_file(manifest) if manifest.exists() else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy một thí nghiệm theo cấu hình.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    config = load_config(args.config, base_path=Path("configs/base.yaml"))
    processed = Path(config["paths"]["processed_data"])
    train_examples = load_examples_csv(processed / "train.csv", split="train")
    dev_examples = load_examples_csv(processed / "dev.csv", split="dev")

    dev_texts = prepare_model_texts(
        (row.text for row in dev_examples), use_segment=config["use_segment"]
    )
    model = train_model(
        config, train_examples, dev_examples=dev_examples, prepared_dev_texts=dev_texts
    )

    labels = (0, 1, 2)
    preds = predict_texts(model, dev_texts, labels=labels, use_segment=False)
    dev_metrics = compute_metrics(
        [row.label_id for row in dev_examples],
        [row["label"] for row in preds],
        labels=labels,
    )
    print(f"Dev Macro-F1={dev_metrics['macro_f1']:.4f} | Accuracy={dev_metrics['accuracy']:.4f}")

    report = {"dev": dev_metrics, "metadata": _collect_metadata(config, processed)}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir = Path(config["paths"]["experiments"]) / f"{config['model_name']}_{stamp}"
    checkpoint_dir = run_dir / "checkpoint"
    run_dir.mkdir(parents=True)
    try:
        checkpoint_dir.mkdir()
        model.save(checkpoint_dir)
        save_config(config, run_dir / "config.yaml")
        (run_dir / "metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    except BaseException:
        shutil.rmtree(run_dir, ignore_errors=True)
        raise
    print(f"Saved run to {run_dir}")


if __name__ == "__main__":
    main()
