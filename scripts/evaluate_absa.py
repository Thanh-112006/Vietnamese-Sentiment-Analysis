"""Kiểm tra dữ liệu hoặc chấm dự đoán ABSA trên CPU, không nạp checkpoint."""
import argparse
import json
from pathlib import Path

from sentiment.absa.data import ASPECTS, STATES, load_batch
from sentiment.absa.metrics import evaluate
from sentiment.absa.predict import read_predictions
from sentiment.data.absa import SPLITS
from sentiment.data.artifacts import sha256_file
from sentiment.utils.config import load_config


def check(config):
    summary = {}
    for split in SPLITS:
        batch = load_batch(config["data_dir"], split, use_segment=config["use_segment"],
                           exclude_train_ids=config.get("exclude_train_ids", ()))
        summary[split] = {
            "reviews": len(batch.ids),
            "pairs": int((batch.targets != 0).sum()),
            "only_others": int((batch.others & (batch.targets == 0).all(axis=1)).sum()),
        }
    return {"aspects": ASPECTS, "states": STATES, "splits": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/absa/base.yaml"))
    parser.add_argument("--output", type=Path, help="File JSON mới, mặc định in ra màn hình")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check", help="Kiểm tra train/dev/test và thống kê nhãn")
    score = commands.add_parser("score", help="Chấm CSV xác suất theo ID và khía cạnh")
    score.add_argument("--predictions", required=True, type=Path)
    score.add_argument("--split", choices=("dev", "test"), default="dev")
    args = parser.parse_args()
    config = load_config(args.config, base_path="configs/absa/base.yaml")
    if args.action == "check":
        result = check(config)
    else:
        # Chấm file có sẵn chỉ cần ID và nhãn, không cần chạy bộ tách từ.
        batch = load_batch(config["data_dir"], args.split)
        probs = read_predictions(args.predictions, batch.ids)
        result = {"split": args.split, "predictions_sha256": sha256_file(args.predictions),
                  **evaluate(batch.targets, probs)}
    result["config"] = config
    result["manifest_sha256"] = sha256_file(Path(config["data_dir"]) / "manifest.json")
    content = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            print(content, file=stream)
    else:
        print(content)


if __name__ == "__main__":
    main()
