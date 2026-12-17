"""Đối chiếu CSV theo ID và so sánh các lượt chạy trên cùng dữ liệu."""
import argparse
import csv
import json
from pathlib import Path

from sentiment.absa.data import ASPECTS, STATES, load_batch
from sentiment.absa.metrics import evaluate
from sentiment.absa.predict import read_predictions
from sentiment.data.artifacts import sha256_file
from sentiment.utils.config import load_config


def verify(folder, split, batch):
    name = "metrics.json" if split == "dev" else "test_metrics.json"
    report = json.loads((folder / name).read_text(encoding="utf-8"))
    path = folder / f"{split}_predictions.csv"
    recorded = report[split]
    metrics = evaluate(batch.targets, read_predictions(path, batch.ids))
    if sha256_file(path) != recorded["predictions_sha256"] or any(
        recorded[k] != v for k, v in metrics.items()
    ):
        raise ValueError(f"Điểm hoặc SHA-256 không khớp: {path}")
    return metrics


def summarize(folders, include_test=False):
    runs = []
    reference = None
    for folder in folders:
        cfg = load_config(folder / "config.yaml")
        meta = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        key = (meta["manifest_sha256"], sorted(cfg["exclude_train_ids"]))
        if reference is None:
            reference = key
        if (key != reference or sha256_file(Path(cfg["data_dir"]) / "manifest.json") != key[0]
                or tuple(meta["aspects"]) != ASPECTS or tuple(meta["states"]) != STATES):
            raise ValueError(f"Khác dữ liệu hoặc thứ tự nhãn: {folder}")
        dev = verify(folder, "dev", load_batch(cfg["data_dir"], "dev"))
        runs.append((folder, cfg, meta.get("best_epoch", ""), dev))

    best = {}
    for folder, cfg, _, metrics in runs:
        name = cfg["model_name"]
        # Ưu tiên lượt xuất hiện trước khi điểm bằng nhau.
        if name not in best or metrics["pair_micro"]["f1"] > best[name][1]:
            best[name] = (folder, metrics["pair_micro"]["f1"])

    results = []
    for folder, cfg, epoch, dev in runs:
        selected = best[cfg["model_name"]][0] == folder
        splits = {"dev": dev}
        if selected and include_test:
            test = json.loads((folder / "test_metrics.json").read_text(encoding="utf-8"))
            if test["manifest_sha256"] != reference[0]:
                raise ValueError(f"Khác manifest test: {folder}")
            splits["test"] = verify(folder, "test", load_batch(cfg["data_dir"], "test"))
        for split, m in splits.items():
            results.append(dict(
                run=folder.name, model=cfg["model_name"], use_segment=cfg["use_segment"],
                selected=selected, best_epoch=epoch, split=split, reviews=m["reviews"],
                aspect_f1=m["aspect_micro"]["f1"], pair_f1=m["pair_micro"]["f1"],
                pair_precision=m["pair_micro"]["precision"], pair_recall=m["pair_micro"]["recall"],
                pair_macro=m["pair_macro_f1_by_aspect"], exact_match=m["exact_match"],
                **{k + "_f1": v["f1"] for k, v in m["per_sentiment"].items()},
                **{k: v["pair"]["f1"] for k, v in m["per_aspect"].items()},
            ))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--include-test", action="store_true",
                        help="Kiểm tra thêm kết quả test đã chạy của cấu hình thắng trên dev.")
    parser.add_argument("--output", type=Path, help="Lưu bảng so sánh dưới tên CSV mới.")
    args = parser.parse_args()
    rows = summarize(args.runs, args.include_test)
    for row in rows:
        print("*" if row["selected"] else "-", row["run"], row["split"],
              f"Pair F1={row['pair_f1']:.4%}")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
