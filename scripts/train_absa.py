"""Huấn luyện ba mô hình ABSA trên UIT-ViSFD hoặc chấm test từ một lượt chạy đã chọn."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import sklearn

from sentiment.absa.data import ASPECTS, STATES, load_batch
from sentiment.absa.metrics import evaluate
from sentiment.absa.models.tfidf_lr import TfidfAspectClassifier
from sentiment.absa.predict import write_predictions
from sentiment.data.artifacts import sha256_file
from sentiment.utils.config import load_config, save_config


def score(model, batch, folder, split):
    scores = model.predict_proba(batch.texts)
    metrics = evaluate(batch.targets, scores)
    path = folder / f"{split}_predictions.csv"
    write_predictions(path, batch.ids, scores)
    print(f"{split}: Aspect F1={metrics['aspect_micro']['f1']:.4f}, "
          f"Pair F1={metrics['pair_micro']['f1']:.4f}")
    return {**metrics, "predictions_sha256": sha256_file(path)}


def train(config_path: Path, output: Path) -> Path:
    cfg = load_config(config_path, base_path="configs/absa/base.yaml")
    name = cfg["model_name"]
    if name not in ("tfidf_lr", "bilstm", "phobert"):
        raise ValueError(f"Mô hình ABSA không hỗ trợ: {name}")
    manifest_hash = sha256_file(Path(cfg["data_dir"]) / "manifest.json")
    segmented = cfg["use_segment"]
    print(f"Đang đọc train và dev (use_segment={segmented})...", flush=True)
    training = load_batch(cfg["data_dir"], "train", use_segment=segmented,
                          exclude_train_ids=cfg["exclude_train_ids"])
    dev = load_batch(cfg["data_dir"], "dev", use_segment=segmented)
    print(f"Train: {len(training.ids)}, dev: {len(dev.ids)}", flush=True)
    if name == "tfidf_lr":
        model = TfidfAspectClassifier(seed=cfg["seed"], **cfg["tfidf_lr"])
        model.fit(training.texts, training.targets)
        details = {"features": len(model.vectorizer.vocabulary_)}
    else:
        import torch
        from sentiment.absa.models.neural import NeuralAspectClassifier

        model = NeuralAspectClassifier(cfg)
        model.fit(training, dev)
        details = dict(best_epoch=model.best_epoch, history=model.history,
                       device=str(model.device), torch_version=str(torch.__version__),
                       fasttext_coverage=model.coverage)
        if name == "phobert":
            import transformers
            details.update(transformers_version=transformers.__version__, pretrained=cfg["pretrained"])

    variant = "segment" if segmented else "no_segment"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    folder = output / f"{name}_{variant}_{stamp}"
    folder.mkdir(parents=True)
    save_config(cfg, folder / "config.yaml")
    model.save(folder / "checkpoint")
    result = {
        "manifest_sha256": manifest_hash,
        "sklearn_version": sklearn.__version__,
        "aspects": ASPECTS, "states": STATES,
        "train_reviews": len(training.ids),
        "model_name": name, **details,
        "dev": score(model, dev, folder, "dev"),
    }
    (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Đã lưu: {folder}")
    return folder


def evaluate_test(folder: Path) -> None:
    cfg = load_config(folder / "config.yaml")
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if sha256_file(Path(cfg["data_dir"]) / "manifest.json") != report["manifest_sha256"]:
        raise ValueError("Manifest dữ liệu đã thay đổi so với lúc huấn luyện.")
    path = folder / "test_metrics.json"
    if path.exists() or (folder / "test_predictions.csv").exists():
        raise FileExistsError(f"Đã có kết quả test trong {folder}.")
    if cfg["model_name"] == "tfidf_lr":
        model = TfidfAspectClassifier.load(folder / "checkpoint")
    else:
        from sentiment.absa.models.neural import NeuralAspectClassifier

        model = NeuralAspectClassifier.load(folder / "checkpoint")
        if model.cfg["use_segment"] != cfg["use_segment"] or model.cfg["model_name"] != cfg["model_name"]:
            raise ValueError("Cấu hình không khớp checkpoint.")
    batch = load_batch(cfg["data_dir"], "test", use_segment=cfg["use_segment"])
    result = {"test": score(model, batch, folder, "test"), "manifest_sha256": report["manifest_sha256"]}
    with path.open("x", encoding="utf-8") as stream:
        print(json.dumps(result, indent=2), file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path, help="Cấu hình YAML để huấn luyện và chấm dev")
    mode.add_argument("--test-run", type=Path, help="Thư mục lượt chạy đã chọn để chấm test")
    parser.add_argument("--output", type=Path, help="Thư mục cha lưu các lượt huấn luyện")
    args = parser.parse_args()
    if args.test_run:
        if args.output:
            parser.error("--test-run luôn ghi vào thư mục của lượt chạy đã chọn.")
        evaluate_test(args.test_run)
    else:
        train(args.config, args.output or Path("experiments/absa"))
