import argparse
from pathlib import Path

from sentiment.data.loaders import load_examples_csv
from sentiment.train import train_model
from sentiment.utils.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy một thí nghiệm theo cấu hình.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config, base_path=Path("configs/base.yaml"))
    processed = Path(config["paths"]["processed_data"])
    print(f"[Runner] Config: {args.config}", flush=True)
    print(f"[Runner] Loading processed data from {processed}", flush=True)
    train_examples = load_examples_csv(processed / "train.csv", split="train")
    dev_examples = load_examples_csv(processed / "dev.csv", split="dev")
    print(f"[Runner] Loaded train={len(train_examples)}, dev={len(dev_examples)}", flush=True)
    model = train_model(config, train_examples, dev_examples=dev_examples)
    print("[Runner] Training completed", flush=True)
    if config.get("checkpoint_path"):
        checkpoint = Path(config["checkpoint_path"])
        model.save(checkpoint)
        print(f"[Runner] Saved checkpoint to {checkpoint}", flush=True)


if __name__ == "__main__":
    main()
