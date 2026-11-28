"""Evaluate the selected neural-network checkpoints once on the official test split."""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader

from models import build_model
from pet_data import build_splits, class_names, make_datasets
from utils import (
    CKPT_DIR,
    METRICS_DIR,
    PRED_DIR,
    compute_metrics,
    load_json,
    save_json,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tags", nargs="+", default=["full", "head"])
    p.add_argument("--data-root", default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


@torch.inference_mode()
def predict(model, loader, device):
    probs, preds, targets, files = [], [], [], []
    for images, labels, names in loader:
        logits = model(images.to(device))
        p = torch.softmax(logits, dim=1).cpu()
        probs.append(p)
        preds.append(p.argmax(1))
        targets.append(labels)
        files.extend(names)
    return (
        torch.cat(probs).numpy(),
        torch.cat(preds).numpy(),
        torch.cat(targets).numpy(),
        files,
    )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = build_splits(args.data_root, seed=args.seed)
    _, _, test_ds, _ = make_datasets(args.data_root, augment_train=False, manifest=manifest)
    names = class_names(args.data_root)
    loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
    )

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    for tag in args.tags:
        ckpt_path = CKPT_DIR / f"{tag}.pt"
        if not ckpt_path.exists():
            raise SystemExit(f"checkpoint {ckpt_path} not found; train --mode {tag} first")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = build_model(ckpt["mode"]).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()

        start = time.perf_counter()
        probs, preds, targets, files = predict(model, loader, device)
        elapsed = time.perf_counter() - start
        metrics = compute_metrics(targets, preds, names)
        metrics.update(
            {
                "approach": tag,
                "checkpoint_epoch": ckpt["epoch"],
                "val_macro_f1_at_checkpoint": ckpt["val_metrics"]["macro_f1"],
                "inference_seconds": elapsed,
                "inference_seconds_per_image": elapsed / len(targets),
                "weights": ckpt.get("weights"),
            }
        )
        training_path = METRICS_DIR / f"{tag}_training.json"
        if training_path.exists():
            training = load_json(training_path)
            metrics.update(
                {
                    "trainable_parameters": training["trainable_parameters"],
                    "total_parameters": training["total_parameters"],
                    "training_seconds": training["training_seconds"],
                    "train_eval_accuracy": training["train_eval_accuracy"],
                    "train_eval_macro_f1": training["train_eval_macro_f1"],
                    "best_val_macro_f1": training["best_val_macro_f1"],
                    "best_epoch": training["best_epoch"],
                }
            )
        save_json(metrics, METRICS_DIR / f"{tag}_test.json")

        pd.DataFrame(
            {
                "filename": files,
                "label": targets,
                "prediction": preds,
                "confidence": probs.max(1),
                "true_name": [names[i] for i in targets],
                "pred_name": [names[i] for i in preds],
            }
        ).to_csv(PRED_DIR / f"{tag}_test_predictions.csv", index=False)
        print(f"{tag}: test acc {metrics['accuracy']:.4f} "
              f"macroF1 {metrics['macro_f1']:.4f} ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()
