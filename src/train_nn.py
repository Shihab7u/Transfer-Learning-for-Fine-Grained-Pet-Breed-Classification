"""Train MobileNetV3-Small on Oxford-IIIT Pet: full fine-tuning or classifier-head only.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from models import (
    FEATURE_DIM,
    WEIGHTS_NAME,
    build_model,
    count_total,
    count_trainable,
    trainable_parameter_names,
)
from pet_data import build_splits, class_names, make_datasets
from utils import (
    CKPT_DIR,
    METRICS_DIR,
    compute_metrics,
    save_json,
    seed_everything,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["full", "head"], required=True)
    p.add_argument("--data-root", default=None)
    p.add_argument("--tag", default=None, help="output name; defaults to the mode")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = PyTorch default)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", choices=["off", "bf16"], default="off",
                   help="bf16 autocast (CUDA or CPU with bfloat16 support)")
    p.add_argument("--limit-train", type=int, default=0, help="debug: use N training images")
    p.add_argument("--limit-val", type=int, default=0, help="debug: use N validation images")
    return p.parse_args()


def make_loader(dataset, batch_size, shuffle, num_workers, device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=device.type == "cuda",
    )


def evaluate(model, loader, criterion, device, names, amp_dtype=None):
    model.eval()
    losses, preds, targets = [], [], []
    with torch.inference_mode():
        for images, labels, _ in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(images)
                loss = criterion(logits, labels)
            losses.append(loss.item() * labels.size(0))
            preds.append(logits.argmax(1).cpu())
            targets.append(labels.cpu())
    y_pred = torch.cat(preds).numpy()
    y_true = torch.cat(targets).numpy()
    metrics = compute_metrics(y_true, y_pred, names)
    metrics["loss"] = float(sum(losses) / len(y_true))
    return metrics


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if args.amp == "bf16":
        if device.type == "cuda" or torch.backends.cpu.get_cpu_capability() in {"AVX512", "AVX2"}:
            # bf16 autocast is accepted on CPU; actual speed depends on oneDNN kernels.
            amp_dtype = torch.bfloat16
        else:
            print("bf16 requested but not supported here; continuing in fp32")

    tag = args.tag or args.mode
    epochs = args.epochs or (8 if args.mode == "full" else 10)
    lr = args.lr or (3e-4 if args.mode == "full" else 1e-3)

    manifest = build_splits(args.data_root, seed=args.seed)
    names = class_names(args.data_root)
    train_ds, val_ds, test_ds, _ = make_datasets(
        args.data_root, args.image_size, augment_train=True, manifest=manifest
    )
    if args.limit_train:
        train_ds = Subset(train_ds, range(min(args.limit_train, len(train_ds))))
    if args.limit_val:
        val_ds = Subset(val_ds, range(min(args.limit_val, len(val_ds))))

    train_loader = make_loader(train_ds, args.batch_size, True, args.num_workers, device)
    val_loader = make_loader(val_ds, args.batch_size, False, args.num_workers, device)

    model = build_model(args.mode).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=args.weight_decay,
    )

    warmup_epochs = 1
    steps_per_epoch = len(train_loader)
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    info = {
        "tag": tag,
        "mode": args.mode,
        "args": vars(args),
        "weights": WEIGHTS_NAME,
        "feature_dim": FEATURE_DIM,
        "trainable_parameters": count_trainable(model),
        "total_parameters": count_total(model),
        "trainable_layer_names": trainable_parameter_names(model),
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "class_names": names,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "device": str(device),
            "platform": platform.platform(),
            "threads": torch.get_num_threads(),
        },
        "hyperparameters": {
            "epochs": epochs,
            "batch_size": args.batch_size,
            "optimizer": "AdamW",
            "lr": lr,
            "weight_decay": args.weight_decay,
            "scheduler": "1-epoch linear warmup + cosine decay (per step)",
            "loss": f"cross-entropy (label smoothing {args.label_smoothing})",
            "augmentation": "RandomResizedCrop(224, scale 0.65-1.0), horizontal flip, "
                            "colour jitter; train split only",
            "model_selection": "checkpoint with best validation macro-F1",
            "amp": args.amp,
        },
    }
    print(json.dumps({k: info[k] for k in
                      ("tag", "mode", "trainable_parameters", "total_parameters")}))

    history = []
    best_f1 = -1.0
    best_epoch = -1
    best_path = CKPT_DIR / f"{tag}.pt"
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.perf_counter()
        running_loss, seen, correct = 0.0, 0, 0
        for images, labels, _ in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(images)
                loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
        epoch_seconds = time.perf_counter() - epoch_start

        val_metrics = evaluate(model, val_loader, criterion, device, names, amp_dtype)
        entry = {
            "epoch": epoch,
            "train_loss": running_loss / seen,
            "train_accuracy_augmented": correct / seen,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": epoch_seconds,
        }
        history.append(entry)
        print(
            f"epoch {epoch:02d}/{epochs} | train loss {entry['train_loss']:.4f} "
            f"acc(aug) {entry['train_accuracy_augmented']:.4f} | "
            f"val loss {entry['val_loss']:.4f} acc {entry['val_accuracy']:.4f} "
            f"macroF1 {entry['val_macro_f1']:.4f} | {epoch_seconds:.1f}s"
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "mode": args.mode,
                    "class_names": names,
                    "epoch": epoch,
                    "val_metrics": {k: v for k, v in val_metrics.items()
                                    if k not in {"per_class", "confusion_matrix"}},
                    "args": vars(args),
                    "weights": WEIGHTS_NAME,
                },
                best_path,
            )

    training_seconds = time.perf_counter() - start

    # ---- one-off train/val evaluation of the selected checkpoint (for the over-fitting gap)
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    train_eval_ds, val_eval_ds, _, _ = make_datasets(
        args.data_root, args.image_size, augment_train=False, manifest=manifest
    )
    if args.limit_train:
        train_eval_ds = Subset(train_eval_ds, range(min(args.limit_train, len(train_eval_ds))))
    eval_kwargs = dict(batch_size=args.batch_size, shuffle=False,
                       num_workers=args.num_workers, pin_memory=device.type == "cuda")
    train_metrics = evaluate(model, DataLoader(train_eval_ds, **eval_kwargs),
                             criterion, device, names, amp_dtype)
    val_metrics = evaluate(model, DataLoader(val_eval_ds, **eval_kwargs),
                           criterion, device, names, amp_dtype)
    del train_eval_ds, val_eval_ds

    info.update(
        {
            "history": history,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
            "best_val_accuracy": history[best_epoch - 1]["val_accuracy"],
            "checkpoint": str(best_path),
            "training_seconds": training_seconds,
            "epoch_seconds": [h["seconds"] for h in history],
            "train_eval_accuracy": train_metrics["accuracy"],
            "train_eval_macro_f1": train_metrics["macro_f1"],
            "final_val_accuracy": val_metrics["accuracy"],
            "final_val_macro_f1": val_metrics["macro_f1"],
        }
    )
    save_json(info, METRICS_DIR / f"{tag}_training.json")
    print(
        f"done: best epoch {best_epoch} val macroF1 {best_f1:.4f} | "
        f"train-eval acc {train_metrics['accuracy']:.4f} | {training_seconds / 60:.1f} min"
    )


if __name__ == "__main__":
    main()
