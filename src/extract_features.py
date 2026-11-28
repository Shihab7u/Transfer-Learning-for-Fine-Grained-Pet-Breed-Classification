"""Extract frozen MobileNetV3-Small penultimate features (576-d) for train/val/test.
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from models import FEATURE_DIM, WEIGHTS_NAME, FeatureExtractor, build_model
from pet_data import build_splits, make_eval_datasets
from utils import FEATURES_DIR, save_json, seed_everything


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=0, help="debug: use N images per split")
    return p.parse_args()


@torch.inference_mode()
def extract(extractor, loader, device):
    feats, labels, files = [], [], []
    for images, targets, names in loader:
        feats.append(extractor(images.to(device)).cpu().numpy().astype(np.float32))
        labels.append(targets.numpy())
        files.extend(names)
    return np.concatenate(feats), np.concatenate(labels), np.array(files)


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = build_splits(args.data_root, seed=args.seed)
    train_ds, val_ds, test_ds, _ = make_eval_datasets(
        args.data_root, args.image_size, manifest=manifest
    )
    if args.limit:
        train_ds = Subset(train_ds, range(min(args.limit, len(train_ds))))
        val_ds = Subset(val_ds, range(min(args.limit, len(val_ds))))
        test_ds = Subset(test_ds, range(min(args.limit, len(test_ds))))

    model = build_model("frozen").to(device).eval()
    extractor = FeatureExtractor(model).to(device).eval()

    arrays, timing = {}, {}
    for split, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
        loader = DataLoader(
            ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
        )
        start = time.perf_counter()
        feats, labels, files = extract(extractor, loader, device)
        timing[split] = time.perf_counter() - start
        arrays[f"X_{split}"], arrays[f"y_{split}"], arrays[f"files_{split}"] = feats, labels, files
        print(f"{split}: {feats.shape} in {timing[split]:.1f}s")

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FEATURES_DIR / "mobilenetv3small_features.npz", **arrays)
    save_json(
        {
            "feature_dim": int(arrays["X_train"].shape[1]),
            "expected_feature_dim": FEATURE_DIM,
            "feature_layer": "model.features -> adaptive average pooling (576-d, before classifier[0])",
            "weights": WEIGHTS_NAME,
            "weights_frozen": True,
            "extraction_seconds": timing,
            "total_seconds": sum(timing.values()),
            "preprocessing": "resize shorter side 256, centre crop 224, ImageNet normalization; "
                             "no augmentation (all splits)",
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "device": str(device),
            "torch": torch.__version__,
            "sizes": {s: int(arrays[f"X_{s}"].shape[0]) for s in ("train", "val", "test")},
        },
        FEATURES_DIR / "extraction_meta.json",
    )


if __name__ == "__main__":
    main()
