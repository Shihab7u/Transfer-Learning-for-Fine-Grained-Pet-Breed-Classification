"""Download / extract / verify the Oxford-IIIT Pet dataset.

Official source (CC BY-SA 4.0):
    https://www.robots.ox.ac.uk/~vgg/data/pets/
    images.tar.gz, annotations.tar.gz

"""
from __future__ import annotations

import argparse
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data"
ARCHIVES = ("annotations.tar.gz", "images.tar.gz")
EXPECTED_IMAGES = 7390
EXPECTED_TRAINVAL = 3680
EXPECTED_TEST = 3669

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = ROOT / "data" / "oxford-iiit-pet"
DEFAULT_SOURCE = Path.home() / "Downloads" / "oxford-iiit-pet"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", type=Path, default=DEFAULT_SOURCE,
                   help="directory containing images.tar.gz and annotations.tar.gz")
    p.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="extraction directory")
    p.add_argument("--download", action="store_true", help="download archives from the official server first")
    p.add_argument("--check-images", action="store_true",
                   help="open every JPEG to verify integrity (slower)")
    return p.parse_args()


def already_extracted(dest: Path) -> bool:
    return (dest / "annotations" / "trainval.txt").exists() and (dest / "images").is_dir()


def download(url: str, target: Path) -> None:
    if target.exists() and target.stat().st_size > 0:
        print(f"  already downloaded: {target.name} ({target.stat().st_size / 1e6:.0f} MB)")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    start = time.perf_counter()
    with urllib.request.urlopen(url, timeout=120) as response, open(target, "wb") as fh:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        while chunk := response.read(1 << 20):
            fh.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print(f"\n  saved {target.name} in {time.perf_counter() - start:.1f}s")


def extract(archive: Path, dest: Path) -> None:
    print(f"  extracting {archive.name}")
    start = time.perf_counter()
    with tarfile.open(archive, "r:gz") as tar:
        # Python 3.12+ warns unless an extraction filter is given.
        if hasattr(tarfile, "data_filter"):
            tar.extractall(dest, filter="data")
        else:  # pragma: no cover - older Python
            tar.extractall(dest)
    print(f"  done in {time.perf_counter() - start:.1f}s")


def verify(dest: Path, check_images: bool) -> None:
    from PIL import Image

    ann = dest / "annotations"
    image_dir = dest / "images"
    required = [ann / "list.txt", ann / "trainval.txt", ann / "test.txt"]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise SystemExit(f"missing annotation files: {missing}")

    def count_lines(path: Path) -> int:
        with open(path, encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip() and not line.startswith("#"))

    n_trainval, n_test = count_lines(ann / "trainval.txt"), count_lines(ann / "test.txt")
    images = sorted(image_dir.glob("*.jpg"))
    print(f"  trainval={n_trainval} test={n_test} images_on_disk={len(images)}")
    if n_trainval != EXPECTED_TRAINVAL or n_test != EXPECTED_TEST:
        raise SystemExit(
            f"unexpected partition sizes (expected {EXPECTED_TRAINVAL}/{EXPECTED_TEST}); "
            "the official trainval/test files may be corrupted"
        )
    if len(images) != EXPECTED_IMAGES:
        raise SystemExit(f"expected {EXPECTED_IMAGES} JPEGs, found {len(images)}")

    if check_images:
        print("  verifying every JPEG decodes ...")
        bad = []
        start = time.perf_counter()
        for i, path in enumerate(images, 1):
            try:
                with Image.open(path) as im:
                    im.verify()
            except Exception as exc:  # noqa: BLE001 - report the offending file
                bad.append((path.name, str(exc)))
            if i % 1000 == 0:
                print(f"    {i}/{len(images)}")
        print(f"  checked in {time.perf_counter() - start:.1f}s")
        if bad:
            raise SystemExit(f"{len(bad)} corrupt images, e.g. {bad[:5]}")
    print("  dataset verified")


def main() -> int:
    args = parse_args()
    dest = args.dest.resolve()

    if already_extracted(dest):
        print(f"dataset already extracted at {dest}; verifying only")
        verify(dest, args.check_images)
        return 0

    source = args.source.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES:
        archive = source / name
        if args.download and not archive.exists():
            archive.parent.mkdir(parents=True, exist_ok=True)
            download(f"{BASE_URL}/{name}", archive)
        if not archive.exists():
            raise SystemExit(
                f"{archive} not found. Place both official tarballs in {source}, "
                "pass --source, or use --download."
            )
        extract(archive, dest)

    verify(dest, args.check_images)
    print(f"\nDataset ready at {dest}")
    print("Citation: O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, "
          "'Cats and Dogs', CVPR 2012. License: CC BY-SA 4.0.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
