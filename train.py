from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "data.yaml"
BASE_MODEL = ROOT / "models" / "yolo11n.pt"   # COCO-pretrained YOLO11 nano
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def missing_labels(split: str) -> tuple[int, list[str]]:
    """Return (number of images, names of images without a label file) for one split."""
    images = sorted((p for p in (ROOT / "dataset" / split / "images").iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS),
                    key=lambda p: (len(p.stem), p.stem))
    labels = ROOT / "dataset" / split / "labels"
    return len(images), [p.name for p in images if not (labels / f"{p.stem}.txt").is_file()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the YOLO screw detector.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--model", default=str(BASE_MODEL) if BASE_MODEL.is_file() else "yolo11n.pt",
                        help="pretrained checkpoint to start from (downloaded by Ultralytics if missing)")
    args = parser.parse_args()

    # 1. Labels must exist for every image. Ultralytics would silently treat an unlabelled
    #    image as "no screws", which would teach the model to miss screws.
    for split in ("train", "val"):
        n_images, missing = missing_labels(split)
        if missing:
            raise SystemExit(
                f"Cannot train: {len(missing)} of {n_images} {split} images have no label file in "
                f"dataset/{split}/labels/ (e.g. {', '.join(missing[:5])}).\n"
                "The case-study dataset was delivered without bounding-box annotations. Label the images "
                "in an annotation tool (CVAT, Label Studio, Roboflow), export in YOLO format, put the .txt "
                "files in dataset/train/labels and dataset/val/labels, then run this script again.")

    # 2. Fine-tune the pretrained model. Screws lie at any angle, so rotations and flips are safe;
    #    hue is not changed because silver vs. black is how Type C is recognised.
    model = YOLO(args.model)
    model.train(data=str(DATA_YAML), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                patience=25, seed=42, degrees=90, flipud=0.5, fliplr=0.5, hsv_h=0.0,
                project=str(ROOT / "runs"), name="train", exist_ok=True)

    # 3. Keep the best checkpoint (chosen by Ultralytics on the validation set) as best.pt.
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    shutil.copy2(best, ROOT / "best.pt")
    print(f"Saved {ROOT / 'best.pt'}")

    # 4. Validate best.pt on the validation set and print the real metrics.
    metrics = YOLO(str(ROOT / "best.pt")).val(data=str(DATA_YAML), imgsz=args.imgsz, split="val")
    print(f"Validation  precision={metrics.box.mp:.3f}  recall={metrics.box.mr:.3f}  "
          f"mAP50={metrics.box.map50:.3f}  mAP50-95={metrics.box.map:.3f}")


if __name__ == "__main__":
    main()
