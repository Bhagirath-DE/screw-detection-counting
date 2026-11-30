from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
BEST_MODEL = ROOT / "best.pt"
VAL_DIR = ROOT / "dataset" / "val" / "images"
OUTPUT_DIR = ROOT / "outputs"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

# Class id -> label, same order as data.yaml.
CLASS_NAMES = {0: "Type A", 1: "Type B", 2: "Type C"}
CLASS_DESCRIPTIONS = {0: "long silver self-drilling screw",
                      1: "short silver self-drilling screw",
                      2: "black drywall screw"}
CLASS_COLORS = {0: (60, 180, 75), 1: (0, 165, 255), 2: (255, 0, 255)}  # BGR: green, orange, magenta
COUNT_COLUMNS = ["type_a_count", "type_b_count", "type_c_count"]
CSV_COLUMNS = ["image_name"] + COUNT_COLUMNS + ["total_count"]


def load_model() -> tuple[str, object]:
    """Return ("yolo", model) if best.pt exists, otherwise ("sam", SAM fallback model)."""
    if BEST_MODEL.is_file():
        return "yolo", YOLO(str(BEST_MODEL))
    import sam_fallback
    return "sam", sam_fallback.load_sam()


def detect_screws(model_info: tuple[str, object], image, conf: float = 0.25) -> list[tuple]:
    """Return one (class_id, x1, y1, x2, y2) tuple per detected screw."""
    kind, model = model_info
    if kind == "yolo":
        result = model.predict(image, conf=conf, imgsz=1024, verbose=False)[0]
        return [(int(c), *box) for box, c in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist())]
    import sam_fallback
    return sam_fallback.detect_screws(model, image)


def count_screws(detections: list[tuple]) -> dict[str, int]:
    """Count detections per class. total_count is always type_a + type_b + type_c."""
    counts = {column: 0 for column in COUNT_COLUMNS}
    for class_id, *_ in detections:
        counts[COUNT_COLUMNS[class_id]] += 1
    counts["total_count"] = sum(counts[column] for column in COUNT_COLUMNS)
    return counts


def draw_detections(image, detections: list[tuple]):
    """Draw a box and a short class label (A, B or C) for every detection on a copy of the image."""
    out = image.copy()
    longest_side = max(image.shape[:2])
    thickness = max(1, round(longest_side / 700))
    font_scale = max(0.4, longest_side / 1600)
    for class_id, x1, y1, x2, y2 in detections:
        color = CLASS_COLORS[class_id]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, color, thickness)
        label = CLASS_NAMES[class_id][-1]  # "Type A" -> "A"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        top = max(p1[1], th + 4)
        cv2.rectangle(out, (p1[0], top - th - 4), (p1[0] + tw + 4, top), color, -1)
        cv2.putText(out, label, (p1[0] + 2, top - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)
    return out


def list_images(path: Path) -> list[Path]:
    """All supported images in a folder (sorted 1, 2, ..., 10), or a single image file."""
    if path.is_file():
        return [path]
    images = [p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(images, key=lambda p: (len(p.stem), p.stem, p.suffix))


def process_images(model_info, image_paths: list[Path], output_dir: Path = OUTPUT_DIR,
                   progress=None) -> pd.DataFrame:
    """Detect + count every image, save annotated images and predictions.csv, return the table."""
    annotated_dir = output_dir / "annotated_images"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, path in enumerate(image_paths):
        if progress:
            progress(i, len(image_paths), path.name)
        image = cv2.imread(str(path))
        if image is None:
            print(f"WARNING: could not read {path.name}, skipped")
            continue
        detections = detect_screws(model_info, image)
        cv2.imwrite(str(annotated_dir / f"{path.stem}_annotated.jpg"), draw_detections(image, detections))
        rows.append({"image_name": path.name, **count_screws(detections)})
    table = pd.DataFrame(rows, columns=CSV_COLUMNS)
    table.to_csv(output_dir / "predictions.csv", index=False)
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect, classify and count screws.")
    parser.add_argument("--input", type=Path, default=VAL_DIR, help="image or folder (default: validation folder)")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR, help="output folder (default: outputs)")
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Not found: {args.input}\n"
                         "Copy the provided validation images to dataset/val/images first "
                         "(see 'Quick start' in README.md), or pass a folder with --input.")
    image_paths = list_images(args.input)
    if not image_paths:
        raise SystemExit(f"No images found in {args.input}")
    model_info = load_model()
    print(f"Model: {'best.pt (trained YOLO)' if model_info[0] == 'yolo' else 'SAM fallback (no best.pt yet)'}")
    print(f"Processing {len(image_paths)} image(s) from {args.input}")

    table = process_images(model_info, image_paths, args.output,
                           progress=lambda i, n, name: print(f"  [{i + 1}/{n}] {name}"))
    assert (table["total_count"] == table[COUNT_COLUMNS].sum(axis=1)).all()

    print("\nCounts per image:")
    print(table.to_string(index=False))
    totals = table[COUNT_COLUMNS + ["total_count"]].sum()
    print("\nOverall counts:")
    for class_id, column in enumerate(COUNT_COLUMNS):
        print(f"  {CLASS_NAMES[class_id]} ({CLASS_DESCRIPTIONS[class_id]}): {totals[column]}")
    print(f"  Total screws: {totals['total_count']}")
    print(f"\nSaved {args.output / 'predictions.csv'} and {args.output / 'annotated_images'}/")


if __name__ == "__main__":
    main()
