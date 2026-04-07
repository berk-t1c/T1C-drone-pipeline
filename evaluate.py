"""Evaluate and compare teacher, baseline student, and KD student on VisDrone.

Runs Ultralytics val() on each model and prints a comparison table of
mAP@50, mAP@50-95, and per-class AP.

Usage:
    python evaluate.py \
        --teacher runs/teacher/yolo12x_visdrone/weights/best.pt \
        --student-kd runs/student_kd/yolo12s_kd_visdrone/weights/best.pt

    # Optionally include a baseline student (trained without KD):
    python evaluate.py \
        --teacher runs/teacher/yolo12x_visdrone/weights/best.pt \
        --student-baseline runs/student_baseline/weights/best.pt \
        --student-kd runs/student_kd/yolo12s_kd_visdrone/weights/best.pt
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
from utils import patch_aattn_compat


def _short_name(weights_path: str) -> str:
    """Extract a human-readable short name from a weights path."""
    parts = Path(weights_path).parts
    if len(parts) >= 3:
        return parts[-3]
    return Path(weights_path).stem


VISDRONE_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]


def evaluate_model(weights: str, data: str, split: str, device=None) -> dict:
    """Run validation and return key metrics."""
    model = YOLO(weights)
    patch_aattn_compat(model.model)
    metrics = model.val(data=data, split=split, device=device, verbose=False)
    box = metrics.box

    result = {
        "weights": weights,
        "mAP50": box.map50,
        "mAP50-95": box.map,
        "precision": box.mp,
        "recall": box.mr,
    }

    if hasattr(box, "ap50") and box.ap50 is not None:
        for i, name in enumerate(VISDRONE_CLASSES):
            if i < len(box.ap50):
                result[f"AP50_{name}"] = box.ap50[i]

    return result


def print_comparison(results: list[dict]):
    """Print a formatted comparison table."""
    header = f"{'Model':<45} {'mAP50':>8} {'mAP50-95':>10} {'Prec':>8} {'Recall':>8}"
    sep = "-" * len(header)

    print(f"\n{sep}")
    print(header)
    print(sep)
    for r in results:
        name = _short_name(r["weights"])
        print(
            f"{name:<45} {r['mAP50']:>8.4f} {r['mAP50-95']:>10.4f} "
            f"{r['precision']:>8.4f} {r['recall']:>8.4f}"
        )
    print(sep)

    if len(results) >= 2 and all(f"AP50_{c}" in r for r in results for c in VISDRONE_CLASSES):
        print(f"\n{'Per-class AP@50':>45}", end="")
        for r in results:
            name = _short_name(r["weights"])
            print(f" {name[:12]:>12}", end="")
        print()
        print("-" * (45 + 12 * len(results) + len(results)))
        for cls_name in VISDRONE_CLASSES:
            key = f"AP50_{cls_name}"
            print(f"{cls_name:>45}", end="")
            for r in results:
                print(f" {r.get(key, 0.0):>12.4f}", end="")
            print()


def parse_args():
    p = argparse.ArgumentParser(description="Compare models on VisDrone")
    p.add_argument("--teacher", default=None, help="Teacher weights")
    p.add_argument("--student-baseline", default=None, help="Baseline student (no KD)")
    p.add_argument("--student-kd", required=True, help="KD student weights")
    p.add_argument("--data", default="data/visdrone.yaml")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--device", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    results = []

    if args.teacher:
        print(f"Evaluating teacher: {args.teacher}")
        results.append(evaluate_model(args.teacher, args.data, args.split, args.device))

    if args.student_baseline:
        print(f"Evaluating baseline student: {args.student_baseline}")
        results.append(evaluate_model(args.student_baseline, args.data, args.split, args.device))

    print(f"Evaluating KD student: {args.student_kd}")
    results.append(evaluate_model(args.student_kd, args.data, args.split, args.device))

    print_comparison(results)

    if args.teacher and len(results) >= 2:
        teacher_map = results[0]["mAP50"]
        kd_map = results[-1]["mAP50"]
        if args.student_baseline:
            base_map = results[1]["mAP50"]
            gap = teacher_map - base_map
            recovered = (kd_map - base_map) / gap * 100 if gap > 0 else 0
            print(f"\nKD recovery: {recovered:.1f}% of teacher-student gap closed")
            print(f"  Teacher: {teacher_map:.4f}  Baseline: {base_map:.4f}  KD: {kd_map:.4f}")


if __name__ == "__main__":
    main()
