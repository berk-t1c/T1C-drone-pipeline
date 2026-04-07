"""Phase 3: Train YOLO12s student with knowledge distillation from YOLO12x teacher.

The teacher model must be trained first (see train_teacher.py).  This script
loads the frozen teacher weights, then trains a smaller student model using a
combination of:
    - Standard detection loss (BCE + CIoU + DFL)
    - CWD feature distillation on P3/P4/P5 neck outputs
    - KL-divergence logit distillation on detection head outputs

Usage:
    python train_student_kd.py
    python train_student_kd.py --teacher runs/teacher/yolo12x_visdrone/weights/best.pt
    python train_student_kd.py --alpha 0.3 --beta 0.7 --temperature 3.0
"""

import argparse
import yaml
from pathlib import Path

from distillation import KDDetectionTrainer


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLO12s with KD from YOLO12x teacher")

    p.add_argument(
        "--config", default="configs/distill.yaml",
        help="KD config file with all hyperparameters",
    )
    p.add_argument("--teacher", default=None, help="Override teacher weights path")
    p.add_argument("--student", default=None, help="Override student model")
    p.add_argument("--alpha", type=float, default=None, help="Feature KD weight")
    p.add_argument("--beta", type=float, default=None, help="Logit KD weight")
    p.add_argument("--temperature", type=float, default=None, help="KD temperature")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    p.add_argument("--resume", action="store_true")

    return p.parse_args()


def main():
    args = parse_args()

    cfg = {}
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

    teacher = args.teacher or cfg.get("teacher_weights", "runs/teacher/yolo12x_visdrone/weights/best.pt")
    alpha = args.alpha if args.alpha is not None else cfg.get("alpha", 0.5)
    beta = args.beta if args.beta is not None else cfg.get("beta", 0.5)
    temperature = args.temperature if args.temperature is not None else cfg.get("temperature", 4.0)

    overrides = {
        "model": args.student or cfg.get("student_model", "yolo12s.pt"),
        "data": cfg.get("data", "data/visdrone.yaml"),
        "epochs": args.epochs if args.epochs is not None else cfg.get("epochs", 150),
        "imgsz": cfg.get("imgsz", 640),
        "batch": args.batch if args.batch is not None else cfg.get("batch", 16),
        "optimizer": cfg.get("optimizer", "AdamW"),
        "lr0": cfg.get("lr0", 0.001),
        "weight_decay": cfg.get("weight_decay", 0.05),
        "warmup_epochs": cfg.get("warmup_epochs", 5),
        "cos_lr": cfg.get("cos_lr", True),
        "mosaic": cfg.get("mosaic", 1.0),
        "mixup": cfg.get("mixup", 0.15),
        "scale": cfg.get("scale", 0.5),
        "hsv_h": cfg.get("hsv_h", 0.015),
        "hsv_s": cfg.get("hsv_s", 0.7),
        "hsv_v": cfg.get("hsv_v", 0.4),
        "project": cfg.get("project", "runs/student_kd"),
        "name": cfg.get("name", "yolo12s_kd_visdrone"),
        "seed": args.seed if args.seed is not None else cfg.get("seed", 0),
        "resume": args.resume,
        "exist_ok": args.resume,
    }

    if args.device is not None:
        overrides["device"] = args.device

    trainer = KDDetectionTrainer(
        teacher_weights=teacher,
        alpha=alpha,
        beta=beta,
        temperature=temperature,
        overrides=overrides,
    )
    trainer.train()

    print(f"\nStudent (KD) training complete.")
    print(f"Best weights: {trainer.best}")


if __name__ == "__main__":
    main()
