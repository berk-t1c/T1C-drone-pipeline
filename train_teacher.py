"""Phase 2: Fine-tune YOLO12x teacher model on VisDrone dataset.

Trains the largest YOLO12 variant on VisDrone-DET using COCO pretrained weights
as initialization. The resulting best.pt is used as the teacher for knowledge
distillation in Phase 3.

Usage:
    python train_teacher.py
    python train_teacher.py --epochs 150 --batch 4 --device 0
"""

import argparse
from ultralytics import YOLO
from utils import patch_aattn_compat


def parse_args():
    p = argparse.ArgumentParser(description="Train YOLO12x teacher on VisDrone")
    p.add_argument("--model", default="yolo12x.pt", help="Pretrained model checkpoint")
    p.add_argument("--data", default="data/visdrone.yaml", help="Dataset config")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default=None, help="CUDA device(s), e.g. 0 or 0,1")
    p.add_argument("--optimizer", default="AdamW")
    p.add_argument("--lr0", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--project", default="runs/teacher")
    p.add_argument("--name", default="yolo12x_visdrone")
    p.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    p.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    return p.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.model)
    patch_aattn_compat(model.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        optimizer=args.optimizer,
        lr0=args.lr0,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        cos_lr=True,
        seed=args.seed,
        mosaic=1.0,
        mixup=0.15,
        scale=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        project=args.project,
        name=args.name,
        resume=args.resume,
        exist_ok=args.resume,
    )

    metrics = model.val(data=args.data, split="test")
    print(f"\nTeacher test results: mAP50={metrics.box.map50:.4f}  mAP50-95={metrics.box.map:.4f}")


if __name__ == "__main__":
    main()
