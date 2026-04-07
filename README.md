# drone-od-pipeline

Knowledge distillation pipeline for drone-view object detection. Trains a YOLO12x teacher on VisDrone, distills into a YOLO12s student optimised for real-time inference on Jetson Orin Nano 8GB.

## Pipeline

```
Phase 1: Setup          ->  Install deps, prepare VisDrone dataset
Phase 2: Teacher        ->  Fine-tune YOLO12x on VisDrone (~42-45% mAP@50)
Phase 3: Distillation   ->  Train YOLO12s with CWD + KL-div KD (~38-42% mAP@50)
Phase 4: Deploy         ->  Export to TensorRT FP16, run on Jetson (~60 FPS)
```

## Quick Start

```bash
pip install -r requirements.txt
pip install flash-attn --no-build-isolation  # requires CUDA toolkit

# 1. Train teacher
python train_teacher.py --epochs 100 --batch 8

# 2. Train student with knowledge distillation
python train_student_kd.py --teacher runs/teacher/yolo12x_visdrone/weights/best.pt

# 3. Evaluate
python evaluate.py \
    --teacher runs/teacher/yolo12x_visdrone/weights/best.pt \
    --student-kd runs/student_kd/yolo12s_kd_visdrone/weights/best.pt

# 4. Export for Jetson
python export.py --weights runs/student_kd/yolo12s_kd_visdrone/weights/best.pt --format onnx
# On Jetson: python export.py --weights best.pt --format engine
```

## Project Structure

```
configs/distill.yaml        KD hyperparameters (alpha, beta, temperature)
data/visdrone.yaml          VisDrone dataset config (auto-downloads)
distillation/
  losses.py                 CWD feature loss + KL-div logit loss
  kd_trainer.py             DetectionTrainer subclass with KD
train_teacher.py            Phase 2: YOLO12x teacher training
train_student_kd.py         Phase 3: YOLO12s student training with KD
evaluate.py                 Model comparison (mAP@50, per-class AP)
export.py                   ONNX / TensorRT export
inference.py                Inference + FPS benchmarking
```

## Knowledge Distillation

The distillation combines two loss signals with the standard detection loss:

- **CWD (Channel-Wise Distillation)**: Aligns P3/P4/P5 neck feature maps between teacher and student using channel-wise softmax + KL divergence. 1x1 conv adaptation layers handle channel dimension mismatch.
- **Logit KD**: Temperature-scaled KL divergence on classification head outputs.

```
total_loss = det_loss + alpha * feature_kd_loss + beta * logit_kd_loss
```

## Models

| Model | Params | VisDrone mAP@50 | Expected Jetson FPS (TRT FP16) (May Deadline) |
|-------|--------|-----------------|-----------------------|
| YOLO12x (teacher) | 59.3M | ~42-45% | ~15-20 |
| YOLO12s (baseline) | 9.1M | ~32-35% | ~60+ |
| YOLO12s + KD | 9.1M | ~38-42% | ~60+ |

## License

MIT
