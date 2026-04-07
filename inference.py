"""Phase 4b: Run inference with exported model on Jetson Orin Nano.

Supports PyTorch (.pt), ONNX (.onnx), and TensorRT (.engine) models.
Can process single images, directories, video files, or camera streams.

Usage:
    # Image inference
    python inference.py --weights best.engine --source image.jpg

    # Video inference
    python inference.py --weights best.engine --source video.mp4

    # Camera stream (Jetson CSI camera)
    python inference.py --weights best.engine --source 0

    # FPS benchmark (no display)
    python inference.py --weights best.engine --source video.mp4 --benchmark
"""

import argparse
import time
from pathlib import Path

from ultralytics import YOLO
from utils import patch_aattn_compat


def parse_args():
    p = argparse.ArgumentParser(description="YOLO inference / benchmark")
    p.add_argument("--weights", required=True, help="Model path (.pt, .onnx, .engine)")
    p.add_argument("--source", required=True, help="Image, video, directory, or camera index")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    p.add_argument("--device", default=None)
    p.add_argument("--save", action="store_true", help="Save results to disk")
    p.add_argument("--show", action="store_true", help="Display results")
    p.add_argument("--benchmark", action="store_true", help="Run FPS benchmark (no display)")
    p.add_argument("--warmup", type=int, default=10, help="Warmup iterations for benchmark")
    p.add_argument("--benchmark-iters", type=int, default=100, help="Benchmark iterations")
    return p.parse_args()


def run_benchmark(model, args):
    """Run FPS benchmark with warmup."""
    import torch
    import numpy as np

    print(f"\nBenchmarking {args.weights} at {args.imgsz}x{args.imgsz}")
    print(f"Warmup: {args.warmup} iters | Benchmark: {args.benchmark_iters} iters\n")

    dummy = np.random.randint(0, 255, (args.imgsz, args.imgsz, 3), dtype=np.uint8)

    for _ in range(args.warmup):
        model.predict(dummy, imgsz=args.imgsz, verbose=False)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    times = []
    for _ in range(args.benchmark_iters):
        t0 = time.perf_counter()
        model.predict(dummy, imgsz=args.imgsz, verbose=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

    times_ms = [t * 1000 for t in times]
    avg = sum(times_ms) / len(times_ms)
    fps = 1000 / avg

    print(f"Latency: {avg:.2f} ms  (min={min(times_ms):.2f}, max={max(times_ms):.2f})")
    print(f"FPS:     {fps:.1f}")
    print(f"Model:   {args.weights}")


def run_inference(model, args):
    """Run inference on source with optional display/save."""
    results = model.predict(
        source=args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=args.save,
        show=args.show,
        stream=True,
    )

    total_objects = 0
    frame_count = 0

    for r in results:
        frame_count += 1
        n = len(r.boxes)
        total_objects += n
        speed = r.speed
        preprocess = speed.get("preprocess", 0)
        inference = speed.get("inference", 0)
        postprocess = speed.get("postprocess", 0)
        total = preprocess + inference + postprocess
        fps = 1000 / total if total > 0 else 0

        if frame_count <= 5 or frame_count % 100 == 0:
            print(
                f"Frame {frame_count}: {n} objects | "
                f"pre={preprocess:.1f}ms inf={inference:.1f}ms post={postprocess:.1f}ms "
                f"total={total:.1f}ms ({fps:.0f} FPS)"
            )

    print(f"\nProcessed {frame_count} frames, {total_objects} total detections")


def main():
    args = parse_args()

    model = YOLO(args.weights)
    patch_aattn_compat(model.model)

    if args.benchmark:
        run_benchmark(model, args)
    else:
        run_inference(model, args)


if __name__ == "__main__":
    main()
