"""Phase 4a: Export trained student model to ONNX and TensorRT.

Converts the KD-trained YOLO12s to deployment formats:
    - ONNX: portable, can be converted to TensorRT on any NVIDIA device
    - TensorRT: optimised engine for Jetson Orin Nano (run this ON the Jetson)

Usage:
    # ONNX export (run anywhere)
    python export.py --weights runs/student_kd/yolo12s_kd_visdrone/weights/best.pt --format onnx

    # TensorRT FP16 export (run on the Jetson Orin Nano)
    python export.py --weights runs/student_kd/yolo12s_kd_visdrone/weights/best.pt --format engine

    # TensorRT INT8 (requires calibration data on device)
    python export.py --weights best.pt --format engine --int8 --data data/visdrone.yaml
"""

import argparse
from pathlib import Path
from ultralytics import YOLO
from utils import patch_aattn_compat


def parse_args():
    p = argparse.ArgumentParser(description="Export YOLO model for deployment")
    p.add_argument("--weights", required=True, help="Trained model checkpoint (.pt)")
    p.add_argument(
        "--format", default="onnx", choices=["onnx", "engine"],
        help="Export format: 'onnx' for ONNX, 'engine' for TensorRT",
    )
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--half", action="store_true", help="FP16 export (default)")
    p.add_argument("--no-half", dest="half", action="store_false", help="Disable FP16")
    p.set_defaults(half=True)
    p.add_argument("--int8", action="store_true", help="INT8 quantization (TensorRT only)")
    p.add_argument("--data", default=None, help="Calibration data for INT8")
    p.add_argument("--simplify", action="store_true", help="Simplify ONNX (default)")
    p.add_argument("--no-simplify", dest="simplify", action="store_false", help="Skip ONNX simplification")
    p.set_defaults(simplify=True)
    p.add_argument("--device", default=None)
    p.add_argument("--batch", type=int, default=1, help="Export batch size")
    return p.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.weights)
    patch_aattn_compat(model.model)

    export_kwargs = dict(
        format=args.format,
        imgsz=args.imgsz,
        half=args.half and not args.int8,
        batch=args.batch,
    )

    if args.format == "onnx":
        export_kwargs["simplify"] = args.simplify
        export_kwargs["opset"] = 17
    elif args.format == "engine":
        if args.int8:
            export_kwargs["int8"] = True
            export_kwargs["half"] = False
            if args.data:
                export_kwargs["data"] = args.data

    if args.device is not None:
        export_kwargs["device"] = args.device

    path = model.export(**export_kwargs)

    print(f"\nExported to: {path}")
    print(f"File size: {Path(path).stat().st_size / 1024 / 1024:.1f} MB")

    if args.format == "onnx":
        print(f"\nTo convert to TensorRT on Jetson, run:")
        print(f"  trtexec --onnx={path} --saveEngine=model.engine --fp16")


if __name__ == "__main__":
    main()
