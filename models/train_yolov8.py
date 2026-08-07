"""
Sentinel — Ultralytics YOLOv8 Model Training Script
Optimized for Defense Satellite Image Analysis & Small Military Asset Detection.
"""

import os
import argparse
import yaml
import torch
from ultralytics import YOLO

def check_gpu():
    print("=" * 60)
    print("🛰️ SENTINEL AI: GPU Acceleration Diagnostic")
    print("=" * 60)
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    if cuda_available:
        print(f"GPU Device Name: {torch.cuda.get_device_name(0)}")
        print(f"Device Count: {torch.cuda.device_count()}")
        print(f"VRAM Available: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("⚠️ CUDA GPU not detected. Training will run on CPU (recommended to use GPU for YOLOv8x).")
    print("=" * 60)

def train_yolov8_military_assets(config_path, epochs, imgsz, batch_size, model_type, device):
    """
    Train YOLOv8 on military asset dataset with custom hyperparameters for satellite objects.
    """
    check_gpu()

    print(f"Loading pretrained architecture: {model_type}.pt")
    model = YOLO(f"{model_type}.pt")

    print(f"Initializing training with dataset config: {config_path}")
    print(f"Parameters: Epochs={epochs}, Image Size={imgsz}, Batch Size={batch_size}, Device={device}")

    # Defense satellite specific hyperparameters:
    # 1. AdamW optimizer for stable small object feature convergence
    # 2. Higher box & distribution focal loss weights for pixel-accurate bounding boxes
    # 3. Augmentations tuned for satellite imagery (rotation invariant, hsv shifts, mosaic)
    results = model.train(
        data=config_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        device=device,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        box=7.5,            # Bounding box loss weight
        cls=0.75,           # Class loss weight
        dfl=1.5,            # Distribution focal loss weight for precise boundaries
        hsv_h=0.015,        # Hue shift for multi-spectral RGB variations
        hsv_s=0.7,          # Saturation shift
        hsv_v=0.4,          # Value shift
        degrees=180.0,      # Full 360-degree rotation invariance for satellite views
        translate=0.1,
        scale=0.5,          # Multi-scale training for small vs large targets
        shear=0.1,
        perspective=0.0005,
        flipud=0.5,         # Satellite vertical flip invariance
        fliplr=0.5,         # Satellite horizontal flip invariance
        mosaic=1.0,         # Tile mosaic augmentation for dense target clusters
        mixup=0.15,         # Camouflage & overlapping asset simulation
        copy_paste=0.1,
        save=True,
        project="runs/sentinel_detect",
        name="military_asset_yolov8x",
        exist_ok=True,
        verbose=True
    )

    print("\n✅ Training Complete. Evaluating final validation metrics...")
    val_metrics = model.val()
    
    map50 = val_metrics.box.map50 * 100
    map50_95 = val_metrics.box.map * 100
    precision = val_metrics.box.mp * 100
    recall = val_metrics.box.mr * 100

    print("=" * 60)
    print("📊 SENTINEL MODEL EVALUATION METRICS")
    print("=" * 60)
    print(f"mAP@0.50:        {map50:.2f}% (Target: ≥85.0%)")
    print(f"mAP@0.50:0.95:   {map50_95:.2f}%")
    print(f"Mean Precision:  {precision:.2f}%")
    print(f"Mean Recall:     {recall:.2f}% (Target Small Object Recall: ≥70.0%)")
    print("=" * 60)

    # Export to ONNX & TensorRT for edge/cloud deployment
    print("📦 Exporting optimized weights to ONNX format...")
    try:
        onnx_path = model.export(format="onnx", imgsz=imgsz, dynamic=True)
        print(f"Successfully exported ONNX model to: {onnx_path}")
    except Exception as e:
        print(f"ONNX export notice: {e}")

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sentinel YOLOv8 Military Asset Detector Training Script")
    parser.add_argument("--config", type=str, default="models/military_assets.yaml", help="Path to military_assets.yaml")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Target image patch resolution (e.g. 640 or 512)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--model", type=str, default="yolov8x", help="Model variant: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x")
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu", help="GPU device ID or 'cpu'")

    args = parser.parse_args()
    train_yolov8_military_assets(args.config, args.epochs, args.imgsz, args.batch, args.model, args.device)
