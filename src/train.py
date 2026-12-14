"""YOLO11-Detektor auf dem Projektdatensatz trainieren.

Beispiel (Einstellungen des finalen Modells):
  python src/train.py --data data.yaml --model yolo11m.pt --name yolo11m --epochs 100 --patience 20 --batch 32
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data.yaml"))
    parser.add_argument("--model", default="yolo11m.pt", help="vortrainierte Gewichte (COCO) oder eigener Checkpoint")
    parser.add_argument("--name", default="yolo11m")
    parser.add_argument("--project", type=Path, default=Path("runs/recycling"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default=None, help="z.B. 0, cpu oder mps; Standard: automatisch")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        device=args.device,
        project=str(args.project.resolve()),  # absolut, sonst legt Ultralytics den Lauf unter runs/detect/ ab
        name=args.name,
    )


if __name__ == "__main__":  # noetig fuer DataLoader-Worker mit spawn/forkserver
    main()
