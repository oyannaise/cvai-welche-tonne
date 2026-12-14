"""Modelle auf Testsets und Negativbildern vergleichen.

Fuer jedes Modell und jedes Testset (YAML, Split "test") werden Precision, Recall, mAP50 und mAP50-95 ausgegeben,
optional pro Klasse. Fuer Ordner oder Listen mit Negativbildern (ohne Abfall) wird gezaehlt, auf wie vielen Bildern
das Modell trotzdem etwas meldet.

Beispiel:
  python src/evaluate.py --weights runs/recycling/yolo11m-v17/weights/best.pt runs/recycling/yolo11m-v18/weights/best.pt \\
      --data data.yaml --negatives data/processed/images/test_negown --per-class
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

from ultralytics import YOLO

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def image_list(source: Path) -> list[str]:
    if source.is_dir():
        return sorted(str(p) for p in source.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return [line.strip() for line in source.read_text().splitlines() if line.strip()]


def evaluate_testset(model: YOLO, data: Path, per_class: bool, device) -> None:
    r = model.val(data=str(data), split="test", batch=32, plots=False, verbose=False, device=device)
    p, rc, m50, m = r.box.mean_results()
    print(f"  {data.stem:24s} P {p:.3f}  R {rc:.3f}  mAP50 {m50:.3f}  mAP50-95 {m:.3f}", flush=True)
    if per_class:
        for i, c in enumerate(r.box.ap_class_index):
            p, rc, m50, m = r.box.class_result(i)
            print(f"    {model.names[int(c)]:22s} P {p:.3f}  R {rc:.3f}  mAP50 {m50:.3f}  mAP50-95 {m:.3f}")


def false_alarms(model: YOLO, source: Path, thresholds: list[float], device) -> None:
    paths = image_list(source)
    dets = [
        list(zip(r.boxes.conf.tolist(), r.boxes.cls.tolist()))
        for r in model.predict(paths, conf=min(thresholds), verbose=False, stream=True, device=device)
    ]
    parts = [f"conf {t}: {sum(any(c >= t for c, _ in d) for d in dets)}/{len(paths)}" for t in thresholds]
    classes = collections.Counter(model.names[int(k)] for d in dets for c, k in d if c >= thresholds[0])
    print(f"  {source.name:24s} Bilder mit Fehlalarm  {'  '.join(parts)}  {dict(classes)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--data", type=Path, nargs="*", default=[], help="Datensatz-YAMLs, ausgewertet wird der Split test")
    parser.add_argument("--negatives", type=Path, nargs="*", default=[], help="Ordner oder Textlisten mit Bildern ohne Abfall")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.35, 0.5])
    parser.add_argument("--per-class", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    for weights in args.weights:
        print(weights, flush=True)
        model = YOLO(str(weights))
        for data in args.data:
            evaluate_testset(model, data, args.per_class, args.device)
        for source in args.negatives:
            false_alarms(model, source, sorted(args.thresholds), args.device)


if __name__ == "__main__":
    main()
