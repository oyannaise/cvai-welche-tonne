"""Basis-Quellen und eigene Aufnahmen ins Projektformat (data/processed) uebernehmen.

Quellen:
  carton       Roboflow carton-count (nur Karton)
  glass        Kaggle arkadiyhacks/drinking-waste-classification, Glasflaschen
  pet-alu      derselbe Datensatz, PET-Flaschen, Aludosen und Mischbilder
  paper        Roboflow objectrecognition-robot/trash-detection-kcsnu-dpdyf v1, Papier + Stichprobe Karton
  bower        Bower Waste Annotations (huggingface.co/datasets/BowerApp/bower-waste-annotations)
  pet-kimura   Roboflow mitsuki-kimura-bc4hy/petbottle v1
  backgrounds  eigene Webcam-Bilder ohne Abfall (capture_backgrounds.py)
  own          eigene gelabelte Webcam-Bilder (capture_labeled.py, capture_sequence.py)
"""

from __future__ import annotations

import argparse
import collections
import random
import shutil
from pathlib import Path

from common import load_class_ids

RF_SPLITS = {"train": "train", "valid": "val", "test": "test"}


def remap_label_file(label_path: Path, source_class_id: int, target_class_id: int) -> list[str]:
    """Boxen einer Quellklasse (Box oder Polygon) als YOLO-Boxen der Zielklasse."""
    lines = []
    for line in label_path.read_text().splitlines():
        fields = line.split()
        if not fields or int(fields[0]) != source_class_id:
            continue
        coords = [float(v) for v in fields[1:]]
        if len(coords) == 4:
            cx, cy, width, height = coords
        else:
            xs, ys = coords[0::2], coords[1::2]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            width, height = max(xs) - min(xs), max(ys) - min(ys)
        cx, cy, width, height = (min(max(v, 0.0), 1.0) for v in (cx, cy, width, height))
        lines.append(f"{target_class_id} {cx:.6f} {cy:.6f} {width:.6f} {height:.6f}")
    return lines


def write_sample(image_path: Path, lines: list[str], prefix: str, out_dir: Path, split: str) -> None:
    dest_name = f"{prefix}_{image_path.name}"
    (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    shutil.copy2(image_path, out_dir / "images" / split / dest_name)
    (out_dir / "labels" / split / f"{Path(dest_name).stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def split_items(items: list, rng: random.Random) -> dict[str, list]:
    rng.shuffle(items)
    n_train, n_val = int(len(items) * 0.8), int(len(items) * 0.1)
    return {"train": items[:n_train], "val": items[n_train : n_train + n_val], "test": items[n_train + n_val :]}


def add_carton(roboflow_dir: Path, out_dir: Path, class_ids: dict[str, int]) -> dict[str, int]:
    root = roboflow_dir / "carton-count"
    added = dict.fromkeys(RF_SPLITS.values(), 0)
    for rf_split, split in RF_SPLITS.items():
        for label_path in (root / rf_split / "labels").glob("*.txt"):
            lines = remap_label_file(label_path, 1, class_ids["Karton"])
            image_path = root / rf_split / "images" / f"{label_path.stem}.jpg"
            if not (1 <= len(lines) <= 5) or not image_path.is_file():
                continue
            write_sample(image_path, lines, "carton", out_dir, split)
            added[split] += 1
    return added


# Klassen in drinking-waste-classification: 0 AluCan, 1 Glass, 2 HDPEM (nicht verwendet), 3 PET
DRINKWASTE_TO_OURS = {0: "Aludose", 1: "Glasflasche", 3: "PET-Flasche"}


def drinkwaste_root() -> Path:
    import kagglehub

    return Path(kagglehub.dataset_download("arkadiyhacks/drinking-waste-classification")) / "Images_of_Waste" / "YOLO_imgs"


def load_drinkwaste(root: Path, pattern: str, mapping: dict[int, int]) -> list[tuple[Path, list[str]]]:
    items = []
    for label_path in sorted(root.glob(pattern)):
        image_path = label_path.with_suffix(".jpg")
        if not image_path.is_file():
            continue
        lines = [line for src_id, cid in mapping.items() for line in remap_label_file(label_path, src_id, cid)]
        if lines:
            items.append((image_path, lines))
    return items


def add_glass(out_dir: Path, class_ids: dict[str, int], rng: random.Random) -> dict[str, int]:
    items = load_drinkwaste(drinkwaste_root(), "Glass*.txt", {1: class_ids["Glasflasche"]})
    added = dict.fromkeys(RF_SPLITS.values(), 0)
    for split, part in split_items(items, rng).items():
        for image_path, lines in part:
            write_sample(image_path, lines, "drinkwaste", out_dir, split)
            added[split] += 1
    return added


def add_pet_alu(out_dir: Path, class_ids: dict[str, int], per_class: int, rng: random.Random) -> dict[str, int]:
    # PET und Alu vor demselben Hintergrund wie die Glasbilder, damit der Hintergrund kein Glas-Merkmal wird.
    root = drinkwaste_root()
    mapping = {src: class_ids[name] for src, name in DRINKWASTE_TO_OURS.items()}
    groups = {name: load_drinkwaste(root, f"{name}*.txt", mapping) for name in ("AluCan", "PET", "mix")}
    for name in ("AluCan", "PET"):
        rng.shuffle(groups[name])
        groups[name] = groups[name][:per_class]
    added = dict.fromkeys(RF_SPLITS.values(), 0)
    for items in groups.values():
        for split, part in split_items(items, rng).items():
            for image_path, lines in part:
                write_sample(image_path, lines, "drinkwaste", out_dir, split)
                added[split] += 1
    return added


TRASHDET_CARDBOARD, TRASHDET_PAPER = 0, 3


def add_paper(roboflow_dir: Path, out_dir: Path, class_ids: dict[str, int], cardboard_sample: int, rng: random.Random) -> dict[str, int]:
    # Alle Papierbilder plus Karton vor demselben Hintergrund, damit der Hintergrund kein Papier-Merkmal wird.
    root = roboflow_dir / "trash-detection"
    n_total = sum(len(list((root / s / "labels").glob("*.txt"))) for s in RF_SPLITS)
    added = dict.fromkeys(RF_SPLITS.values(), 0)
    for rf_split, split in RF_SPLITS.items():
        label_paths = sorted((root / rf_split / "labels").glob("*.txt"))
        cardboard_items = []
        for label_path in label_paths:
            image_path = root / rf_split / "images" / f"{label_path.stem}.jpg"
            if not image_path.is_file():
                continue
            paper = remap_label_file(label_path, TRASHDET_PAPER, class_ids["Papier"])
            cardboard = remap_label_file(label_path, TRASHDET_CARDBOARD, class_ids["Karton"])
            n_boxes = sum(1 for line in label_path.read_text().splitlines() if line.strip())
            if len(paper) + len(cardboard) != n_boxes:
                continue
            if paper and not cardboard:
                write_sample(image_path, paper, "trashdet", out_dir, split)
                added[split] += 1
            elif cardboard and not paper:
                cardboard_items.append((image_path, cardboard))
        n_split = round(cardboard_sample * len(label_paths) / n_total)
        for image_path, lines in rng.sample(cardboard_items, min(n_split, len(cardboard_items))):
            write_sample(image_path, lines, "trashdet", out_dir, split)
            added[split] += 1
    return added


# (Objekt, Material) -> Zielklasse. Nicht gemappte Objekte bleiben ungelabelt und gelten als Hintergrund.
BOWER_MAP: dict[tuple[str, str], str] = {
    ("Box/Card/Tray/Crate", "Fiber - Cardboard / Paper Packaging"): "Karton",
    ("Box/Card/Tray/Crate", "Fiber - Paper"): "Karton",
    ("Gable Top Carton", "Fiber - Cardboard / Paper Packaging"): "Karton",
    ("Aseptic Flat Top Carton", "Composite"): "Karton",
    ("Flexibles/Bag/Wrapper/Foil/Net", "Plastic - Soft"): "Restkunststoff",
    ("Flexibles/Bag/Wrapper/Foil/Net", "Composite"): "Restkunststoff",
    ("Lid/Cap", "Plastic - Hard"): "Restkunststoff",
    ("Cup/Tub/Bowl/Bucket", "Plastic - Hard"): "Restkunststoff",
    ("Box/Card/Tray/Crate", "Plastic - Hard"): "Restkunststoff",
    ("Jar", "Plastic - Hard"): "Restkunststoff",
    ("Tube", "Plastic - Hard"): "Restkunststoff",
    ("Tube", "Plastic - Soft"): "Restkunststoff",
    ("Tube", "Composite"): "Restkunststoff",
    ("Jug", "Plastic - Hard"): "Restkunststoff",
    ("Cosmetics Containers", "Plastic - Hard"): "Restkunststoff",
    ("Can/Tin/Cylinder", "Plastic - Hard"): "Restkunststoff",
    ("Bottle", "Plastic - Hard"): "PET-Flasche",
    ("Can/Tin/Cylinder", "Metal"): "Aludose",
    ("Bottle", "Glass - Coloured"): "Glasflasche",
    ("Bottle", "Glass - Non-coloured"): "Glasflasche",
    ("Paper Product", "Fiber - Paper"): "Papier",
    ("Flexibles/Bag/Wrapper/Foil/Net", "Fiber - Paper"): "Papier",
}


def add_bower(raw_dir: Path, out_dir: Path, class_ids: dict[str, int], rng: random.Random, max_side: int = 1024) -> dict[str, int]:
    import cv2
    import numpy as np
    import pyarrow.parquet as pq

    by_image: dict[str, list[dict]] = collections.defaultdict(list)
    for parquet in sorted(raw_dir.glob("*.parquet")):
        for row in pq.read_table(parquet).to_pylist():
            by_image[row["image_id"]].append(row)
    split_of = {i: split for split, ids in split_items(sorted(by_image), rng).items() for i in ids}

    added = dict.fromkeys(RF_SPLITS.values(), 0)
    for image_id, objects in by_image.items():
        # cv2 dreht nach EXIF; die Boxen passen zu dieser Ausrichtung.
        image = cv2.imdecode(np.frombuffer(objects[0]["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            continue
        h, w = image.shape[:2]
        lines = []
        for obj in objects:
            target = BOWER_MAP.get((obj["object"], obj["material"]))
            if target is None:
                continue
            x1, x2 = sorted((min(max(obj["x1"], 0), w), min(max(obj["x2"], 0), w)))
            y1, y2 = sorted((min(max(obj["y1"], 0), h), min(max(obj["y2"], 0), h)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            lines.append(f"{class_ids[target]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        scale = max_side / max(h, w)
        if scale < 1:
            image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        split = split_of[image_id]
        name = f"bower_{str(image_id).replace('/', '_')}"
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / "images" / split / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out_dir / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        added[split] += 1
    return added


def add_pet_kimura(roboflow_dir: Path, out_dir: Path, class_ids: dict[str, int]) -> dict[str, int]:
    root = roboflow_dir / "petbottle-kimura"
    added = dict.fromkeys(RF_SPLITS.values(), 0)
    for rf_split, split in RF_SPLITS.items():
        for label_path in sorted((root / rf_split / "labels").glob("*.txt")):
            image_path = root / rf_split / "images" / f"{label_path.stem}.jpg"
            lines = remap_label_file(label_path, 0, class_ids["PET-Flasche"])
            if lines and image_path.is_file():
                write_sample(image_path, lines, "petkimura", out_dir, split)
                added[split] += 1
    return added


def block_split(n: int, idx: int) -> str:
    """Zeitlicher Block-Split (80/10/10): aufeinanderfolgende Webcam-Bilder sind fast gleich."""
    n_train, n_val = max(1, round(n * 0.8)), round(n * 0.1)
    return "train" if idx < n_train else "val" if idx < n_train + n_val else "test"


def add_backgrounds(raw_dir: Path, out_dir: Path) -> dict[str, int]:
    images = sorted(raw_dir.glob("*.jpg"))
    added = dict.fromkeys(RF_SPLITS.values(), 0)
    n_train, n_val = int(len(images) * 0.8), int(len(images) * 0.1)
    for idx, image_path in enumerate(images):
        split = "train" if idx < n_train else "val" if idx < n_train + n_val else "test"
        for kind in ("images", "labels"):
            (out_dir / kind / split).mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, out_dir / "images" / split / f"bg_{image_path.name}")
        (out_dir / "labels" / split / f"bg_{image_path.stem}.txt").write_text("", encoding="utf-8")
        added[split] += 1
    return added


def add_own(raw_dir: Path, out_dir: Path) -> dict[str, int]:
    # Alte Kopien loeschen: nach neuen Aufnahmen verschieben sich die Split-Grenzen.
    for old in out_dir.glob("*/*/own_*"):
        old.unlink()
    # Je Objektart (erste Klasse im Label, "bg" fuer leere Bilder) getrennt splitten.
    groups: dict[str, list[Path]] = {}
    for image_path in sorted((raw_dir / "images").glob("*.jpg")):
        label_path = raw_dir / "labels" / f"{image_path.stem}.txt"
        if label_path.is_file():
            first = label_path.read_text().split(maxsplit=1)
            groups.setdefault(first[0] if first else "bg", []).append(image_path)
    added = dict.fromkeys(RF_SPLITS.values(), 0)
    for group in groups.values():
        for idx, image_path in enumerate(group):
            split = block_split(len(group), idx)
            label_path = raw_dir / "labels" / f"{image_path.stem}.txt"
            for src, kind in ((image_path, "images"), (label_path, "labels")):
                dest = out_dir / kind / split / f"own_{src.name}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
            added[split] += 1
    return added


SOURCES = ["carton", "glass", "pet-alu", "paper", "bower", "backgrounds", "own", "pet-kimura"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--data-yaml", type=Path, default=Path("data.yaml"))
    parser.add_argument("--roboflow-dir", type=Path, default=Path("data/raw/roboflow"))
    parser.add_argument("--pet-alu-sample", type=int, default=900, help="max. Bilder je Klasse (PET, Alu)")
    parser.add_argument("--cardboard-sample", type=int, default=200, help="Karton-Bilder aus trash-detection")
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    class_ids = load_class_ids(args.data_yaml)
    rng = random.Random(args.seed)
    run = {
        "carton": lambda: add_carton(args.roboflow_dir, args.out_dir, class_ids),
        "glass": lambda: add_glass(args.out_dir, class_ids, rng),
        "pet-alu": lambda: add_pet_alu(args.out_dir, class_ids, args.pet_alu_sample, rng),
        "paper": lambda: add_paper(args.roboflow_dir, args.out_dir, class_ids, args.cardboard_sample, rng),
        "bower": lambda: add_bower(Path("data/raw/bower"), args.out_dir, class_ids, rng),
        "backgrounds": lambda: add_backgrounds(Path("data/raw/own_backgrounds"), args.out_dir),
        "pet-kimura": lambda: add_pet_kimura(args.roboflow_dir, args.out_dir, class_ids),
        "own": lambda: add_own(Path("data/raw/own_labeled"), args.out_dir),
    }
    for source in SOURCES:
        if source in args.sources:
            print(f"{source}:", run[source]())


if __name__ == "__main__":
    main()
