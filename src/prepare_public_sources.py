"""Oeffentliche Datensaetze mit eigenem Format ins Projektformat (data/processed) uebernehmen.

Quellen:
  warp           WaRP-D, Sortieranlage (Kaggle parohod/warp-waste-recycling-plant-dataset)
  swim3          SWiM3, Smartphone-Fotos (github.com/Burhan-Ahmed/SWiM3-Dataset)
  plasticvision  PlasticVision-BD (data.mendeley.com/datasets/wsxmhf8sgv/2)
  openimages     Open Images V7: Plastic bag, Tin can
  mju            MJU-Waste, Personen halten Abfall in die Kamera; Klassen per CLIP

Bilder mit einer Quellklasse, die sich nicht auf unsere Klassen abbilden laesst, werden ganz verworfen,
damit das Objekt nicht als Hintergrund gelernt wird.
"""

from __future__ import annotations

import argparse
import collections
import csv
import random
import re
from pathlib import Path

import cv2
import numpy as np

from common import (
    DEFAULT_WEIGHTS,
    SPLITS,
    ClipClassifier,
    dedup_variants,
    iou,
    load_class_ids,
    predict,
    remap_yolo_file,
    remove_prefix,
    save_sample,
    split_by_key,
    tile,
    use_checker,
    write_review,
    yolo_line,
)

# --- WaRP-D ---------------------------------------------------------------------------------------------------
WARP_MAP: dict[int, str | None] = {
    **{i: "PET-Flasche" for i in (0, 1, 2, 3, 4, 5, 6, 7, 11, 12, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24)},
    8: "Aludose",
    9: "Karton",  # juice-cardboard
    10: "Karton",  # milk-cardboard
    13: "Karton",  # detergent-box
    14: "Restkunststoff",  # canister
    25: "Glasflasche",
    26: "Glasflasche",
    27: "Glasflasche",
}


def add_warp(root: Path, out_dir: Path, class_ids: dict[str, int], rng: random.Random, max_pet_only: int = 300) -> dict[str, int]:
    # WaRP besteht fast nur aus PET; Bilder ohne andere Klassen werden begrenzt.
    remove_prefix(out_dir, "warp")
    added = dict.fromkeys(SPLITS, 0)
    pet = str(class_ids["PET-Flasche"])
    for src_split in ("train", "test"):
        label_paths = sorted((root / "Warp-D" / src_split / "labels").glob("*.txt"))
        rng.shuffle(label_paths)
        pet_only_budget = max_pet_only if src_split == "train" else max_pet_only // 5
        for label_path in label_paths:
            image_path = root / "Warp-D" / src_split / "images" / f"{label_path.stem}.jpg"
            lines = remap_yolo_file(label_path, WARP_MAP, class_ids)
            if not lines or not image_path.is_file():
                continue
            if all(line.split()[0] == pet for line in lines):
                if pet_only_budget <= 0:
                    continue
                pet_only_budget -= 1
            # Nachbarframes bleiben im selben Split: WaRP-train -> train, WaRP-test -> val/test.
            split = "train" if src_split == "train" else ("val" if rng.random() < 0.5 else "test")
            if save_sample(image_path, lines, f"warp_{label_path.stem}", split, out_dir):
                added[split] += 1
    return added


# --- MJU-Waste ------------------------------------------------------------------------------------------------
MJU_CLIP = ClipClassifier(
    {
        "PET-Flasche": ["a clear plastic water bottle", "a plastic PET soda bottle", "a plastic drink bottle"],
        "Aludose": ["an aluminium beverage can", "a soda can", "a beer can"],
        "Glasflasche": ["a glass bottle", "a glass beer bottle", "a glass wine bottle"],
        "Karton": ["a cardboard box", "a paper carton package", "a juice carton", "a cardboard packaging box"],
        "Restkunststoff": ["a plastic bag", "a plastic wrapper", "a plastic cup", "a plastic food container", "a plastic snack packet", "a plastic lid"],
        "Papier": ["a sheet of paper", "a crumpled piece of paper", "a paper napkin or tissue", "a newspaper", "a paper flyer", "a book"],
        None: ["a banana peel", "fruit", "food waste", "a battery", "a pen", "chopsticks", "a phone", "a cloth", "a toy", "a ceramic mug", "a sponge"],
    },
    template="a photo of a person holding {}",
)


def add_mju(root: Path, out_dir: Path, class_ids: dict[str, int], rng: random.Random, min_prob: float = 0.6) -> dict[str, int]:
    # Die mitgelieferten Boxen sind verschoben, die Masken stimmen: Boxen aus den Masken-Komponenten bilden.
    # Klasse je Objekt per CLIP; unsichere oder fremde Objekte -> Bild verwerfen.
    remove_prefix(out_dir, "mju")
    added = dict.fromkeys(SPLITS, 0)
    dropped = 0
    review: dict[str, list] = {}
    for split in SPLITS:
        for stem in (root / "ImageSets/Segmentation" / f"{split}.txt").read_text().split():
            image_path = root / "JPEGImages" / f"{stem}.png"
            mask = cv2.imread(str(root / "SegmentationClass" / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
            image = cv2.imread(str(image_path))
            if mask is None or image is None:
                continue
            if mask.ndim == 3:
                mask = mask.max(axis=2)
            h, w = mask.shape
            n, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8))
            objects, crops = [], []
            for x, y, bw, bh, area in stats[1:n]:
                if area < 150:
                    continue
                pad = int(max(bw, bh) * 0.15) + 8
                crops.append(image[max(0, y - pad) : min(h, y + bh + pad), max(0, x - pad) : min(w, x + bw + pad)])
                objects.append((x, y, bw, bh))
            lines, ok = [], bool(objects)
            for (x, y, bw, bh), c, (label, prob, _) in zip(objects, crops, MJU_CLIP(crops) if crops else []):
                if label is None or prob < min_prob:
                    ok = False
                    break
                lines.append(yolo_line(class_ids[label], (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h))
                review.setdefault(label, []).append(tile(c))
            if not ok or not lines:
                dropped += 1
                continue
            if save_sample(image_path, lines, f"mju_{stem}", split, out_dir):
                added[split] += 1
    print(f"  MJU verworfen (unsicher/leer): {dropped}")
    write_review(review, out_dir.parent / "review" / "mju")
    return added


# --- Open Images V7 -------------------------------------------------------------------------------------------
OI_MAP = {"/m/05gqfk": "Restkunststoff", "/m/02jnhm": "Aludose"}


def add_openimages(root: Path, out_dir: Path, class_ids: dict[str, int], rng: random.Random) -> dict[str, int]:
    # keep.csv enthaelt nur Bilder ohne Flaschen/Boxen/Becher und ohne Gruppen-Boxen.
    # Dosen muss das Pruefmodell als Aludose bestaetigen (sortiert Konservendosen aus).
    remove_prefix(out_dir, "oi")
    rows_of: dict[str, list] = collections.defaultdict(list)
    split_of: dict[str, str] = {}
    for row in csv.reader((root / "keep.csv").open()):
        src_split, image_id = row[0], row[1]
        rows_of[image_id].append(row)
        split_of[image_id] = {"train": "train", "validation": "val", "test": "test"}[src_split]
    added = dict.fromkeys(SPLITS, 0)
    reasons = collections.Counter()
    alu = class_ids["Aludose"]
    for image_id, rows in sorted(rows_of.items()):
        image_path = root / "images" / f"{image_id}.jpg"
        image = cv2.imread(str(image_path))
        if image is None or len(rows) > 6:
            reasons["fehlt/zu viele Boxen"] += 1
            continue
        h, w = image.shape[:2]
        gt = [(OI_MAP[r[3]], (float(r[5]) * w, float(r[7]) * h, float(r[6]) * w, float(r[8]) * h)) for r in rows]
        preds = predict(image, 0.25)
        if any(name == "Aludose" and not any(p[0] == alu and iou(p[2], box) > 0.4 for p in preds) for name, box in gt):
            reasons["Dose nicht bestaetigt"] += 1
            continue
        if any(p[1] >= 0.5 and all(iou(p[2], box) < 0.2 for _, box in gt) for p in preds):
            reasons["ungelabeltes Objekt"] += 1
            continue
        lines = [
            yolo_line(class_ids[name], (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)
            for name, (x0, y0, x1, y1) in gt
        ]
        split = split_of[image_id]
        if split == "train" and rng.random() < 0.1:
            split = "val"
        if save_sample(image_path, lines, f"oi_{image_id}", split, out_dir):
            added[split] += 1
    print("  Open Images verworfen:", dict(reasons))
    return added


# --- SWiM3 ----------------------------------------------------------------------------------------------------
# Klassen aus Old_version/classes.txt. Nicht gemappt (Bild wird verworfen): 0 Cup (Papier und Plastik gemischt),
# 2 Plastic (enthaelt auch Flaschen).
SWIM3_MAP: dict[int, str | None] = {
    1: "PET-Flasche",
    3: "Aludose",
    4: "Restkunststoff",  # Strohhalm
    5: "Papier",
    6: "Restkunststoff",  # Plastikdeckel
    7: "Karton",
    8: None,  # Metalldeckel
    9: None,  # Holz
}


def add_swim3(root: Path, out_dir: Path, class_ids: dict[str, int], rng: random.Random) -> dict[str, int]:
    remove_prefix(out_dir, "swim3")
    images = [p for p in (root / "Old_version/images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    originals = dedup_variants(images, lambda n: re.sub(r"(_aug\d+)?\.(jpe?g|png)$", "", n, flags=re.I))
    split_of = split_by_key(list(originals), rng)
    added = dict.fromkeys(SPLITS, 0)
    for key, image_path in originals.items():
        label_path = root / "Old_version/labels" / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue
        lines = remap_yolo_file(label_path, SWIM3_MAP, class_ids)
        if not lines:
            continue
        name = "swim3_" + re.sub(r"[^A-Za-z0-9_-]", "_", key)[:80]
        if save_sample(image_path, lines, name, split_of[key], out_dir):
            added[split_of[key]] += 1
    return added


# --- PlasticVision-BD -----------------------------------------------------------------------------------------
PV_MAP: dict[int, str | None] = {0: "PET-Flasche", 1: "Restkunststoff", 2: "Restkunststoff", 3: "Restkunststoff", 4: "Restkunststoff"}


def add_plasticvision(root: Path, out_dir: Path, class_ids: dict[str, int], rng: random.Random, max_images: int = 2500) -> dict[str, int]:
    remove_prefix(out_dir, "pvbd")
    images = [p for split in ("train", "valid", "test") for p in (root / split / "images").glob("*.jpg")]
    originals = dedup_variants(images, lambda n: n.split(".rf.")[0])
    keys = sorted(originals)
    rng.shuffle(keys)
    keys = keys[:max_images]
    split_of = split_by_key(keys, rng)
    added = dict.fromkeys(SPLITS, 0)
    for key in keys:
        image_path = originals[key]
        label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
        if not label_path.is_file():
            continue
        lines = remap_yolo_file(label_path, PV_MAP, class_ids)
        if not lines:
            continue
        if save_sample(image_path, lines, f"pvbd_{key[:80]}", split_of[key], out_dir):
            added[split_of[key]] += 1
    return added


SOURCES = {
    "warp": add_warp,
    "mju": add_mju,
    "openimages": add_openimages,
    "swim3": add_swim3,
    "plasticvision": add_plasticvision,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--data-yaml", type=Path, default=Path("data.yaml"))
    parser.add_argument("--sources", nargs="+", choices=sorted(SOURCES), default=sorted(SOURCES))
    parser.add_argument("--warp-dir", type=Path, default=Path.home() / ".cache/kagglehub/datasets/parohod/warp-waste-recycling-plant-dataset/versions/3")
    parser.add_argument("--checker", type=Path, default=DEFAULT_WEIGHTS, help="Pruefmodell fuer Open Images")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if "openimages" in args.sources:
        use_checker(args.checker)
    class_ids = load_class_ids(args.data_yaml)
    rng = random.Random(args.seed)
    roots = {
        "warp": args.warp_dir,
        "mju": Path("data/raw/mju_waste"),
        "openimages": Path("data/raw/openimages"),
        "swim3": Path("data/raw/swim3"),
        "plasticvision": Path("data/raw/plasticvision_bd/plastic waste"),
    }
    for source in args.sources:
        print(f"{source}:", SOURCES[source](roots[source], args.out_dir, class_ids, rng))


if __name__ == "__main__":
    main()
