"""TACO (tacodataset.org) herunterladen, auf die Projektklassen abbilden und 80/10/10 splitten.

Klasse "Restkunststoff" umfasst alles, was in der Schweiz in den Kehricht (Abfallsack) gehoert.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import ssl
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import certifi

from common import load_class_ids

TACO_ANNOTATIONS_URL = "https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json"

# Python.framework auf macOS nutzt die System-Zertifikate nicht automatisch.
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())

TACO_CATEGORY_MAP: dict[str, str] = {
    "Clear plastic bottle": "PET-Flasche",
    "Other plastic bottle": "PET-Flasche",
    "Drink can": "Aludose",
    "Glass bottle": "Glasflasche",
    "Other carton": "Karton",
    "Corrugated carton": "Karton",
    "Drink carton": "Karton",
    "Meal carton": "Karton",
    "Egg carton": "Karton",
    "Pizza box": "Karton",
    "Toilet tube": "Karton",
    "Plastic film": "Restkunststoff",
    "Other plastic": "Restkunststoff",
    "Other plastic wrapper": "Restkunststoff",
    "Plastic bottle cap": "Restkunststoff",
    "Plastic straw": "Restkunststoff",
    "Styrofoam piece": "Restkunststoff",
    "Disposable plastic cup": "Restkunststoff",
    "Plastic lid": "Restkunststoff",
    "Single-use carrier bag": "Restkunststoff",
    "Crisp packet": "Restkunststoff",
    "Disposable food container": "Restkunststoff",
    "Plastic utensils": "Restkunststoff",
    "Garbage bag": "Restkunststoff",
    "Foam food container": "Restkunststoff",
    "Foam cup": "Restkunststoff",
    "Squeezable tube": "Restkunststoff",
    "Six pack rings": "Restkunststoff",
    "Plastic glooves": "Restkunststoff",
    "Tupperware": "Restkunststoff",
    "Polypropylene bag": "Restkunststoff",
    "Other plastic container": "Restkunststoff",
    "Other plastic cup": "Restkunststoff",
    "Spread tub": "Restkunststoff",
    "Tissues": "Restkunststoff",
    "Paper cup": "Restkunststoff",
    "Paper straw": "Restkunststoff",
    "Broken glass": "Restkunststoff",
    "Rope & strings": "Restkunststoff",
    "Shoe": "Restkunststoff",
    "Carded blister pack": "Restkunststoff",
    "Aluminium blister pack": "Restkunststoff",
    "Magazine paper": "Papier",
    "Wrapping paper": "Papier",
    "Normal paper": "Papier",
    "Paper bag": "Papier",
    "Plastified paper bag": "Papier",
    "Food waste": "Kompost",
}

def download(url: str, dest: Path, timeout: float = 20.0) -> None:
    if dest.is_file():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(request, timeout=timeout, context=SSL_CONTEXT) as response, tmp_path.open("wb") as out:
        shutil.copyfileobj(response, out)
    tmp_path.rename(dest)


def build_boxes_by_image(
    data: dict, class_ids: dict[str, int]
) -> tuple[dict[int, list[tuple[int, float, float, float, float]]], dict[int, dict]]:
    id_to_category = {c["id"]: c["name"] for c in data["categories"]}
    images_by_id = {img["id"]: img for img in data["images"]}

    boxes_by_image: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    for ann in data["annotations"]:
        category_name = id_to_category[ann["category_id"]]
        target_class = TACO_CATEGORY_MAP.get(category_name)
        if target_class is None:
            continue

        image = images_by_id[ann["image_id"]]
        img_w, img_h = image["width"], image["height"]
        x_min, y_min, box_w, box_h = ann["bbox"]
        if box_w <= 0 or box_h <= 0:
            continue

        x_center = min(max((x_min + box_w / 2) / img_w, 0.0), 1.0)
        y_center = min(max((y_min + box_h / 2) / img_h, 0.0), 1.0)
        norm_w = min(box_w / img_w, 1.0)
        norm_h = min(box_h / img_h, 1.0)

        boxes_by_image[ann["image_id"]].append(
            (class_ids[target_class], x_center, y_center, norm_w, norm_h)
        )

    return boxes_by_image, images_by_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/taco"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--data-yaml", type=Path, default=Path("data.yaml"))
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--full-res", action="store_true", help="Originalaufloesung statt 640px-Thumbnail laden."
    )
    args = parser.parse_args()

    class_ids = load_class_ids(args.data_yaml)

    annotations_path = args.raw_dir / "annotations.json"
    if not annotations_path.is_file():
        print("Lade TACO-Annotationen ...")
        download(TACO_ANNOTATIONS_URL, annotations_path)

    with annotations_path.open(encoding="utf-8") as f:
        data = json.load(f)

    boxes_by_image, images_by_id = build_boxes_by_image(data, class_ids)
    relevant_image_ids = sorted(boxes_by_image)
    print(f"{len(relevant_image_ids)} von {len(data['images'])} TACO-Bildern enthalten eine relevante Box.")

    print(f"Lade {len(relevant_image_ids)} Bilder herunter ...")
    image_paths: dict[int, Path] = {}
    for image_id in relevant_image_ids:
        image = images_by_id[image_id]
        flat_name = "taco_" + image["file_name"].replace("/", "_")
        image_paths[image_id] = args.raw_dir / "images" / flat_name

    failed_ids: set[int] = set()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_to_id = {}
        for image_id in relevant_image_ids:
            image = images_by_id[image_id]
            url = image["flickr_url"] if args.full_res else (image.get("flickr_640_url") or image["flickr_url"])
            future_to_id[pool.submit(download, url, image_paths[image_id])] = image_id

        done = 0
        for future in as_completed(future_to_id):
            image_id = future_to_id[future]
            done += 1
            try:
                future.result()
            except (urllib.error.URLError, OSError) as exc:
                failed_ids.add(image_id)
                print(f"  Warnung: Download fehlgeschlagen fuer Bild {image_id}: {exc}")
            if done % 200 == 0:
                print(f"  {done}/{len(relevant_image_ids)} verarbeitet ...")

    usable_ids = [i for i in relevant_image_ids if i not in failed_ids]
    print(f"{len(usable_ids)} Bilder erfolgreich geladen ({len(failed_ids)} fehlgeschlagen).")

    rng = random.Random(args.seed)
    rng.shuffle(usable_ids)
    n = len(usable_ids)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)
    splits = {
        "train": usable_ids[:n_train],
        "val": usable_ids[n_train : n_train + n_val],
        "test": usable_ids[n_train + n_val :],
    }

    class_names = {class_id: name for name, class_id in class_ids.items()}
    split_class_counts: dict[str, Counter] = {}

    for split, ids in splits.items():
        images_out = args.out_dir / "images" / split
        labels_out = args.out_dir / "labels" / split
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)

        counter: Counter = Counter()
        for image_id in ids:
            src = image_paths[image_id]
            shutil.copy2(src, images_out / src.name)

            lines = []
            for class_id, x_center, y_center, width, height in boxes_by_image[image_id]:
                lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
                counter[class_names[class_id]] += 1
            (labels_out / f"{src.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

        split_class_counts[split] = counter

    print()
    header = f"{'Klasse':16s}" + "".join(f"{split:>8s}" for split in splits)
    print(header)
    for name in class_ids:
        row = "".join(f"{split_class_counts[split][name]:8d}" for split in splits)
        print(f"{name:16s}{row}")


if __name__ == "__main__":
    main()
