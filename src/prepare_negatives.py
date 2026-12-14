"""Negativbilder (ohne Box) aus LVIS/COCO: Alltagsszenen ohne Abfall, gegen Fehlalarme.

Kandidaten sind Innenraum-Szenen mit Personen oder Alltagsgegenstaenden (Handy, Laptop, Tasse ...) ohne annotierte
Flaschen, Dosen, Verpackungen, Papier usw. Weil LVIS nicht in jedem Bild alle Kategorien annotiert, laeuft das
Pruefmodell ueber jedes Bild und CLIP prueft jede Detektion. Haelt CLIP sie fuer ein echtes Abfallobjekt, wird das
Bild verworfen. Die uebrigen Detektionen sind Fehlalarme; diese "harten" Negativbilder werden bevorzugt.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

import cv2
import numpy as np

from common import (
    DEFAULT_WEIGHTS,
    contact_sheet,
    crop,
    download_images,
    load_class_ids,
    predict,
    remove_prefix,
    save_sample,
    scene_clip,
    split_by_key,
    tile,
    use_checker,
)

# LVIS-Kategorien, die auf Abfall oder Verpackungen hindeuten -> Bild nicht verwenden
EXCLUDE = re.compile(
    r"bottle|(^|_)can($|_)|soda|carton|^box$|paper|bag|cup|wrapper|newspaper|magazine|packet|container|jar|(^|_)tin($|_)"
    r"|plastic|envelope|cardboard|tray|straw|lid|packag|tissue|napkin|foil|book|flyer|pamphlet|receipt|ticket|sack"
    r"|garbage|trash|(^|_)bin($|_)|pitcher|jug|carafe|canister|crate|pouch|parcel|milk|juice|ketchup|mustard|yogurt"
    r"|chip|candy|cigarette|poster|notepad|folder|sticker|label|beer|wine|cooler|shopping|basket|bucket|can_opener"
)
INDOOR = {
    "cellular_telephone", "computer_keyboard", "laptop_computer", "mouse_(computer_equipment)", "mug", "remote_control",
    "teddy_bear", "toy", "chair", "armchair", "sofa", "lamp", "television_set", "glove", "watch", "sunglasses",
    "spectacles", "earphone", "headset", "pen", "pencil", "scissors", "toothbrush", "banana", "apple", "orange_(fruit)",
    "wallet", "clock", "pillow", "desk", "computer_monitor", "monitor_(computer_equipment) computer_monitor", "hat",
    "baseball_cap", "necktie", "shirt", "sweater", "jacket", "doll", "stuffed_animal", "cushion", "curtain", "bed",
    "table", "dining_table", "faucet", "sink", "towel", "hand_towel", "plate", "fork", "knife", "spoon", "bowl",
    "drinking_glass", "teapot", "kettle", "vase", "flower_arrangement", "houseplant", "flowerpot", "picture",
    "headband", "bracelet", "necklace", "ring", "wristlet", "hairbrush", "comb", "microphone", "camera", "tablet_computer",
    "speaker_(stereo_equipment)", "charger", "cable", "lightbulb", "mirror", "shoe", "sock", "blanket", "dog", "cat",
}
DROP_IF_OBJECT_PROB = 0.4  # CLIP-Wahrscheinlichkeit (Summe aller Abfallklassen), ab der ein echtes Objekt vermutet wird


def select_candidates(root: Path, rng: random.Random, n: int) -> list[dict]:
    pool = []
    for src in ("train", "val"):
        data = json.loads((root / f"lvis_v1_{src}.json").read_text())
        names = {c["id"]: c["name"] for c in data["categories"]}
        bad = {cid for cid, name in names.items() if EXCLUDE.search(name.lower())}
        person = next(cid for cid, name in names.items() if name == "person")
        indoor = {cid for cid, name in names.items() if name in INDOOR}
        cats = collections.defaultdict(set)
        for a in data["annotations"]:
            cats[a["image_id"]].add(a["category_id"])
        for img in data["images"]:
            c = cats.get(img["id"], set())
            if c & bad:
                continue
            n_indoor = len(c & indoor)
            if n_indoor >= 2 or (person in c and n_indoor >= 1):
                pool.append({"id": img["id"], "url": img["coco_url"]})
    rng.shuffle(pool)
    print(f"LVIS-Kandidaten: {len(pool)}, verwendet: {min(n, len(pool))}", flush=True)
    return pool[:n]


def check_image(image: np.ndarray):
    """(Detektionen, Ausschnitte, CLIP-Urteile). Detektionen = None, wenn wohl ein echtes Abfallobjekt im Bild ist;
    dann enthalten Ausschnitte/Urteile nur das wahrscheinlichste Objekt."""
    dets = predict(image, conf=0.25)
    if not dets:
        return [], [], []
    crops = [crop(image, box) for _, _, box in dets]
    verdicts = scene_clip(crops)
    object_prob = [sum(p for label, p in per.items() if label is not None) for _, _, per in verdicts]
    if max(object_prob) >= DROP_IF_OBJECT_PROB:
        i = int(np.argmax(object_prob))
        return None, [crops[i]], [verdicts[i]]
    return dets, crops, verdicts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--data-yaml", type=Path, default=Path("data.yaml"))
    parser.add_argument("--checker", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--candidates", type=int, default=6000)
    parser.add_argument("--target", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    class_names = {v: k for k, v in load_class_ids(args.data_yaml).items()}
    root = Path("data/raw/lvis")
    items = select_candidates(root, rng, args.candidates)
    folder = root / "negatives"
    download_images(items, folder)
    use_checker(args.checker)

    hard, easy, stats = [], [], collections.Counter()
    hard_tiles, drop_tiles, fa_classes = [], [], collections.Counter()
    for k, item in enumerate(items):
        path = folder / Path(item["url"]).name
        image = cv2.imread(str(path))
        if image is None:
            stats["Download fehlgeschlagen"] += 1
            continue
        dets, crops, verdicts = check_image(image)
        if dets is None:
            stats["verworfen (echtes Objekt?)"] += 1
            drop_tiles.append(tile(crops[0], verdicts[0][0] or "-", 160))
            continue
        if not dets:
            easy.append(path)
            continue
        hard.append(path)
        for (cid, conf, _), c in zip(dets, crops):
            fa_classes[class_names[cid]] += 1
            hard_tiles.append(tile(c, f"{class_names[cid][:10]} {conf:.2f}", 160))
        if k % 500 == 0:
            print(f"  {k}/{len(items)}: hart {len(hard)}, leicht {len(easy)}, {dict(stats)}", flush=True)

    rng.shuffle(easy)
    chosen = hard[: args.target] + easy[: max(0, args.target - len(hard))]
    remove_prefix(args.out_dir, "neg")
    split = split_by_key([p.stem for p in chosen], rng)
    counts = collections.Counter()
    for p in chosen:
        if save_sample(p, [], f"neg_{p.stem}", split[p.stem], args.out_dir):
            counts[split[p.stem]] += 1
    review = Path("data/review/negatives")
    rng.shuffle(hard_tiles)
    contact_sheet(hard_tiles, review / "fehlalarme.jpg")
    contact_sheet(drop_tiles, review / "verworfen.jpg")
    print(f"Hart: {len(hard)}, leicht: {len(easy)}, {dict(stats)}")
    print(f"Fehlalarm-Klassen: {dict(fa_classes)}")
    print(f"Gespeichert: {dict(counts)}")


if __name__ == "__main__":
    main()
