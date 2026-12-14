"""Negativbilder mit Baellen und Spielzeug aus LVIS, gegen Fehlalarme bei gruenen, runden Gegenstaenden.

Kandidaten enthalten einen Ball oder ein Spielzeug (mind. --min-area des Bildes), aber weder Abfall noch Essen und
sind noch nicht im Datensatz. Pruefung wie in prepare_negatives.py; harte Negative zuerst, danach nach Gruenanteil.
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
    download_images,
    load_class_ids,
    remove_prefix,
    save_sample,
    split_by_key,
    tile,
    use_checker,
)
from prepare_negatives import EXCLUDE, check_image

TARGETS = {
    "ball", "balloon", "baseball", "basketball", "beachball", "bowling_ball", "cube", "doll", "figurine", "frisbee",
    "football_(American)", "ping-pong_ball", "pinwheel", "puppet", "rag_doll", "soccer_ball", "softball", "tennis_ball",
    "toy", "volleyball", "teddy_bear", "duck",
}
FOOD = re.compile(
    r"apple|banana|orange|lemon|lime|fruit|grape|melon|pear|peach|plum|cherry|berry|kiwi|mango|pineapple|avocado|"
    r"tomato|vegetable|broccoli|cauliflower|carrot|cucumber|lettuce|cabbage|pepper|potato|onion|garlic|zucchini|squash|"
    r"pumpkin|corn|pea($|_)|bean|celery|asparagus|artichoke|olive|mushroom|salad|pizza|sandwich|bread|bun|bagel|"
    r"cake|cookie|donut|doughnut|muffin|pastry|pie|croissant|pretzel|waffle|pancake|toast|burrito|taco|hotdog|"
    r"sausage|hamburger|meat|bacon|ham($|_)|chicken|turkey|fish|egg|cheese|rice|noodle|pasta|soup|food|meal|dessert|"
    r"candy|chocolate|ice_cream|popcorn|nut($|_)|almond|peanut|coconut|date_|fig_|herb|basil|leaf|leaves|plant|flower"
)


def green_fraction(image: np.ndarray, bbox: list[float]) -> float:
    x, y, w, h = map(int, bbox)
    patch = image[max(0, y) : y + h, max(0, x) : x + w]
    if patch.size == 0:
        return 0.0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    return float(((hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 80) & (hsv[..., 2] >= 50)).mean())


def used_coco_ids(out_dir: Path) -> set[str]:
    ids = set()
    for p in (out_dir / "images").glob("*/*.jpg"):
        m = re.search(r"(\d{12})", p.stem)
        if m:
            ids.add(m.group(1))
    return ids


def select_candidates(root: Path, used: set[str], min_area: float) -> list[dict]:
    pool = []
    for src in ("train", "val"):
        data = json.loads((root / f"lvis_v1_{src}.json").read_text())
        names = {c["id"]: c["name"] for c in data["categories"]}
        bad = {cid for cid, n in names.items() if EXCLUDE.search(n.lower()) or FOOD.search(n.lower())}
        target = {cid for cid, n in names.items() if n in TARGETS}
        anns = collections.defaultdict(list)
        for a in data["annotations"]:
            anns[a["image_id"]].append(a)
        for img in data["images"]:
            a = anns.get(img["id"], [])
            if not a or any(x["category_id"] in bad for x in a):
                continue
            area = img["width"] * img["height"]
            big = [x for x in a if x["category_id"] in target and x["area"] >= min_area * area]
            if not big or f"{img['id']:012d}" in used:
                continue
            pool.append({"id": img["id"], "url": img["coco_url"], "boxes": [x["bbox"] for x in big],
                         "cats": sorted({names[x["category_id"]] for x in big})})
    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--data-yaml", type=Path, default=Path("data.yaml"))
    parser.add_argument("--checker", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--candidates", type=int, default=3000)
    parser.add_argument("--target", type=int, default=800)
    parser.add_argument("--min-area", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=16)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    class_names = {v: k for k, v in load_class_ids(args.data_yaml).items()}
    root = Path("data/raw/lvis")
    pool = select_candidates(root, used_coco_ids(args.out_dir), args.min_area)
    print(f"Kandidaten: {len(pool)}", flush=True)
    print("Kategorien:", collections.Counter(c for p in pool for c in p["cats"]).most_common(25), flush=True)
    rng.shuffle(pool)
    items = pool[: args.candidates]
    folder = root / "negatives_toy"
    download_images(items, folder)
    use_checker(args.checker)

    scored, stats = [], collections.Counter()
    hard_tiles, drop_tiles, green_tiles, fa = [], [], [], collections.Counter()
    for k, item in enumerate(items):
        path = folder / Path(item["url"]).name
        image = cv2.imread(str(path))
        if image is None:
            stats["Download fehlgeschlagen"] += 1
            continue
        green = max(green_fraction(image, b) for b in item["boxes"])
        dets, crops, verdicts = check_image(image)
        if dets is None:
            stats["verworfen (echtes Objekt/Essen?)"] += 1
            drop_tiles.append(tile(crops[0], verdicts[0][0] or "-", 160))
            continue
        for (cid, conf, _), c in zip(dets, crops):
            fa[class_names[cid]] += 1
            hard_tiles.append(tile(c, f"{class_names[cid][:10]} {conf:.2f}", 160))
        scored.append((bool(dets), green, path))
        if green >= 0.25:
            x, y, w, h = map(int, item["boxes"][0])
            green_tiles.append(tile(image[max(0, y) : y + h, max(0, x) : x + w], f"{item['cats'][0][:12]} {green:.2f}", 160))
        if k % 500 == 0:
            print(f"  {k}/{len(items)}: behalten {len(scored)}, {dict(stats)}", flush=True)

    scored.sort(key=lambda s: (not s[0], -s[1]))  # harte zuerst, dann gruene
    chosen = [p for _, _, p in scored[: args.target]]
    remove_prefix(args.out_dir, "negtoy")
    split = split_by_key([p.stem for p in chosen], rng)
    counts = collections.Counter()
    for p in chosen:
        if save_sample(p, [], f"negtoy_{p.stem}", split[p.stem], args.out_dir):
            counts[split[p.stem]] += 1
    review = Path("data/review/negtoy")
    contact_sheet(hard_tiles, review / "fehlalarme.jpg")
    contact_sheet(drop_tiles, review / "verworfen.jpg")
    contact_sheet(green_tiles, review / "gruene_objekte.jpg")
    n_hard = sum(h for h, _, _ in scored[: args.target])
    n_green = sum(g >= 0.25 for _, g, _ in scored[: args.target])
    print(f"Gewaehlt: {len(chosen)} (hart {n_hard}, gruen >= 25 % {n_green}), {dict(stats)}")
    print(f"Fehlalarm-Klassen: {dict(fa)}")
    print(f"Gespeichert: {dict(counts)}")


if __name__ == "__main__":
    main()
