"""Roboflow-Datensaetze und LVIS ins Projektformat (data/processed) uebernehmen.

Die Roboflow-Exporte (YOLOv8-Format) liegen unter data/raw/roboflow/<name>/, LVIS v1 unter data/raw/lvis/.

Filter:
  - Roboflow-Augmentierungen (".rf.<hash>") werden pro Original gruppiert; Split 80/10/10 pro Original.
  - CLIP prueft jede Box. Haelt CLIP sie sicher fuer eine andere Klasse, wird das Bild verworfen.
    Bei groben Quellklassen ("plastic", "paper") entscheidet CLIP zwischen den erlaubten Zielklassen.
  - Findet das Pruefmodell sicher ein Objekt ohne Label, wird das Bild verworfen.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

import cv2
import yaml

from common import (
    DEFAULT_WEIGHTS,
    SPLITS,
    crop,
    download_images,
    iou,
    is_mosaic,
    load_class_ids,
    predict,
    remove_prefix,
    save_sample,
    scene_clip,
    split_by_key,
    tile,
    unlabeled_object,
    use_checker,
    write_review,
    xyxy_to_line,
    yolo_to_xyxy,
)

# Pro Quelle: "map" (Klassen-ID) oder "names" (Klassenname) -> Zielklasse, "clip" oder None (Box ignorieren).
# Fehlt eine Quellklasse im Mapping, wird das Bild verworfen. Optionen:
#   clip_allowed / clip_names  erlaubte Zielklassen, wenn CLIP entscheidet
#   max_boxes                  Bilder mit mehr Boxen verwerfen (dichte Szenen sind oft unvollstaendig gelabelt)
#   max_originals              Anzahl Originalbilder begrenzen
#   variants                   mehrere Augmentierungen pro Original behalten
#   keep_empty                 Bilder ohne verbleibende Box als Hintergrund behalten
#   min_box_frac               Bilder mit sehr kleinen Objekten verwerfen
#   require_match              jede Box muss vom Pruefmodell bestaetigt werden
#   single_color               nur farbige Bilder mit genau einem Objekt
#   no_mosaic                  Mosaik-Bilder verwerfen
ROBOFLOW: dict[str, dict] = {
    # recycling-computer-vision/recycling-2.0 v1
    "recycling2": {"map": {0: "Aludose", 1: "Karton", 2: "Glasflasche", 3: "PET-Flasche"}},
    # riumin/paper-garbage v6
    "paper-garbage": {"map": {0: "Papier"}, "max_boxes": 6},
    # polygence-project/trashnet v20
    "trashnet-boxes": {
        "map": {0: "Karton", 1: "clip", 2: "clip", 3: "Papier", 4: "clip"},
        "clip_allowed": {1: {"Glasflasche"}, 2: {"Aludose"}, 4: {"PET-Flasche", "Restkunststoff"}},
        "single_color": True,
    },
    # school-gchcr/tetra-pak v2
    "tetra-pak": {"map": {0: "Karton"}},
    # class-vfhcj/yolo-paper v1
    "yolo-paper": {"map": {0: "Karton", 1: "Papier", 2: "Karton"}},
    # bote/plastic-bottles-9gobq v1
    "plastic-bottles": {"map": {3: "PET-Flasche"}, "max_boxes": 6},
    # technological-institute-of-the-philippines/tetra-paks-i0o9s v2
    "tetra-paks": {"map": {0: "Karton"}},
    # yolov5-6agzx/paper-umpe2 v3
    "paper-umpe2": {"map": {0: "Papier"}},
    # gdp-27/soft-plastic v2
    "soft-plastic": {"map": {0: "Restkunststoff"}, "max_boxes": 8},
    # zerowastetest/plastic-bag-g03mw v1
    "plastic-bag-zw": {"map": {0: "Restkunststoff"}},
    # ecosift2/plasticwrapper v1
    "plasticwrapper-ecosift": {"map": {0: "PET-Flasche", 1: "Restkunststoff"}, "max_boxes": 6, "max_originals": 400},
    # dataset-t7hz7/plastic-bags-0qzjp v3
    "plastic-bags-t7": {"map": {0: "Restkunststoff"}, "max_boxes": 4},
    # solid-waste-gakhi/plastic-bag-vnwci v1
    "plastic-bag-sw": {"map": {0: "Restkunststoff"}, "max_boxes": 4},
    # theproject-iufne/plastic-wrapper-efmw4 v1
    "plastic-wrapper-tp": {"map": {0: "Restkunststoff", 1: "Restkunststoff"}, "max_boxes": 6},
    # test-qod9h/plastic-cups-cohg8 v1
    "plastic-cups-qod": {"map": {0: "Restkunststoff", 1: "Restkunststoff", 2: "Restkunststoff"}},
    # cat-ml/plastic_cup v3
    "plastic-cup-cat": {"map": {0: "Restkunststoff"}},
    # serge-de-guzman-and-christian-gomez/paper-recyclability-detection v7
    "paper-recyc": {
        "map": {0: "clip", 1: "clip"},
        "clip_allowed": {0: {"Papier", "Karton"}, 1: {"Papier", "Karton"}},
        "max_boxes": 6,
        "max_originals": 3000,
    },
    # pennapps-2025-trash/cans-and-bottles-v1 v2
    "pennapps": {"map": {0: "Aludose", 1: "Glasflasche", 2: "Restkunststoff", 3: "PET-Flasche", 5: "PET-Flasche"}},
    # roboflow-universe-projects/beverage-containers-3atxb v1; Tassen, Glaeser, Sportflaschen bleiben ohne Box
    "beverage": {
        "map": {0: "clip", 1: "clip", 2: "clip", 3: None, 4: None, 5: None, 6: None, 7: None, 8: "clip"},
        "clip_allowed": {0: {"Glasflasche"}, 1: {"PET-Flasche"}, 2: {"Restkunststoff"}, 8: {"Aludose"}},
        "keep_empty": True,
        "max_boxes": 8,
    },
    # can-jniv8/glass-bottle-rxvbe v12
    "glass-bottle": {"map": {0: "Glasflasche"}, "max_boxes": 6},
    # howest-research-project/sodacandetection v1
    "sodacan-howest": {"map": {0: "Aludose", 1: "Aludose", 2: "Aludose"}, "max_boxes": 6},
    # can-jniv8/drink-can v14 (Boxen teils verschoben)
    "drinkcan": {"map": {0: "Aludose"}, "max_boxes": 6, "require_match": True},
    # mosamir/trash-s8fg7-kakf3 v2
    "trash-mosamir": {
        "map": {2: "clip", 3: "clip", 5: "clip", 6: "clip", 7: "clip"},
        "clip_allowed": {2: {"Aludose"}, 3: {"Aludose"}, 5: {"Glasflasche"}, 6: {"Papier", "Karton"}, 7: {"PET-Flasche", "Restkunststoff"}},
        "max_boxes": 6,
    },
    # francesco-dorati-64pod/smart-waste-classifier v1
    "smartwaste": {
        "map": {0: "clip", 1: "clip", 2: "clip", 4: "clip", 5: "clip"},
        "clip_allowed": {0: {"Aludose"}, 1: {"Karton", "Papier"}, 2: {"Glasflasche"}, 4: {"Papier", "Karton"}, 5: {"PET-Flasche", "Restkunststoff"}},
    },
    # stem-mzpyn/milk-carton-eibb1 v1
    "milkcarton": {"map": {0: "Karton", 1: "clip"}, "clip_allowed": {1: {"Karton"}}, "max_boxes": 6},
    # cv-wonder/food-waste-detection-yolo v1
    "foodwaste-cv": {
        "names": {n: "Kompost" for n in ["Apple", "Apple-core", "Apple-peel", "Bone", "Bone-fish", "Bread", "Egg-shell", "Egg-steam",
                                         "Egg-yolk", "Fish", "Meat", "Mussel", "Mussel-shell", "Noodle", "Orange", "Orange-peel", "Pear",
                                         "Pear-core", "Pear-peel", "Potato", "Rice", "Tomato", "Vegetable"]},
        "max_boxes": 8, "min_box_frac": 0.06, "max_originals": 3000,
    },
    # povsmodel2-axxde/ai-for-waste-sorting-model2 v6; Batterien, Stifte, Kleider bleiben ohne Box
    "wastesort-povs": {
        "names": {"apple": "Kompost", "banana-peel": "Kompost", "orange-peel": "Kompost", "cardboard": "Karton", "paper": "Papier",
                  "can": "Aludose", "dented-can": "Aludose", "glass-bottle": "Glasflasche", "plastic-bottle": "PET-Flasche",
                  "plastic-cup": "Restkunststoff", "plastic-bags": "Restkunststoff", "snack-package": "Restkunststoff", "straw": "Restkunststoff",
                  "cylindrical-battery": None, "prismatic-battery": None, "flat-battery": None, "car-battery": None,
                  "pen": None, "marker": None, "boots": None, "tshirt": None},
        "keep_empty": True, "max_boxes": 8,
    },
    # ta-dz8qd/5th-version v1
    "fifth-organic": {"names": {"vegetable-waste": "Kompost", "fruit-waste": "Kompost", "rotten-foods": "Kompost", "bunched-foods": "Kompost"},
                      "max_boxes": 8, "max_originals": 2500},
    # organic-and-inorganic-waste-detection/organic-inorganic-detection v3 (nur die Kompost-Klassen)
    "orgainorg": {
        "names": {"Fruit Waste -Organic-": "Kompost", "Dry Leave -Organic-": "Kompost", "Battery -B3-": None, "Bugs Spray -B3-": None},
        "keep_empty": True, "max_boxes": 8,
    },
    # elex-zone-coxyn/food-waste-ucl6w v1
    "fruit-elex": {"names": {"Banana": "Kompost", "Apple": "Kompost", "Woodapple": "Kompost"}, "max_boxes": 8, "max_originals": 400},
    # z-yze9r/waste-s0go2 v6
    "peels-z": {"names": {"bananapeel": "Kompost", "potato-peel": "Kompost", "egg shell": "Kompost"}, "max_boxes": 8},
    # realwaste/plastic-recyclable-detection-sur8a v1; Getraenkekartons (UHT-Box) nicht gemappt
    "realwaste-plastic": {
        "names": {"Multi-layer Plastic": "Restkunststoff", "Single-Use-Plastic": "Restkunststoff", "Single-layer Plastic": "Restkunststoff",
                  "HDPE Plastic": "Restkunststoff", "Squeeze-Tube": "Restkunststoff", "PET Bottle": "PET-Flasche"},
        "max_boxes": 6, "max_originals": 5000,
    },
    # midterms-asgbn/foodjunks v1
    "foodjunks": {
        "names": {"Chips": "Restkunststoff", "Candy": "clip", "Carbonated_Drinks": "clip"},
        "clip_names": {"Candy": {"Restkunststoff"}, "Carbonated_Drinks": {"PET-Flasche", "Aludose", "Glasflasche"}},
        "max_boxes": 6,
    },
    # h-52vpl/chips-a7g5m v2
    "chips-h": {"names": {"chips": "Restkunststoff"}, "max_boxes": 6},
    # yolov5-6agzx/waste-segregation-rbick v7
    "wastesegr": {
        "names": {"tissue": "Restkunststoff", "styrofoam": "Restkunststoff", "napkin": "Restkunststoff", "diaper": "Restkunststoff",
                  "junk food wrapper": "Restkunststoff", "plastic cup": "Restkunststoff", "cup": "Restkunststoff", "straw": "Restkunststoff",
                  "can": "Aludose", "glass bottle": "Glasflasche", "plastic bottle": "PET-Flasche", "CARDBOARD": "Karton", "crumpled paper": "Papier"},
        "max_boxes": 8,
    },
    # public-hqmel/coffee-cup-detection v1
    "coffeecup-pub": {"names": {"paper-cup": "Restkunststoff"}, "max_boxes": 6, "max_originals": 600},
    # kitchen-waste-segregation/waste-detection-2.0 v1
    "kitchenwaste2": {
        "names": {"banana": "Kompost", "chilli": "Kompost", "lettuce": "Kompost", "sweetpotato": "Kompost", "teabag": "Kompost",
                  "drinkcan": "Aludose", "drinkpack": "Karton", "tissueroll": "Karton", "plasticbag": "Restkunststoff",
                  "plasticcontainer": "Restkunststoff", "plasticbottle": "clip", "paperbag": "clip"},
        "clip_names": {"plasticbottle": {"PET-Flasche", "Restkunststoff"}, "paperbag": {"Papier", "Restkunststoff"}},
        "max_boxes": 6, "variants": 3,
    },
    # gustas/banana-peel-c1fyr v4
    "bananapeel-g": {"names": {"banana - v1 2023-02-21 10-25pm": "Kompost"}, "max_boxes": 6},
    # het-daftary-pzfns/organicwastemostly2 v1
    "organic-het": {"names": {"organic": "Kompost"}, "max_boxes": 6},
    # its-my-own/garb-mu8nq v1
    "garb": {"names": {"banana_peel": "Kompost", "egg_shell": "Kompost", "neem_leave": "Kompost", "water_bottle": "PET-Flasche",
                       "mountain_dew": "Aludose"}, "max_boxes": 6},
    # iskandar-1zq7e/holding-trash-object-detection v1; Elektronik bleibt ohne Box
    "holdtrash": {
        "names": {"plastic": "clip", "paper": "clip", "metal": "clip", "Electronic": None},
        "clip_names": {"plastic": {"PET-Flasche", "Restkunststoff"}, "paper": {"Papier", "Karton", "Restkunststoff"}, "metal": {"Aludose"}},
        "keep_empty": True, "max_boxes": 6, "no_mosaic": True,
    },
}

# Paare (Label, CLIP-Urteil), die nicht als Widerspruch gelten: Getraenkekartons sehen fuer CLIP oft wie Papier aus,
# Taschentuecher wie Papier usw.
COMPATIBLE = {("Karton", "Papier"), ("Papier", "Karton"), ("PET-Flasche", "Restkunststoff"), ("Restkunststoff", "Papier")}


def resolve_names(cfg: dict, root: Path) -> dict:
    """Mapping ueber Klassennamen in Mapping ueber Klassen-IDs der Quelle umwandeln."""
    cfg = dict(cfg)
    if "names" in cfg:
        src_names = yaml.safe_load((root / "data.yaml").read_text())["names"]
        src_names = dict(enumerate(src_names)) if isinstance(src_names, list) else {int(k): v for k, v in src_names.items()}
        cfg["map"] = {i: cfg["names"][n] for i, n in src_names.items() if n in cfg["names"]}
        cfg["clip_allowed"] = {i: cfg["clip_names"][n] for i, n in src_names.items() if n in cfg.get("clip_names", {})}
    return cfg


def pick_variants(cfg: dict, variants: list[Path]) -> list[tuple[Path, object, list[list[str]]]]:
    chosen = []
    for p in sorted(variants, key=lambda p: ("train" in p.parts, p.name)):  # nicht augmentierte valid/test-Bilder zuerst
        image = cv2.imread(str(p))
        if image is None:
            continue
        label_path = p.parent.parent / "labels" / f"{p.stem}.txt"
        rows = [line.split() for line in label_path.read_text().splitlines() if line.split()] if label_path.is_file() else []
        if cfg.get("no_mosaic") and is_mosaic(image):
            continue
        if cfg.get("single_color"):
            sat = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1].mean()
            if len(rows) != 1 or sat < 20:
                continue
        chosen.append((p, image, rows))
        if len(chosen) >= cfg.get("variants", 1):
            break
    return chosen


def add_roboflow(name: str, root: Path, out_dir: Path, class_ids: dict[str, int], rng: random.Random,
                 stats: collections.Counter, review: dict, min_prob: float = 0.6) -> dict[str, int]:
    cfg = resolve_names(ROBOFLOW[name], root)
    prefix = "rf2_" + re.sub(r"[^a-z0-9]", "", name)
    remove_prefix(out_dir, prefix)
    images = [p for s in ("train", "valid", "test") for p in (root / s / "images").glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    groups: dict[str, list[Path]] = collections.defaultdict(list)
    for p in images:
        groups[p.name.split(".rf.")[0]].append(p)
    keys = sorted(groups)
    if "max_originals" in cfg:
        rng.shuffle(keys)
        keys = sorted(keys[: cfg["max_originals"]])
    split_of = split_by_key(keys, rng)
    added = dict.fromkeys(SPLITS, 0)

    for key in keys:
        chosen = pick_variants(cfg, groups[key])
        if not chosen:
            stats[f"{name}: keine brauchbare Variante"] += 1
            continue
        for vi, (path, image, rows) in enumerate(chosen):
            h, w = image.shape[:2]
            if not rows or len(rows) > cfg.get("max_boxes", 99):
                stats[f"{name}: leer/zu viele Boxen"] += 1
                continue
            if any(int(float(r[0])) not in cfg["map"] for r in rows):
                stats[f"{name}: fremde Klasse"] += 1
                continue
            boxes = [(int(float(r[0])), yolo_to_xyxy(r[1:], w, h)) for r in rows]
            boxes = [(c, b) for c, b in boxes if cfg["map"][c] is not None and b[2] - b[0] > 4 and b[3] - b[1] > 4]
            if cfg.get("min_box_frac") and any(min((b[2] - b[0]) / w, (b[3] - b[1]) / h) < cfg["min_box_frac"] for _, b in boxes):
                stats[f"{name}: Objekte zu klein"] += 1
                continue
            if not boxes and not cfg.get("keep_empty"):
                continue

            crops = [crop(image, b) for _, b in boxes]
            verdicts = scene_clip(crops) if crops else []
            lines, ok = [], True
            for (c, b), cr, (best, prob, _) in zip(boxes, crops, verdicts):
                target = cfg["map"][c]
                if target == "clip":
                    if best not in cfg["clip_allowed"][c] or prob < min_prob:
                        ok = False
                        stats[f"{name}: CLIP unsicher/andere Klasse"] += 1
                        break
                    target = best
                elif best is not None and best != target and prob >= min_prob and (target, best) not in COMPATIBLE:
                    ok = False
                    stats[f"{name}: CLIP widerspricht ({target}->{best})"] += 1
                    break
                lines.append(xyxy_to_line(class_ids[target], b, w, h))
                tiles = review.setdefault(f"{name}_{target}", [])
                if len(tiles) < 100 and cr.size:
                    tiles.append(tile(cr))
            if not ok:
                continue
            if cfg.get("require_match"):
                preds = predict(image, 0.05)
                if not all(any(iou(p[2], b) >= 0.5 for p in preds) for _, b in boxes):
                    stats[f"{name}: Box nicht bestaetigt"] += 1
                    continue
            if unlabeled_object(image, [b for _, b in boxes]):
                stats[f"{name}: ungelabeltes Objekt"] += 1
                continue
            split = split_of[key]
            out_name = f"{prefix}_{re.sub(r'[^A-Za-z0-9_-]', '_', key)[:80]}" + (f"_v{vi}" if vi else "")
            if save_sample(path, lines, out_name, split, out_dir):
                added[split] += 1
    return added


# --- LVIS -----------------------------------------------------------------------------------------------------
# Kategorien mit eindeutiger Zielklasse
LVIS_DIRECT = {83: "Glasflasche", 1188: "Glasflasche", 84: "Aludose", 220: "Karton", 658: "Papier", 719: "Papier",
               424: "Papier", 129: "Papier", 1024: "Restkunststoff"}
# Mehrdeutige Kategorien (bottle, can, box, bag, cup, packet, napkin ...): CLIP entscheidet Klasse oder Hintergrund
LVIS_CLIP = {133, 1162, 192, 832, 143, 898, 344, 742, 841, 1200, 377, 713, 757, 1093, 204}


def select_lvis(root: Path, min_side: int = 32, max_boxes: int = 8) -> list[dict]:
    relevant = set(LVIS_DIRECT) | LVIS_CLIP
    selected = []
    for src in ("train", "val"):
        data = json.loads((root / f"lvis_v1_{src}.json").read_text())
        anns = collections.defaultdict(list)
        for a in data["annotations"]:
            if a["category_id"] in relevant:
                anns[a["image_id"]].append(a)
        for img in data["images"]:
            a_list = anns.get(img["id"])
            if not a_list or len(a_list) > max_boxes:
                continue
            if relevant & set(img.get("not_exhaustive_category_ids", [])):
                continue
            if any(min(a["bbox"][2], a["bbox"][3]) < min_side for a in a_list):
                continue
            selected.append({"src": src, "id": img["id"], "url": img["coco_url"], "w": img["width"], "h": img["height"],
                             "anns": [(a["category_id"], a["bbox"]) for a in a_list]})
    return selected


def add_lvis(root: Path, out_dir: Path, class_ids: dict[str, int], rng: random.Random,
             stats: collections.Counter, review: dict, min_prob: float = 0.8) -> dict[str, int]:
    remove_prefix(out_dir, "lvis")
    items = select_lvis(root)
    print(f"  LVIS-Kandidaten: {len(items)}", flush=True)
    download_images(items, root / "images")
    added = dict.fromkeys(SPLITS, 0)
    for n, item in enumerate(items):
        if n % 500 == 0:
            print(f"  LVIS {n}/{len(items)} {dict(added)}", flush=True)
        path = root / "images" / Path(item["url"]).name
        image = cv2.imread(str(path))
        if image is None:
            stats["lvis: Download fehlt"] += 1
            continue
        h, w = image.shape[:2]
        boxes = [(c, (x, y, x + bw, y + bh)) for c, (x, y, bw, bh) in item["anns"]]
        need_clip = [(c, b) for c, b in boxes if c in LVIS_CLIP]
        verdicts = iter(scene_clip([crop(image, b) for _, b in need_clip]) if need_clip else [])
        lines, labeled, ok = [], [], True
        for c, b in boxes:
            if c in LVIS_DIRECT:
                target = LVIS_DIRECT[c]
            else:
                best, prob, _ = next(verdicts)
                if prob < min_prob:
                    ok = False
                    stats["lvis: CLIP unsicher"] += 1
                    break
                if best is None:
                    continue  # kein Projektobjekt (Tasse, Stoffserviette ...) -> Hintergrund
                target = best
                tiles = review.setdefault(f"lvis_{target}", [])
                if len(tiles) < 100:
                    tiles.append(tile(crop(image, b)))
            lines.append(xyxy_to_line(class_ids[target], b, w, h))
            labeled.append(b)
        if not ok:
            continue
        if not lines:
            stats["lvis: nur Hintergrund-Objekte"] += 1
            continue
        if unlabeled_object(image, labeled):
            stats["lvis: ungelabeltes Objekt"] += 1
            continue
        if item["src"] == "train":
            split = "val" if rng.random() < 0.1 else "train"
        else:
            split = "val" if rng.random() < 0.5 else "test"
        if save_sample(path, lines, f"lvis_{item['id']}", split, out_dir):
            added[split] += 1
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--data-yaml", type=Path, default=Path("data.yaml"))
    parser.add_argument("--sources", nargs="+", choices=["lvis", *ROBOFLOW], default=[*ROBOFLOW, "lvis"])
    parser.add_argument("--checker", type=Path, default=DEFAULT_WEIGHTS, help="Pruefmodell fuer ungelabelte Objekte")
    parser.add_argument("--review-dir", type=Path, default=Path("data/review/roboflow"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    use_checker(args.checker)
    class_ids = load_class_ids(args.data_yaml)
    rng = random.Random(args.seed)
    stats: collections.Counter = collections.Counter()
    review: dict[str, list] = {}
    for source in args.sources:
        if source == "lvis":
            added = add_lvis(Path("data/raw/lvis"), args.out_dir, class_ids, rng, stats, review)
        else:
            added = add_roboflow(source, Path("data/raw/roboflow") / source, args.out_dir, class_ids, rng, stats, review)
        print(f"{source}: {added}", flush=True)
        print("  verworfen bisher:", dict(stats), flush=True)
    write_review(review, args.review_dir)


if __name__ == "__main__":
    main()
