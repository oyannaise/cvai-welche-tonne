"""Gemeinsame Hilfsfunktionen fuer die Import-Skripte: YOLO-Labels, Splits, Pruefmodell, CLIP, Kontaktboegen."""

from __future__ import annotations

import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

SPLITS = ("train", "val", "test")
DEFAULT_WEIGHTS = Path("runs/recycling/yolo11m-v18/weights/best.pt")

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in Pixeln


# --- Labels und Dateien ---------------------------------------------------------------------------------------
def load_class_ids(data_yaml: Path) -> dict[str, int]:
    with data_yaml.open(encoding="utf-8") as f:
        return {name: int(cid) for cid, name in yaml.safe_load(f)["names"].items()}


def yolo_line(cid: int, cx: float, cy: float, w: float, h: float) -> str:
    def clamp(v: float) -> float:
        return min(max(v, 0.0), 1.0)

    return f"{cid} {clamp(cx):.6f} {clamp(cy):.6f} {clamp(w):.6f} {clamp(h):.6f}"


def xyxy_to_line(cid: int, box: Box, w: int, h: int) -> str:
    x0, y0, x1, y1 = box
    return yolo_line(cid, (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)


def yolo_to_xyxy(fields: list[str], w: int, h: int) -> Box:
    """Box (4 Werte) oder Polygon (x,y-Paare) im YOLO-Format -> Pixel-Box."""
    coords = [float(v) for v in fields]
    if len(coords) == 4:
        cx, cy, bw, bh = coords
        return ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
    xs, ys = coords[0::2], coords[1::2]
    return (min(xs) * w, min(ys) * h, max(xs) * w, max(ys) * h)


def remap_yolo_file(label_path: Path, mapping: dict[int, str | None], class_ids: dict[str, int]) -> list[str] | None:
    """Klassen einer YOLO-Labeldatei umschluesseln.

    mapping[src] = Zielklasse, oder None = Box weglassen. Kommt eine Quellklasse vor, die nicht in mapping steht,
    wird None zurueckgegeben und das Bild sollte verworfen werden (sonst wuerde das Objekt als Hintergrund gelernt).
    """
    lines = []
    for raw in label_path.read_text().splitlines():
        fields = raw.split()
        if not fields:
            continue
        src = int(float(fields[0]))
        if src not in mapping:
            return None
        target = mapping[src]
        n_coords = len(fields) - 1
        if target is None or not (n_coords == 4 or n_coords >= 6):
            continue
        x0, y0, x1, y1 = yolo_to_xyxy(fields[1:], 1, 1)
        if x1 <= x0 or y1 <= y0:
            continue
        lines.append(yolo_line(class_ids[target], (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
    return lines


def save_sample(image_path: Path, lines: list[str], name: str, split: str, out_dir: Path, max_side: int = 1024) -> bool:
    """Bild (auf max_side verkleinert) und Labels nach out_dir/{images,labels}/split/ schreiben."""
    image = cv2.imread(str(image_path))
    if image is None:
        return False
    h, w = image.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "images" / split / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out_dir / "labels" / split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return True


def remove_prefix(out_dir: Path, prefix: str) -> None:
    """Fruehere Importe einer Quelle loeschen, damit ein neuer Lauf keine Duplikate ueber Splits hinweg erzeugt."""
    for old in out_dir.glob(f"*/*/{prefix}_*"):
        old.unlink()


def dedup_variants(image_paths: list[Path], key) -> dict[str, Path]:
    """Augmentierte Kopien (z.B. Roboflow ".rf.<hash>") auf ein Bild pro Original reduzieren."""
    chosen: dict[str, Path] = {}
    for path in sorted(image_paths):
        chosen.setdefault(key(path.name), path)
    return chosen


def split_by_key(keys: list[str], rng: random.Random) -> dict[str, str]:
    """80/10/10-Split pro Originalbild."""
    keys = sorted(keys)
    rng.shuffle(keys)
    n_train, n_val = int(len(keys) * 0.8), int(len(keys) * 0.1)
    return {k: "train" if i < n_train else "val" if i < n_train + n_val else "test" for i, k in enumerate(keys)}


def download_images(items: list[dict], folder: Path, workers: int = 16) -> None:
    """items: Dicts mit "url"; Dateiname = letzter Teil der URL. Vorhandene Dateien werden uebersprungen."""
    import requests

    folder.mkdir(parents=True, exist_ok=True)

    def fetch(item: dict) -> None:
        dst = folder / Path(item["url"]).name
        if dst.is_file() and dst.stat().st_size > 0:
            return
        for _ in range(3):
            try:
                r = requests.get(item["url"], timeout=60)
                if r.ok:
                    dst.write_bytes(r.content)
                    return
            except requests.RequestException:
                pass

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(fetch, items))


# --- Bildgeometrie --------------------------------------------------------------------------------------------
def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def crop(image: np.ndarray, box: Box, pad: float = 0.1) -> np.ndarray:
    h, w = image.shape[:2]
    x0, y0, x1, y1 = box
    p = max(x1 - x0, y1 - y0) * pad + 4
    return image[int(max(0, y0 - p)) : int(min(h, y1 + p)), int(max(0, x0 - p)) : int(min(w, x1 + p))]


def is_mosaic(image: np.ndarray) -> bool:
    """Erkennt Roboflow-Mosaike (4 Bilder zusammengesetzt) an einer durchgehenden harten Kante."""
    g = cv2.cvtColor(cv2.resize(image, (320, 320)), cv2.COLOR_BGR2GRAY).astype(np.int16)
    for d in (np.abs(np.diff(g, axis=1)), np.abs(np.diff(g, axis=0)).T):
        frac = (d > 12).mean(axis=0)[20:-20]
        if frac.max() > 0.6 and frac.max() > 4 * np.median(frac) + 0.2:
            return True
    return False


# --- Pruefmodell ----------------------------------------------------------------------------------------------
_checker = None


def use_checker(weights: Path | str) -> None:
    """YOLO-Modell, mit dem fehlende Labels und Fehlalarme gesucht werden."""
    global _checker
    from ultralytics import YOLO

    _checker = YOLO(str(weights))


def predict(image: np.ndarray, conf: float) -> list[tuple[int, float, Box]]:
    if _checker is None:
        use_checker(DEFAULT_WEIGHTS)
    result = _checker.predict(image, conf=conf, imgsz=640, verbose=False)[0]
    return [(int(c), float(p), tuple(map(float, xyxy))) for c, p, xyxy in zip(result.boxes.cls, result.boxes.conf, result.boxes.xyxy)]


def unlabeled_object(image: np.ndarray, boxes: list[Box], conf: float = 0.5) -> bool:
    """True, wenn das Pruefmodell sicher ein Objekt findet, das keine der gelabelten Boxen ueberlappt."""
    return any(all(iou(p[2], b) < 0.2 for b in boxes) for p in predict(image, conf))


# --- CLIP -----------------------------------------------------------------------------------------------------
class ClipClassifier:
    """Zero-shot-Klassifikation von Bildausschnitten mit OpenCLIP ViT-L-14.

    prompts: Klasse -> Beschreibungen. Die Wahrscheinlichkeiten aller Beschreibungen einer Klasse werden summiert.
    Die Klasse None steht fuer "kein Projektobjekt".
    """

    def __init__(self, prompts: dict[str | None, list[str]], template: str = "a photo of {}") -> None:
        self.prompts = prompts
        self.template = template
        self._model = None

    def _load(self) -> None:
        import open_clip
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        model, _, self.preprocess = open_clip.create_model_and_transforms("ViT-L-14-quickgelu", pretrained="openai", device=self.device)
        tokenizer = open_clip.get_tokenizer("ViT-L-14")
        self.labels, texts = [], []
        for label, descriptions in self.prompts.items():
            self.labels += [label] * len(descriptions)
            texts += [self.template.format(d) for d in descriptions]
        with torch.no_grad():
            text = model.encode_text(tokenizer(texts).to(self.device))
            self.text = text / text.norm(dim=-1, keepdim=True)
        self._model = model.eval()

    def __call__(self, crops: list[np.ndarray], batch_size: int = 64) -> list[tuple[str | None, float, dict]]:
        """Je Ausschnitt: (beste Klasse, ihre Wahrscheinlichkeit, alle Klassen-Wahrscheinlichkeiten)."""
        import torch
        from PIL import Image

        if self._model is None:
            self._load()
        results = []
        for i in range(0, len(crops), batch_size):
            batch = torch.stack(
                [self.preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))) for c in crops[i : i + batch_size]]
            ).to(self.device)
            with torch.no_grad():
                img = self._model.encode_image(batch)
                img = img / img.norm(dim=-1, keepdim=True)
                probs = (100 * img @ self.text.T).softmax(dim=-1).cpu()
            for row in probs:
                per_label: dict[str | None, float] = {}
                for label, p in zip(self.labels, row.tolist()):
                    per_label[label] = per_label.get(label, 0.0) + p
                best = max(per_label, key=per_label.get)
                results.append((best, per_label[best], per_label))
        return results


# Prompts fuer Szenenfotos. Klasse 4 ("Restkunststoff") umfasst alles, was in den Kehricht gehoert.
SCENE_PROMPTS: dict[str | None, list[str]] = {
    "PET-Flasche": ["a clear plastic water bottle", "a plastic PET soda bottle", "a plastic drink bottle", "a crushed plastic bottle"],
    "Aludose": ["an aluminium beverage can", "a soda can", "a beer can", "a crushed drink can"],
    "Glasflasche": ["a glass bottle", "a glass beer bottle", "a glass wine bottle", "a green glass bottle"],
    "Karton": ["a cardboard box", "a milk carton", "a juice carton", "a tetra pak drink carton", "a cardboard packaging box"],
    "Restkunststoff": [
        "a plastic bag", "a plastic wrapper", "a disposable plastic cup", "a plastic food container", "a plastic snack packet",
        "a plastic lid", "a plastic straw", "a used tissue", "a crumpled paper napkin", "a used paper towel",
        "a disposable paper coffee cup", "a styrofoam cup", "a styrofoam food container", "a sanitary pad", "a diaper",
    ],
    "Papier": ["a sheet of paper", "a crumpled piece of paper", "a newspaper", "a paper flyer", "a magazine", "a paper envelope"],
    "Kompost": [
        "a banana peel", "an apple core", "an orange peel", "fruit peels", "vegetable scraps", "food scraps", "leftover food",
        "a piece of fruit", "an apple", "a banana", "an orange", "a vegetable", "a rotten fruit", "eggshells",
        "a slice of bread", "a used tea bag", "coffee grounds", "dry leaves", "potato peels",
    ],
    None: [
        "a ceramic mug", "a coffee cup", "a cloth napkin", "a glass jar", "a drinking glass", "a metal food tin",
        "a handbag", "a thermos flask", "a reusable sports bottle", "a wooden box", "a metal box", "a suitcase",
        "a book", "a phone", "a toy", "a paper bag", "a spray bottle", "a person", "a shampoo bottle",
    ],
}
scene_clip = ClipClassifier(SCENE_PROMPTS)


# --- Kontaktboegen zur Sichtkontrolle -------------------------------------------------------------------------
def tile(image: np.ndarray, text: str = "", size: int = 128) -> np.ndarray:
    t = cv2.resize(image, (size, size)) if image.size else np.zeros((size, size, 3), np.uint8)
    if text:
        cv2.putText(t, text, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
        cv2.putText(t, text, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return t


def contact_sheet(tiles: list[np.ndarray], path: Path, cols: int = 10, limit: int = 100) -> None:
    if not tiles:
        return
    tiles = tiles[:limit]
    tiles = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]))


def write_review(review: dict[str, list[np.ndarray]], folder: Path) -> None:
    """Ein Kontaktbogen je Eintrag (z.B. Quelle_Klasse)."""
    for name, tiles in review.items():
        contact_sheet(tiles, folder / f"{name}.jpg")
