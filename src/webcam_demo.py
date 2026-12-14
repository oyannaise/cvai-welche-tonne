"""Live-Abfallerkennung mit einer Webcam.

Gegen "Flackern" (Objekt nur ab und zu erkannt) werden Objekte ueber mehrere Bilder verfolgt (ByteTrack):
  - Kandidaten ab --track-conf (tief) werden verfolgt; angezeigt wird ein Objekt erst, wenn es mindestens einmal
    --conf erreicht hat und in >= --min-hits der letzten --window Bilder gefunden wurde.
  - Verschwindet es kurz, bleibt die Box noch --hold Bilder stehen.
  - Die Klasse ist der Mehrheitsentscheid (nach Konfidenz gewichtet) ueber die letzten Bilder.

Angezeigt wird die Sammelstelle (Tonne), in die das Objekt gehoert (Schweizer System), nicht die Objektklasse.

Tasten: q/Esc beenden, r Rohmodus (ohne Glaettung) ein/aus, o Objektklasse zusaetzlich anzeigen.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
from ultralytics import YOLO

# Objektklasse des Modells -> (Sammelstelle, Farbe BGR). cv2.putText kann keine Umlaute.
BINS = {
    "PET-Flasche": ("PET-Sammlung", (255, 120, 0)),
    "Aludose": ("Alu-Sammlung", (200, 200, 200)),
    "Glasflasche": ("Glas-Sammlung", (0, 160, 0)),
    "Karton": ("Karton-Sammlung", (40, 90, 160)),
    "Papier": ("Altpapier", (255, 255, 255)),
    "Restkunststoff": ("Kehricht (Abfallsack)", (60, 60, 60)),
    "Kompost": ("Gruengut / Kompost", (0, 200, 120)),
}
UNKNOWN_BIN = ("Kehricht (Abfallsack)", (60, 60, 60))


def bin_of(name: str) -> tuple[str, tuple[int, int, int]]:
    return BINS.get(name, UNKNOWN_BIN)


class Track:
    def __init__(self, window: int) -> None:
        self.seen: deque[bool] = deque(maxlen=window)
        self.votes: deque[tuple[int, float]] = deque(maxlen=window)
        self.box = None
        self.confirmed = False
        self.missing = 0
        self.last_conf = 0.0

    def update(self, box, cls: int, conf: float, conf_show: float) -> None:
        self.seen.append(True)
        self.votes.append((cls, conf))
        self.box, self.missing, self.last_conf = box, 0, conf
        self.confirmed |= conf >= conf_show

    def miss(self) -> None:
        self.seen.append(False)
        self.missing += 1

    def label(self) -> int:
        score: dict[int, float] = defaultdict(float)
        for cls, conf in self.votes:
            score[cls] += conf
        return max(score, key=score.get)


def draw(image, box, text: str, color) -> None:
    x0, y0, x1, y1 = map(int, box)
    cv2.rectangle(image, (x0, y0), (x1, y1), color, 3)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(image, (x0, max(0, y0 - th - 10)), (x0 + tw + 8, y0), color, -1)
    dark = sum(color) < 300
    cv2.putText(image, text, (x0 + 4, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255) if dark else (0, 0, 0), 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", type=Path, default=Path("runs/recycling/yolo11m-v18/weights/best.pt"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.35, help="Objekt wird angezeigt, sobald es diese Konfidenz einmal erreicht")
    parser.add_argument("--track-conf", type=float, default=0.15, help="Danach wird es bis zu dieser Konfidenz weiterverfolgt")
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--min-hits", type=int, default=3)
    parser.add_argument("--hold", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    if not args.weights.is_file():
        raise SystemExit(f"Gewichte nicht gefunden: {args.weights}")

    model = YOLO(str(args.weights))
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"Kamera {args.camera} konnte nicht geoeffnet werden.")

    tracks: dict[int, Track] = {}
    raw = False
    show_object = False
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Kein Kamerabild erhalten; Demo wird beendet.")
                break

            if raw:
                result = model.predict(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
                shown = [(b, int(c), float(p)) for b, c, p in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist())]
            else:
                result = model.track(frame, persist=True, conf=args.track_conf, imgsz=args.imgsz, tracker="bytetrack.yaml", verbose=False)[0]
                current = set()
                if result.boxes.id is not None:
                    for box, cls, conf, tid in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.id.int().tolist()):
                        tracks.setdefault(tid, Track(args.window)).update(box, int(cls), float(conf), args.conf)
                        current.add(tid)
                for tid in list(tracks):
                    if tid not in current:
                        tracks[tid].miss()
                        if tracks[tid].missing > args.hold:
                            del tracks[tid]
                shown = [(t.box, t.label(), t.last_conf) for t in tracks.values() if t.confirmed and sum(t.seen) >= args.min_hits]

            annotated = frame.copy()
            for box, cls, conf in shown:
                bin_name, color = bin_of(model.names[cls])
                text = f"{bin_name} ({model.names[cls]}) {conf:.2f}" if show_object else f"{bin_name} {conf:.2f}"
                draw(annotated, box, text, color)
            counts = Counter(bin_of(model.names[cls])[0] for _, cls, _ in shown)
            summary = "  ".join(f"{name}: {n}" for name, n in sorted(counts.items())) or "Keine Objekte erkannt"
            mode = "ROH" if raw else "geglaettet"
            cv2.putText(annotated, f"[{mode}] {summary}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(annotated, f"[{mode}] {summary}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("CVAI Recycling-Detektor | q/Esc beenden, r Rohmodus, o Objektklasse", annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                raw = not raw
                tracks.clear()
            if key == ord("o"):
                show_object = not show_object
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
