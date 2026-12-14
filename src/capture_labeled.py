"""Eigene Webcam-Bilder aufnehmen und direkt mit Boxen labeln.

LIVE-Ansicht:
  Leertaste  Bild einfrieren und labeln
  b          Bild OHNE Abfall als Hintergrund speichern (leere Labeldatei)
  q          beenden

LABEL-Ansicht (Bild eingefroren):
  Maus       Box um ein Objekt ziehen (gelb = noch ohne Klasse)
  1-7        Klasse fuer die gelbe Box (Reihenfolge wie in data.yaml)
  z          letzte Box loeschen
  Enter / s  speichern und zurueck zur Live-Ansicht
  Esc / c    verwerfen und zurueck zur Live-Ansicht

Gespeichert wird in data/raw/own_labeled/{images,labels}/. Uebernahme in den Datensatz:
  python src/prepare_base_sources.py --sources own
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2
import yaml

WINDOW = "Eigene Bilder labeln"
COLORS = [(255, 120, 0), (200, 200, 200), (0, 160, 0), (40, 90, 160), (60, 60, 60), (255, 255, 255), (0, 200, 120)]


def load_names(data_yaml: Path) -> dict[int, str]:
    with data_yaml.open(encoding="utf-8") as f:
        return {int(k): v for k, v in yaml.safe_load(f)["names"].items()}


def put_text(image, text: str, y: int, scale: float = 0.6) -> None:
    cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)


def save(out_dir: Path, frame, lines: list[str]) -> None:
    stem = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "images" / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out_dir / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


class Labeler:
    def __init__(self, names: dict[int, str], display_width: int):
        self.names = names
        self.display_width = display_width
        self.frozen = None  # Originalbild in voller Aufloesung, None = Live-Ansicht
        self.scale = 1.0
        self.boxes: list[list] = []  # [x1, y1, x2, y2, class_id|None] in Anzeige-Koordinaten
        self.drag_start = None
        self.drag_now = None

    def on_mouse(self, event, x, y, flags, param) -> None:
        if self.frozen is None:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = self.drag_now = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_now = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            (x0, y0), (x1, y1) = self.drag_start, (x, y)
            if abs(x1 - x0) > 5 and abs(y1 - y0) > 5:
                self.boxes.append([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), None])
            self.drag_start = self.drag_now = None

    def to_display(self, frame):
        self.scale = min(1.0, self.display_width / frame.shape[1])
        if self.scale < 1.0:
            return cv2.resize(frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        return frame.copy()

    def render_label_view(self):
        view = self.to_display(self.frozen)
        for x0, y0, x1, y1, cls in self.boxes:
            color = (0, 255, 255) if cls is None else COLORS[cls % len(COLORS)]
            cv2.rectangle(view, (x0, y0), (x1, y1), color, 2)
            label = "?" if cls is None else self.names[cls]
            cv2.putText(view, label, (x0 + 3, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if self.drag_start is not None:
            cv2.rectangle(view, self.drag_start, self.drag_now, (0, 255, 255), 1)
        put_text(view, f"LABELN: Box ziehen, dann Taste 1-{len(self.names)} | z=letzte loeschen | Enter=speichern | Esc=verwerfen", 22, 0.5)
        put_text(view, "  ".join(f"{k + 1}={v}" for k, v in self.names.items()), 45, 0.5)
        return view

    def pending_index(self) -> int | None:
        for i, box in enumerate(self.boxes):
            if box[4] is None:
                return i
        return None

    def yolo_lines(self) -> list[str]:
        h, w = self.frozen.shape[:2]
        lines = []
        for x0, y0, x1, y1, cls in self.boxes:
            if cls is None:
                continue
            x0, y0, x1, y1 = (v / self.scale for v in (x0, y0, x1, y1))
            lines.append(f"{cls} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
        return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Webcam-Bilder aufnehmen und labeln.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/own_labeled"))
    parser.add_argument("--data-yaml", type=Path, default=Path("data.yaml"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--display-width", type=int, default=1100, help="Fensterbreite in Pixeln")
    args = parser.parse_args()

    names = load_names(args.data_yaml)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"Kamera {args.camera} konnte nicht geoeffnet werden.")

    labeler = Labeler(names, args.display_width)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, labeler.on_mouse)
    counts = {"bilder": 0, "objekte": 0, "hintergrund": 0}
    message = ""

    try:
        while True:
            ok, frame = camera.read()  # auch im Label-Modus lesen, damit der Kamerapuffer frisch bleibt
            if not ok:
                print("Kein Kamerabild erhalten; Aufnahme wird beendet.")
                break

            if labeler.frozen is None:
                view = labeler.to_display(frame)
                put_text(view, f"LIVE  Bilder: {counts['bilder']}  Objekte: {counts['objekte']}  "
                               f"Hintergrund: {counts['hintergrund']}", 22)
                put_text(view, "[Leertaste] einfrieren + labeln   [b] Hintergrund speichern   [q] beenden", 45, 0.5)
                if message:
                    put_text(view, message, 70, 0.5)
            else:
                view = labeler.render_label_view()
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(15) & 0xFF
            if key == 255:
                continue

            if labeler.frozen is None:
                if key == ord(" "):
                    labeler.frozen = frame.copy()
                    labeler.boxes = []
                    message = ""
                elif key == ord("b"):
                    save(args.out_dir, frame, [])
                    counts["hintergrund"] += 1
                    message = "Hintergrund gespeichert"
                elif key == ord("q"):
                    break
            else:
                pending = labeler.pending_index()
                if ord("1") <= key <= ord("9") and (key - ord("1")) in names:
                    if pending is not None:
                        labeler.boxes[pending][4] = key - ord("1")
                elif key == ord("z") and labeler.boxes:
                    labeler.boxes.pop()
                elif key in (13, 10, ord("s")):
                    if pending is not None:
                        continue  # zuerst allen Boxen eine Klasse geben
                    lines = labeler.yolo_lines()
                    if lines:
                        save(args.out_dir, labeler.frozen, lines)
                        counts["bilder"] += 1
                        counts["objekte"] += len(lines)
                        message = f"Gespeichert ({len(lines)} Objekte)"
                    else:
                        message = "Keine Box - nichts gespeichert"
                    labeler.frozen = None
                elif key in (27, ord("c")):
                    labeler.frozen = None
                    message = "Verworfen"
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"Gespeichert in {args.out_dir}: {counts}")


if __name__ == "__main__":
    main()
