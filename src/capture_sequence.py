"""Webcam-Serienaufnahme und anschliessendes Labeln der Bilder.

Ablauf:
  1. AUFNAHME: Live-Bild, alle --interval Sekunden wird ein Bild gespeichert (data/raw/own_capture/<Sitzung>/).
       Leertaste  Aufnahme pausieren / fortsetzen
       q / Esc    Aufnahme beenden -> weiter zum Labeln
  2. LABELN: Bild fuer Bild. Vorschlaege des Modells sind gestrichelt eingezeichnet und muessen bestaetigt
     oder korrigiert werden.
       Maus ziehen        neue Box
       Klick in Box       Box auswaehlen (dicker Rahmen)
       Rechtsklick in Box Box loeschen
       1-7                Klasse der ausgewaehlten Box: 1 PET-Flasche, 2 Aludose, 3 Glasflasche,
                          4 Karton, 5 Restkunststoff, 6 Papier, 7 Kompost
       z                  ausgewaehlte Box loeschen
       c                  alle Boxen loeschen (z.B. Bild ohne Abfall)
       Enter / Leertaste  speichern und naechstes Bild  (Bild ohne Box = Hintergrundbild ohne Abfall)
       a                  vorheriges Bild
       x                  Bild verwerfen (nicht speichern) und weiter
       q / Esc            Labeln beenden (spaeter fortsetzen mit --label <Sitzung>)

Gespeichert wird nach data/raw/own_labeled/{images,labels}/, Uebernahme mit
  python src/prepare_base_sources.py --sources own

Mit --negativ wird eine Serie ohne Abfall aufgenommen (Handy, Tasse ...). Statt zu labeln werden die Bilder nur
durchgesehen und ohne Box nach data/raw/own_negatives/ gespeichert.

Beispiele:
  python src/capture_sequence.py
  python src/capture_sequence.py --label 20261202_141500   # Labeln einer frueheren Sitzung fortsetzen
  python src/capture_sequence.py --negativ
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import yaml

COLORS = [(255, 120, 0), (200, 200, 200), (0, 160, 0), (40, 90, 160), (60, 60, 60), (255, 255, 255), (0, 200, 120)]
WINDOW = "Serienaufnahme / Labeln"


def load_names(data_yaml: Path) -> dict[int, str]:
    with data_yaml.open(encoding="utf-8") as f:
        return {int(k): v for k, v in yaml.safe_load(f)["names"].items()}


def put_text(image, text: str, y: int, scale: float = 0.6, color=(255, 255, 255)) -> None:
    cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


# --- 1. Aufnahme --------------------------------------------------------------------------------------------
def capture(camera_id: int, interval: float, session_dir: Path) -> None:
    camera = cv2.VideoCapture(camera_id)
    if not camera.isOpened():
        raise SystemExit(f"Kamera {camera_id} konnte nicht geoeffnet werden.")
    session_dir.mkdir(parents=True, exist_ok=True)
    recording, count, last = True, 0, 0.0
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Kein Kamerabild erhalten; Aufnahme beendet.")
                break
            now = time.time()
            if recording and now - last >= interval:
                stem = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                cv2.imwrite(str(session_dir / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                count, last = count + 1, now
            view = frame.copy()
            if recording:
                cv2.circle(view, (view.shape[1] - 30, 30), 12, (0, 0, 255), -1)
            put_text(view, f"{'AUFNAHME' if recording else 'PAUSE'} - {count} Bilder  |  Leertaste: Pause  q: fertig -> Labeln", 30)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                recording = not recording
    finally:
        camera.release()
    print(f"{count} Bilder aufgenommen in {session_dir}")


# --- 2. Labeln ----------------------------------------------------------------------------------------------
class Labeler:
    def __init__(self, names: dict[int, str], max_width: int) -> None:
        self.names = names
        self.max_width = max_width
        self.boxes: list[dict] = []  # {"box": [x0, y0, x1, y1] in Originalpixeln, "cls": int | None, "suggested": bool}
        self.selected: int | None = None
        self.drag_start = None
        self.drag_now = None
        self.scale = 1.0

    def box_at(self, x: float, y: float) -> int | None:
        hits = [i for i, b in enumerate(self.boxes) if b["box"][0] <= x <= b["box"][2] and b["box"][1] <= y <= b["box"][3]]
        area = lambda i: (self.boxes[i]["box"][2] - self.boxes[i]["box"][0]) * (self.boxes[i]["box"][3] - self.boxes[i]["box"][1])  # noqa: E731
        return min(hits, key=area) if hits else None  # bei verschachtelten Boxen die kleinste

    def on_mouse(self, event, x, y, flags, param) -> None:
        ox, oy = x / self.scale, y / self.scale
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start, self.drag_now = (ox, oy), (ox, oy)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_now = (ox, oy)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            (x0, y0), (x1, y1) = self.drag_start, (ox, oy)
            self.drag_start = self.drag_now = None
            if abs(x1 - x0) * self.scale > 6 and abs(y1 - y0) * self.scale > 6:
                self.boxes.append({"box": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], "cls": None, "suggested": False})
                self.selected = len(self.boxes) - 1
            else:
                self.selected = self.box_at(ox, oy)
        elif event == cv2.EVENT_RBUTTONDOWN:
            i = self.box_at(ox, oy)
            if i is not None:
                self.delete(i)

    def delete(self, i: int) -> None:
        del self.boxes[i]
        self.selected = None

    def render(self, frame, header: str):
        h, w = frame.shape[:2]
        self.scale = min(1.0, self.max_width / w) if w > self.max_width else max(1.0, min(1.6, 900 / w))
        view = cv2.resize(frame, (round(w * self.scale), round(h * self.scale)))
        for i, b in enumerate(self.boxes):
            x0, y0, x1, y1 = (round(v * self.scale) for v in b["box"])
            color = (0, 230, 255) if b["cls"] is None else COLORS[b["cls"]]
            thick = 4 if i == self.selected else 2
            if b["suggested"]:
                for xa in range(x0, x1, 14):
                    cv2.line(view, (xa, y0), (min(xa + 7, x1), y0), color, thick)
                    cv2.line(view, (xa, y1), (min(xa + 7, x1), y1), color, thick)
                for ya in range(y0, y1, 14):
                    cv2.line(view, (x0, ya), (x0, min(ya + 7, y1)), color, thick)
                    cv2.line(view, (x1, ya), (x1, min(ya + 7, y1)), color, thick)
            else:
                cv2.rectangle(view, (x0, y0), (x1, y1), color, thick)
            text = f"? Klasse 1-{len(self.names)}" if b["cls"] is None else self.names[b["cls"]] + (" (Vorschlag)" if b["suggested"] else "")
            cv2.putText(view, text, (x0 + 3, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(view, text, (x0 + 3, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if self.drag_start and self.drag_now:
            p0 = tuple(round(v * self.scale) for v in self.drag_start)
            p1 = tuple(round(v * self.scale) for v in self.drag_now)
            cv2.rectangle(view, p0, p1, (0, 230, 255), 2)
        put_text(view, header, 24)
        put_text(view, "  ".join(f"{i + 1} {n}" for i, n in self.names.items()), 50, 0.55)
        put_text(view, "Enter/Leer: speichern+weiter  a: zurueck  x: verwerfen  z: Box loeschen  c: alle loeschen  q: Ende", 74, 0.5)
        return view

    def yolo_lines(self, w: int, h: int) -> list[str]:
        lines = []
        for b in self.boxes:
            x0, y0, x1, y1 = b["box"]
            x0, x1 = max(0.0, x0), min(float(w), x1)
            y0, y1 = max(0.0, y0), min(float(h), y1)
            lines.append(f"{b['cls']} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
        return lines


def label(session_dir: Path, out_dir: Path, names: dict[int, str], weights: Path | None, conf: float, max_width: int) -> None:
    frames = sorted(session_dir.glob("*.jpg"))
    state_path = session_dir / "status.json"
    status: dict[str, str] = json.loads(state_path.read_text()) if state_path.is_file() else {}  # stem -> "gespeichert"/"verworfen"
    if not frames:
        print(f"Keine Bilder in {session_dir}")
        return
    model = None
    if weights and weights.is_file():
        from ultralytics import YOLO

        model = YOLO(str(weights))
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    labeler = Labeler(names, max_width)
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, labeler.on_mouse)
    idx = next((i for i, f in enumerate(frames) if f.stem not in status), len(frames))
    while 0 <= idx < len(frames):
        path = frames[idx]
        frame = cv2.imread(str(path))
        h, w = frame.shape[:2]
        label_path = out_dir / "labels" / f"{path.stem}.txt"
        labeler.boxes, labeler.selected = [], None
        if status.get(path.stem) == "gespeichert" and label_path.is_file():
            for line in label_path.read_text().split("\n"):
                if line.strip():
                    c, cx, cy, bw, bh = line.split()
                    cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                    labeler.boxes.append({"box": [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], "cls": int(c), "suggested": False})
        elif model is not None:
            result = model.predict(frame, conf=conf, verbose=False)[0]
            for box, c in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()):
                labeler.boxes.append({"box": box, "cls": int(c), "suggested": True})

        n_done = sum(1 for v in status.values() if v == "gespeichert")
        while True:
            header = f"Bild {idx + 1}/{len(frames)}  ({n_done} gespeichert)  {status.get(path.stem, '')}"
            cv2.imshow(WINDOW, labeler.render(frame, header))
            key = cv2.waitKey(20) & 0xFF
            if key == 255:
                continue
            if ord("1") <= key < ord("1") + len(names):
                target = labeler.selected
                if target is None:
                    open_boxes = [i for i, b in enumerate(labeler.boxes) if b["cls"] is None]
                    target = open_boxes[-1] if open_boxes else None
                if target is not None:
                    labeler.boxes[target]["cls"] = key - ord("1")
                    labeler.boxes[target]["suggested"] = False
            elif key == ord("z") and labeler.selected is not None:
                labeler.delete(labeler.selected)
            elif key == ord("c"):
                labeler.boxes, labeler.selected = [], None
            elif key in (13, 10, ord(" ")):
                if any(b["cls"] is None for b in labeler.boxes):
                    print(f"Mindestens eine Box hat noch keine Klasse (gelb) -> Taste 1-{len(names)} oder Box loeschen.")
                    continue
                cv2.imwrite(str(out_dir / "images" / f"{path.stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                lines = labeler.yolo_lines(w, h)
                label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                status[path.stem] = "gespeichert"
                idx += 1
                break
            elif key == ord("x"):
                for p in (out_dir / "images" / f"{path.stem}.jpg", label_path):
                    p.unlink(missing_ok=True)
                status[path.stem] = "verworfen"
                idx += 1
                break
            elif key == ord("a"):
                idx = max(0, idx - 1)
                break
            elif key in (ord("q"), 27):
                idx = -1
                break
        state_path.write_text(json.dumps(status, indent=0))
    cv2.destroyAllWindows()
    saved = [s for s, v in status.items() if v == "gespeichert"]
    counts = {n: 0 for n in names.values()}
    backgrounds = 0
    for s in saved:
        lines = (out_dir / "labels" / f"{s}.txt").read_text().split()
        if not lines:
            backgrounds += 1
        for c in lines[0::5]:
            counts[names[int(c)]] += 1
    print(f"Sitzung {session_dir.name}: {len(saved)} gespeichert, {sum(v == 'verworfen' for v in status.values())} verworfen, "
          f"{len(frames) - len(status)} noch offen.")
    print(f"Boxen: {counts}, Bilder ohne Abfall: {backgrounds}")
    print("In den Datensatz uebernehmen:  python src/prepare_base_sources.py --sources own")


# --- 2b. Negativ-Serie: Durchsicht statt Labeln -------------------------------------------------------------
def review_negatives(session_dir: Path, out_dir: Path, weights: Path | None, conf: float, max_width: int) -> None:
    """Bilder einer Negativ-Serie ohne Box speichern. Detektionen des Modells sind Fehlalarme und werden rot
    angezeigt; Bilder, auf denen doch Abfall zu sehen ist, mit x verwerfen."""
    frames = sorted(session_dir.glob("*.jpg"))
    if not frames:
        print(f"Keine Bilder in {session_dir}")
        return
    state_path = session_dir / "status.json"
    status: dict[str, str] = json.loads(state_path.read_text()) if state_path.is_file() else {}
    names = {}
    preds: dict[str, list] = {}
    if weights and weights.is_file():
        from ultralytics import YOLO

        model = YOLO(str(weights))
        names = model.names
        print(f"Pruefe {len(frames)} Bilder mit {weights} ...")
        for path in frames:
            r = model.predict(str(path), conf=conf, verbose=False)[0]
            preds[path.stem] = [(b, int(c), float(p)) for b, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        for thr in (0.25, 0.35, 0.5):
            hit = [s for s, ps in preds.items() if any(p >= thr for _, _, p in ps)]
            per_cls: dict[str, int] = {}
            for s in hit:
                for _, c, p in preds[s]:
                    if p >= thr:
                        per_cls[names[c]] = per_cls.get(names[c], 0) + 1
            print(f"  conf >= {thr}: Fehlalarm in {len(hit)}/{len(frames)} Bildern ({100 * len(hit) / len(frames):.0f} %)  Boxen: {per_cls}")
        (session_dir / "fehlalarme.json").write_text(json.dumps(
            {"weights": str(weights), "frames": len(frames),
             "preds": {s: [[round(v, 1) for v in b] + [names[c], round(p, 3)] for b, c, p in ps] for s, ps in preds.items()}},
            indent=0))

    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)

    def keep(path: Path) -> None:
        cv2.imwrite(str(out_dir / "images" / f"{session_dir.name}_{path.stem}.jpg"), cv2.imread(str(path)), [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out_dir / "labels" / f"{session_dir.name}_{path.stem}.txt").write_text("", encoding="utf-8")
        status[path.stem] = "gespeichert"

    def drop(path: Path) -> None:
        for p in (out_dir / "images" / f"{session_dir.name}_{path.stem}.jpg", out_dir / "labels" / f"{session_dir.name}_{path.stem}.txt"):
            p.unlink(missing_ok=True)
        status[path.stem] = "verworfen"

    cv2.namedWindow(WINDOW)
    idx = next((i for i, f in enumerate(frames) if f.stem not in status), len(frames))
    while 0 <= idx < len(frames):
        path = frames[idx]
        frame = cv2.imread(str(path))
        h, w = frame.shape[:2]
        scale = min(1.0, max_width / w)
        view = cv2.resize(frame, (round(w * scale), round(h * scale)))
        for box, c, p in preds.get(path.stem, []):
            x0, y0, x1, y1 = (round(v * scale) for v in box)
            cv2.rectangle(view, (x0, y0), (x1, y1), (0, 0, 255), 2)
            put_text_at = (x0 + 3, max(18, y0 - 6))
            cv2.putText(view, f"FEHLALARM {names[c]} {p:.2f}", put_text_at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
            cv2.putText(view, f"FEHLALARM {names[c]} {p:.2f}", put_text_at, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        n_done = sum(v == "gespeichert" for v in status.values())
        put_text(view, f"NEGATIV  Bild {idx + 1}/{len(frames)}  ({n_done} gespeichert)  {status.get(path.stem, '')}", 24)
        put_text(view, "Enter/Leer: behalten  x: verwerfen (Abfall im Bild)  a: zurueck  f: alle restlichen behalten  q: Ende", 50, 0.5)
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(0) & 0xFF
        if key in (13, 10, ord(" ")):
            keep(path)
            idx += 1
        elif key == ord("x"):
            drop(path)
            idx += 1
        elif key == ord("a"):
            idx = max(0, idx - 1)
        elif key == ord("f"):
            for p in frames[idx:]:
                if status.get(p.stem) != "verworfen":
                    keep(p)
            idx = len(frames)
        elif key in (ord("q"), 27):
            idx = -1
        state_path.write_text(json.dumps(status, indent=0))
    state_path.write_text(json.dumps(status, indent=0))
    cv2.destroyAllWindows()
    saved = sum(v == "gespeichert" for v in status.values())
    print(f"Negativ-Sitzung {session_dir.name}: {saved} behalten, {sum(v == 'verworfen' for v in status.values())} verworfen, "
          f"{len(frames) - len(status)} noch offen (fortsetzen mit --negativ --label {session_dir.name}).")
    print(f"Gespeichert in {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.5, help="Sekunden zwischen zwei Bildern")
    parser.add_argument("--label", metavar="SITZUNG", help="keine Aufnahme, nur Labeln einer frueheren Sitzung fortsetzen")
    parser.add_argument("--capture-dir", type=Path, default=Path("data/raw/own_capture"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/own_labeled"))
    parser.add_argument("--data-yaml", type=Path, default=Path("data.yaml"))
    parser.add_argument("--weights", type=Path, default=Path("runs/recycling/yolo11m-v18/weights/best.pt"), help="Modell fuer Vorschlaege")
    parser.add_argument("--no-suggest", action="store_true", help="ohne Vorschlaege des Modells labeln")
    parser.add_argument("--suggest-conf", type=float, default=0.25)
    parser.add_argument("--max-width", type=int, default=1280)
    parser.add_argument("--negativ", action="store_true",
                        help="Negativ-Serie: nur Nicht-Abfall im Bild (Handy, Tasse, ...). Kein Labeln, nur Durchsicht; "
                             "gespeichert ohne Box nach data/raw/own_negatives/")
    args = parser.parse_args()

    names = load_names(args.data_yaml)
    capture_dir = args.capture_dir.parent / "own_capture_neg" if args.negativ else args.capture_dir
    if args.label:
        session_dir = capture_dir / args.label
    else:
        session_dir = capture_dir / datetime.now().strftime("%Y%m%d_%H%M%S")
        capture(args.camera, args.interval, session_dir)
    if args.negativ:
        review_negatives(session_dir, Path("data/raw/own_negatives"), None if args.no_suggest else args.weights, 0.25, args.max_width)
        return
    label(session_dir, args.out_dir, names, None if args.no_suggest else args.weights, args.suggest_conf, args.max_width)


if __name__ == "__main__":
    main()
