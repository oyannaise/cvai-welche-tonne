"""Webcam-Bilder OHNE Abfall als Negativbeispiele aufnehmen.

Tasten:
  b        ein Bild speichern
  a        Auto-Aufnahme an/aus (alle --interval Sekunden ein Bild)
  q / Esc  beenden

Die Bilder landen in data/raw/own_backgrounds/ und werden mit
  python src/prepare_base_sources.py --sources backgrounds
als Bilder ohne Box in den Datensatz uebernommen.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2


def main() -> None:
    parser = argparse.ArgumentParser(description="Hintergrundbilder ohne Abfall aufnehmen.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/own_backgrounds"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--interval", type=float, default=0.7, help="Sekunden zwischen Auto-Aufnahmen")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(args.camera)
    if not camera.isOpened():
        raise SystemExit(f"Kamera {args.camera} konnte nicht geoeffnet werden.")

    saved = len(list(args.out_dir.glob("*.jpg")))
    auto = False
    last_save = 0.0
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Kein Kamerabild erhalten; Aufnahme wird beendet.")
                break

            key = cv2.waitKey(1) & 0xFF
            now = time.time()
            if key == ord("b") or (auto and now - last_save >= args.interval):
                name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3] + ".jpg"
                cv2.imwrite(str(args.out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved += 1
                last_save = now
            elif key == ord("a"):
                auto = not auto
            elif key in (ord("q"), 27):
                break

            preview = frame.copy()
            status = f"Gespeichert: {saved}   Auto: {'AN' if auto else 'aus'}   [b] Bild  [a] Auto  [q] Ende"
            cv2.putText(preview, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(preview, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            if auto:
                cv2.circle(preview, (preview.shape[1] - 30, 30), 12, (0, 0, 255), -1)
            cv2.imshow("Hintergrund-Aufnahme (KEIN Abfall im Bild!)", preview)
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print(f"{saved} Bilder in {args.out_dir}")


if __name__ == "__main__":
    main()
