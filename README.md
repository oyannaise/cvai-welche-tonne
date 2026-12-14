# Welche Tonne? – Abfallerkennung mit YOLO

Ein Objektdetektor erkennt Abfall im Webcam-Bild und zeigt an, in welche Schweizer Sammelstelle er gehört.
Das Modell ist ein YOLO11m (Ultralytics), feinabgestimmt auf rund 57'000 Bilder aus über 50 öffentlichen
Datensätzen und eigenen Webcam-Aufnahmen.

Projekt im Modul CVAI an der HSLU (HS 2026).

## Klassen

| ID | Klasse im Modell | Sammelstelle |
|---|---|---|
| 0 | PET-Flasche | PET-Sammlung |
| 1 | Aludose | Alu-Sammlung |
| 2 | Glasflasche | Glas-Sammlung |
| 3 | Karton | Karton-Sammlung |
| 4 | Restkunststoff | Kehricht (Abfallsack) |
| 5 | Papier | Altpapier |
| 6 | Kompost | Grüngut |

Klasse 4 heisst aus historischen Gründen `Restkunststoff`, umfasst aber alles, was in den Abfallsack gehört:
Snackverpackungen, Einweggeschirr, Styropor, Taschentücher, Papier- und Kaffeebecher, Windeln, Scherben usw.

## Ergebnisse

mAP50 des finalen Modells auf Testbildern, die nicht im Training waren:

| Testset | Bilder | mAP50 | mAP50-95 |
|---|---|---|---|
| Haupttestset (alle Quellen) | 5222 | 0.90 | 0.76 |
| Kehricht-Gegenstände | 781 | 0.96 | 0.84 |
| MJU-Waste (Personen halten Abfall, fremder Datensatz) | 451 | 0.82 | 0.71 |
| Eigene Webcam-Aufnahmen | 76 | 0.95 | 0.81 |

Pro Klasse auf dem Haupttestset: Alu 0.98, Papier 0.97, Glas 0.92, Karton 0.92, PET 0.90, Kehricht 0.87, Kompost 0.75.

Auf eigenen Bildern ohne Abfall (Spielzeug, Tassen, Fernbedienung, 170 Bilder) meldet das Modell bei 18 % der
Bilder trotzdem ein Objekt, fast immer bei einem grünen Spielzeug, das es für Kompost hält. Das Modell kennt nur
Abfall: Jeder unbekannte Gegenstand in der Hand wird einer der sieben Klassen zugeordnet.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Die trainierten Gewichte (40 MB) gibt es im [Release v18](https://github.com/oyannaise/cvai-welche-tonne/releases/tag/v18).
Die Demo erwartet sie unter `runs/recycling/yolo11m-v18/weights/best.pt`, ein anderer Pfad geht mit `--weights`:

```bash
mkdir -p runs/recycling/yolo11m-v18/weights
curl -L -o runs/recycling/yolo11m-v18/weights/best.pt \
    https://github.com/oyannaise/cvai-welche-tonne/releases/download/v18/best.pt
```

## Webcam-Demo

```bash
python src/webcam_demo.py
python src/webcam_demo.py --camera 1 --conf 0.5
```

Tasten: `q` beenden, `r` Rohmodus ohne Glättung, `o` zusätzlich die Objektklasse anzeigen.
Damit Boxen nicht flackern, werden Objekte über mehrere Bilder verfolgt (ByteTrack) und erst angezeigt, wenn sie
mehrmals erkannt wurden.

## Datensatz aufbauen

Die Rohdaten liegen unter `data/raw/`, der fertige Datensatz im YOLO-Format unter `data/processed/`.
Beides ist wegen der Grösse nicht im Repository.

| Skript | Inhalt |
|---|---|
| `src/prepare_taco.py` | TACO, lädt die Bilder selbst herunter |
| `src/prepare_base_sources.py` | Drinking-Waste (Kaggle), Bower, einige Roboflow-Datensätze, eigene Aufnahmen |
| `src/prepare_public_sources.py` | WaRP-D, SWiM3, PlasticVision-BD, Open Images, MJU-Waste |
| `src/prepare_roboflow_sources.py` | rund 40 Roboflow-Datensätze und LVIS |
| `src/prepare_negatives.py` | Alltagsszenen ohne Abfall aus LVIS |
| `src/prepare_toy_negatives.py` | Bälle und Spielzeug ohne Abfall aus LVIS |

Jede Quelle wird auf die sieben Klassen abgebildet. Bilder mit Objekten, die sich nicht abbilden lassen, werden
verworfen, damit diese Objekte nicht als Hintergrund gelernt werden. Zusätzlich gibt es zwei automatische Prüfungen:

- CLIP (ViT-L-14) prüft jede Box und verwirft das Bild, wenn es die Box sicher einer anderen Klasse zuordnet.
- Ein bereits trainiertes Modell sucht Objekte ohne Label.

Für jede Quelle entstehen Kontaktbögen unter `data/review/`, die von Hand durchgesehen wurden.

Eigene Bilder werden mit der Webcam aufgenommen und gelabelt:

```bash
python src/capture_sequence.py             # Serienaufnahme, danach Labeln mit Vorschlägen des Modells
python src/capture_sequence.py --negativ   # Serie ohne Abfall (harte Negativbeispiele)
python src/capture_backgrounds.py          # leere Hintergründe
```

## Training und Auswertung

```bash
python src/train.py --data data.yaml --model yolo11m.pt --name yolo11m --epochs 100 --patience 20 --batch 32
python src/evaluate.py --weights runs/recycling/yolo11m/weights/best.pt --data data.yaml --per-class \
    --negatives data/processed/images/test_negown
```

Trainiert wurde auf einer RTX PRO 6000 (HSLU GPU Hub), ein Lauf dauert etwa 6 Stunden. Eigene Webcam-Aufnahmen
wurden im Training fünffach gewichtet.

## Datenquellen

Alle verwendeten Datensätze sind öffentlich. Die Roboflow-Datensätze (meist CC BY 4.0) sind mit Workspace, Projekt
und Version in `src/prepare_roboflow_sources.py` aufgeführt. Weitere Quellen:

- [TACO](http://tacodataset.org) (CC BY 4.0)
- [MJU-Waste](https://github.com/realwecan/mju-waste)
- [WaRP](https://www.kaggle.com/datasets/parohod/warp-waste-recycling-plant-dataset)
- [SWiM3](https://github.com/Burhan-Ahmed/SWiM3-Dataset)
- [PlasticVision-BD](https://data.mendeley.com/datasets/wsxmhf8sgv/2)
- [Drinking Waste Classification](https://www.kaggle.com/datasets/arkadiyhacks/drinking-waste-classification)
- [Bower Waste Annotations](https://huggingface.co/datasets/BowerApp/bower-waste-annotations) (MIT)
- [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) (CC BY 4.0)
- [LVIS v1](https://www.lvisdataset.org) (Annotationen CC BY 4.0, Bilder aus COCO)

## Struktur

```text
data.yaml                 Klassen und Split-Ordner
notebooks/                Datenprüfung und erster Trainingslauf
src/common.py             gemeinsame Funktionen der Import-Skripte
src/prepare_*.py          Datenquellen importieren
src/capture_*.py          eigene Webcam-Aufnahmen
src/train.py              Training
src/evaluate.py           Testsets und Fehlalarme auswerten
src/webcam_demo.py        Live-Demo
```
