# Screw Detection, Classification & Counting

Finds every screw in an image, classifies it as **Type A, B or C**, and counts the screws per type
and in total. It processes single images or the whole validation folder, saves annotated images
and a CSV report, and has a simple Streamlit demo.

```
Dataset → (YOLO training) → Detection → Classification → Counting → CSV report → Streamlit demo
```

> **Important: the dataset has no bounding-box labels.** YOLO needs a box around every screw to
> train, so **no YOLO model has been trained yet and there is no `best.pt`**. `train.py` is ready
> and runs as soon as labels are added. Until then, `predict.py` uses an **annotation-free
> fallback** (`sam_fallback.py`). Its counts are estimates, and **their accuracy is not
> verified**, because there are no hand counts to compare against.

How I approached the problem, step by step: [docs/approach.md](docs/approach.md).

## Quick start

**1. Check Python.** Version **3.11 or newer** is required (tested with 3.11 and 3.13).

```bash
python3 --version
```

If it shows 3.9 or 3.10 (the macOS default is 3.9), install a newer Python from
[python.org](https://www.python.org/downloads/) and use `python3.11` (or `python3.13`) instead of
`python3` in the next step.

**2. Get the code and install.** Either unzip `screwvision_submission.zip` or clone the repository:

```bash
git clone https://github.com/Bhagirath-DE/screw-detection-counting.git
```

Then:

```bash
cd screw-detection-counting
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**3. Add the images.** They are not included in the code. Copy the provided `data` and `val`
folders into `dataset/`:

```bash
cp -R /path/to/data dataset/train/images   # the 31 training images
cp -R /path/to/val  dataset/val/images     # the 6 validation images
```

(On Windows, copy the two folders in File Explorer and rename them to `images`.)

**4. Run the program** on the validation folder:

```bash
python predict.py
```

It prints the number of screws of each type for every image and in total, and saves
`outputs/predictions.csv` and `outputs/annotated_images/`. The first run downloads the SAM model
(about 75 MB) automatically. After that, each image takes about 20–40 seconds on a laptop CPU.

**Optional:** the web demo.

```bash
streamlit run app.py
```

## How it works

### Architecture and data flow

![Architecture and data flow](docs/dataflow.svg)

* **Input:** an image uploaded in the Streamlit app (`app.py`), or an image or folder given to
  `python predict.py`. Both use the same functions in `predict.py`.
* **Model choice:** `load_model()` uses the trained YOLO model if `best.pt` exists. Otherwise it
  uses the SAM fallback (`sam_fallback.py`).
* **Detections:** either model returns one class (A, B or C) and one box per screw.
* **Counting and drawing:** `count_screws()` counts each type and the total, and
  `draw_detections()` draws the boxes and labels.
* **Output:** the annotated image is saved in `outputs/annotated_images/`, counts are written to
  `outputs/predictions.csv`, and the app shows both.
* **Training (grey boxes):** once labelled images exist, `train.py` fine-tunes YOLO11n and creates
  `best.pt`. From then on `predict.py` and the app use it automatically.

### Step by step: what happens to one image

![Step-by-step workflow](docs/workflow.svg)

1. **Input:** the image is uploaded in the app, or read from a folder by `predict.py`.
2. **Resize:** a copy is resized so its long side is 1024 px, the size SAM works at.
3. **Segment:** SAM 2.1 outlines every object, using a 32 × 32 grid of point prompts.
4. **Clean up:** outlines that are noise, background, or cover two crossing screws are removed,
   and so are duplicates.
5. **Join pieces:** a hex head is joined to its shank, and broken shank parts are joined, giving
   one outline per screw.
6. **Measure:** each screw's length is divided by the head size, and its brightness is compared
   with the other screws in the image.
7. **Classify:** much darker than the others → Type C. Otherwise length ≥ 2.85 × head size →
   Type A, else Type B.
8. **Count:** Type A, B, C and the total.
9. **Output:** boxes are drawn, counts are shown in the app, and the annotated image and
   `predictions.csv` are saved.

With a trained `best.pt`, steps 2–7 are replaced by a single YOLO prediction.

The diagrams are drawn in Excalidraw. To edit them, open `docs/dataflow.excalidraw` or
`docs/workflow.excalidraw` at [excalidraw.com](https://excalidraw.com).

## Classes

| Class id | Class | What it looks like |
|---|---|---|
| 0 | **Type A** | long silver self-drilling screw: hex head, black sealing washer, long shank |
| 1 | **Type B** | short silver self-drilling screw: same head and washer, short shank |
| 2 | **Type C** | black drywall screw: black, bugle head, no washer, thin shank |

The brief let us name the classes, so these names describe what is visible in the images.

## Technologies

| Tool | Used for |
|---|---|
| Python | everything |
| Ultralytics | YOLO training and inference (`train.py`, `predict.py`). It also provides the pretrained SAM 2.1 model used by the fallback |
| OpenCV | reading images, measuring mask shape and brightness, drawing boxes |
| Pandas | counts table, totals, CSV export |
| Jupyter Notebook | dataset exploration (`notebooks/data_exploration.ipynb`) |
| Streamlit | the demo UI (`app.py`) |

## Project structure

```
screw-detection-counting/
├── dataset/
│   ├── train/images/                   31 training images (copied in, not in Git)
│   ├── train/labels/                   YOLO label files go here (empty: none were provided)
│   ├── val/images/                     6 validation images (copied in, not in Git)
│   └── val/labels/                     (empty)
├── notebooks/data_exploration.ipynb    dataset exploration
├── docs/                               approach.md + data-flow and workflow diagrams
├── models/                             optional: yolo11n.pt / sam2.1_t.pt (otherwise downloaded automatically)
├── train.py                            trains YOLO → best.pt
├── predict.py                          detection + classification + counting + CSV
├── sam_fallback.py                     annotation-free detector, used while best.pt is missing
├── app.py                              Streamlit demo
├── data.yaml                           YOLO dataset definition (paths + class names)
├── requirements.txt
└── outputs/
    ├── annotated_images/               <image>_annotated.jpg
    └── predictions.csv
```

## Dataset findings

Details: `notebooks/data_exploration.ipynb`.

* **31 training images and 6 validation images.** They are phone photos: JPEGs at 1150×2043 and 2043×1150, plus two small PNGs and one 800×450 JPEG in validation.
* **No annotations** of any kind: no YOLO `.txt`, COCO `.json` or VOC `.xml` files.
* **Duplicates.** The 31 training files contain only 22 distinct images (8 groups of byte-identical
  copies). Validation shows only **two physical piles**: `1.png`/`2.png` on wood and `3.jpg`–`6.jpg`
  on a black mat, and `3.jpg` and `5.jpg` are identical. So the folder total counts the same
  screws more than once. The brief asks for the folder total, so it is reported, together with the per-image counts.
* **Class imbalance:** Type C (black) appears only at the edge of one training image (`12.jpg`).

## 1. Training (`train.py`)

```bash
python train.py                      # yolo11n, 100 epochs, image size 1024
python train.py --epochs 50 --batch 2
```

1. It checks that **every** train and val image has a label file. If one is missing it stops and
   explains why. Ultralytics would otherwise treat an unlabelled image as "no screws".
2. It fine-tunes the COCO-pretrained `models/yolo11n.pt` on `dataset/train` (transfer learning).
   Augmentation uses rotations and flips, because screws lie at any angle. Hue is not changed,
   because colour is what separates Type C.
3. It validates on `dataset/val`, which is never used for training, and copies the best
   checkpoint to `best.pt`.
4. It prints the validation precision, recall, mAP50 and mAP50-95.

**Current status:** `python train.py` stops with *"Cannot train: 31 of 31 train images have no
label file"*. To enable it, label the images in CVAT, Label Studio or Roboflow, export them in YOLO
format, and put the `.txt` files in `dataset/train/labels` and `dataset/val/labels`. Each line is
`class_id x_center y_center width height`, with values from 0 to 1.

## 2. Prediction and counting (`predict.py`)

```bash
python predict.py                         # whole validation folder
python predict.py --input some/folder     # any folder
python predict.py --input image.jpg       # one image
```

For each image it detects the screws, gives each one a class, counts Type A, B and C, and sets
`total_count = type_a_count + type_b_count + type_c_count`. It draws boxes with the labels
A, B and C (green, orange and magenta), saves `outputs/annotated_images/<name>_annotated.jpg`,
writes `outputs/predictions.csv` and prints the overall totals.

**Which model is used:** `best.pt` (YOLO) if it exists, otherwise the SAM fallback.

### The annotation-free fallback (`sam_fallback.py`)

1. **SAM 2.1 tiny** (pretrained, through Ultralytics) segments every object in the image. It
   uses a 32×32 grid of point prompts.
2. **Geometric rules** turn those masks into one mask per screw. They drop noise and background,
   drop masks that cover two crossing screws, remove nested duplicates, join a hex head to its
   shank, and join collinear shank pieces. Sizes are measured relative to the head diameter in
   the same image, so the rules work at any camera distance.
3. **Two rules** set the type:
   * much darker than the brightest screws in the image (ratio < 0.48) → **Type C**
   * otherwise, length / head diameter ≥ 2.85 → **Type A**, else **Type B**

The thresholds were tuned on training images only, never on validation images.

## 3. Streamlit app (`app.py`)

```bash
streamlit run app.py        # opens http://localhost:8501
```

* **Analyse one image:** upload an image and see the original next to the annotated image, plus
  counts for Type A, B, C and the total.
* **Validation folder results:** the saved `outputs/predictions.csv` is shown straight away (totals,
  per-image table, CSV download, annotated images), so a demo doesn't have to wait. A button at the
  bottom re-processes the folder with a progress bar.
* The page opens immediately; the model is loaded only when an image is analysed.

## Results on the validation folder

Produced by `python predict.py` with the SAM fallback (no `best.pt`). It takes about 3 minutes
for the 6 images on an Apple M2 CPU.

| image_name | type_a_count | type_b_count | type_c_count | total_count |
|---|---:|---:|---:|---:|
| 1.png | 36 | 7 | 6 | 49 |
| 2.png | 34 | 8 | 5 | 47 |
| 3.jpg | 21 | 10 | 5 | 36 |
| 4.jpg | 24 | 9 | 8 | 41 |
| 5.jpg | 21 | 10 | 5 | 36 |
| 6.jpg | 25 | 4 | 6 | 35 |
| **Validation folder total** | **161** | **48** | **35** | **244** |

**Evaluation status.** There are no ground-truth labels or hand counts, so **precision, recall,
mAP and count accuracy have not been measured**. All we can say is:

* The identical files `3.jpg` and `5.jpg` give identical counts, so the method is deterministic.
* Re-shots of the same pile differ by up to 6 screws (`1.png` 49 vs `2.png` 47; `3`–`6`: 35–41).
  That spread shows how unstable the method is on dense piles.
* Looking at the annotated images: most boxes are real screws, and colours are mostly classified
  correctly. But some screws are **missed** in dense, overlapping areas, especially black screws
  on the black mat. Some partly hidden long screws are labelled short, and a few boxes cover only
  a screw head. So the totals are best read as **lower bounds**.

The quickest way to measure accuracy is to count the screws in `1.png` and `3.jpg` by hand and
compare. The proper fix is to label the data and train YOLO.

## Known limitations

* **No labels, so no trained YOLO model and no verified accuracy.** All counts are estimates.
* **Undercounting in dense piles.** SAM does not separate some crossing screws.
* **Long vs. short depends on visible length.** A partly hidden long screw can look short. A head
  whose shank was not found gets the most common silver type in that image.
* **Black vs. silver is judged relative to the image.** An image containing only black screws
  would be misread.
* **Speed:** about 20–40 s per image on CPU (SAM outlines every object first). Loading the model
  takes under a second. A trained YOLO model would take milliseconds per image.
* **Type C is nearly absent from training data.** Training YOLO will need more black-screw images.

## Next steps

1. Label the training and validation images (a few hours), run `python train.py`, and report the
   real mAP. `predict.py` and the app switch to `best.pt` automatically.
2. Photograph more black screws to balance the classes.
3. For an inspection station, use a fixed camera, fixed lighting and a plain background.
