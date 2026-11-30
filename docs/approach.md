# My approach

## 1. The problem

For every image in the `val` folder: find each screw, decide its type (A, B or C), and count
the screws per type and in total.

## 2. What I found in the data

Before choosing a model I explored the images (`notebooks/data_exploration.ipynb`):

* **31 training images and 6 validation images.**
* **No labels.** There are no bounding boxes or annotation files of any kind.
* **Many duplicates.** The 31 training files are only 22 distinct images. The 6 validation images
  show only 2 physical piles of screws (`3.jpg` and `5.jpg` are the same file).
* **Three screw types** are clearly visible. I named them by what they look like:

| Type | Description |
|---|---|
| A | long silver self-drilling screw (hex head, black washer) |
| B | short silver self-drilling screw (same head, short shank) |
| C | black drywall screw (no washer, thin shank) |

* **Type C is almost missing from training.** It appears only at the edge of one training image.

## 3. The key decision

The natural choice is to train a **YOLO** object detector. But YOLO needs a box drawn around
every screw, and the data has none. So:

1. **I prepared the YOLO path anyway.** `train.py` fine-tunes a pretrained YOLO11 model and saves
   `best.pt`. Until labels are added, it stops with a clear message.
2. **To get counts without labels, I built a fallback** (`sam_fallback.py`) using a pretrained
   model that needs no training.

I first tried YOLOE (with and without example screws), but it drew boxes around whole groups of
screws. **SAM 2.1** was the only model that separated individual screws in the dense piles, so I
used it.

## 4. How the fallback works

1. **SAM 2.1 outlines every object** in the image.
2. **Simple shape rules clean up the outlines:** remove noise and outlines covering two screws, and
   join a screw head to its shank, giving one outline per screw.
3. **Two rules give the type:**
   * much **darker** than the other screws in the image → **Type C**
   * otherwise, **length ≥ 2.85 × head size** → **Type A**, else **Type B**

Sizes are measured relative to the screw head in the same image, so the rules work at any camera
distance. I set both thresholds using the training images only.

When `best.pt` exists, `predict.py` uses YOLO instead, without any code change.

## 5. Results on the validation folder

| | Type A | Type B | Type C | Total |
|---|---:|---:|---:|---:|
| **All 6 images** | **161** | **48** | **35** | **244** |

Per-image counts are in `outputs/predictions.csv`, and annotated images are in
`outputs/annotated_images/`.

## 6. Assumptions

* Class names are based on how the screws look.
* A partly visible screw counts as one screw.
* The validation total is the sum over all 6 images, as the brief asks, even though some images
  show the same pile.

## 7. Limitations

* **Accuracy is not measured.** There are no labels or hand counts to compare against.
* **Dense piles are undercounted.** Some crossing screws are missed, especially black screws on
  the black mat.
* **A partly hidden long screw can be counted as short.**
* **It is slow:** about 20–40 seconds per image on a laptop CPU. A trained YOLO model would take
  milliseconds.

## 8. Next steps

1. **Count the screws in the validation images by hand**, to measure the current accuracy.
2. **Label the images and run `train.py`**, to get a real YOLO model with measured precision,
   recall and mAP.
3. **Add more black-screw (Type C) images**, so the model sees enough examples.
