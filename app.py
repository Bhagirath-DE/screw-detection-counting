import cv2
import numpy as np
import pandas as pd
import streamlit as st

from predict import (BEST_MODEL, CLASS_COLORS, CLASS_DESCRIPTIONS, CLASS_NAMES, COUNT_COLUMNS, IMAGE_EXTENSIONS,
                     OUTPUT_DIR, VAL_DIR, count_screws, detect_screws, draw_detections, list_images, load_model,
                     process_images)

st.set_page_config(page_title="Screw Detection & Counting", layout="wide")


@st.cache_resource(show_spinner="Loading the detection model (first time only, a few seconds)...")
def get_model():
    return load_model()


@st.cache_data(show_spinner=False)
def detect_uploaded(image_bytes: bytes):
    """Cached so the same upload is not processed again on every page refresh."""
    image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return None, []
    return image, detect_screws(get_model(), image)


def hex_color(class_id: int) -> str:
    b, g, r = CLASS_COLORS[class_id]
    return f"#{r:02x}{g:02x}{b:02x}"


def show_counts(counts: dict) -> None:
    columns = st.columns(4)
    for class_id, column in enumerate(COUNT_COLUMNS):
        columns[class_id].metric(CLASS_NAMES[class_id], counts[column], help=CLASS_DESCRIPTIONS[class_id])
    columns[3].metric("Total", counts["total_count"])


# ----------------------------------------------------------------- header
st.title("Screw Detection, Classification & Counting")
st.caption("Finds every screw in an image, sorts it into Type A, B or C, and counts them.")

legend = "&nbsp;&nbsp;&nbsp;".join(
    f'<span style="display:inline-block;width:12px;height:12px;border-radius:3px;'
    f'background:{hex_color(i)};margin-right:6px;vertical-align:middle"></span>'
    f"<b>{CLASS_NAMES[i]}</b> – {CLASS_DESCRIPTIONS[i]}" for i in CLASS_NAMES)
st.markdown(legend, unsafe_allow_html=True)

if BEST_MODEL.is_file():
    st.info("**Model:** trained YOLO detector (`best.pt`).")
else:
    st.info(
        "**How detection works**\n\n"
        "- The provided images come without bounding-box labels, so a YOLO model can't be trained on them yet. "
        "`train.py` is ready and will create `best.pt` once labels are added.\n"
        "- Until then the app uses **SAM 2.1** (a pretrained segmentation model) to outline every object, "
        "then simple shape and brightness rules to decide which outlines are screws and of which type.\n"
        "- **Speed:** a new image takes about **20–40 seconds** on a laptop CPU. "
        "The saved results below show instantly.")

# ----------------------------------------------------------------- 1. single image
st.header("1. Analyse one image")
uploaded = st.file_uploader("Upload an image", type=[ext.lstrip(".") for ext in IMAGE_EXTENSIONS])
if uploaded is not None:
    get_model()  # shows the loading message the first time
    with st.spinner("Detecting screws... please wait, this takes about 20–40 seconds for a new image."):
        image, detections = detect_uploaded(uploaded.getvalue())
    if image is None:
        st.error("Could not read this file as an image.")
    else:
        left, right = st.columns(2)
        left.image(image, channels="BGR", caption="Uploaded image", width="stretch")
        right.image(draw_detections(image, detections), channels="BGR", caption="Detected screws",
                    width="stretch")
        show_counts(count_screws(detections))

# ----------------------------------------------------------------- 2. validation folder
st.header("2. Validation folder results")
val_images = list_images(VAL_DIR) if VAL_DIR.is_dir() else []

saved_csv = OUTPUT_DIR / "predictions.csv"
table = st.session_state.get("results")
if table is None and saved_csv.is_file():
    table = pd.read_csv(saved_csv)
    st.caption("Showing the saved results from `outputs/predictions.csv`. "
               "Use the button at the bottom to process the folder again.")

if table is not None and len(table):
    show_counts(table[COUNT_COLUMNS + ["total_count"]].sum().to_dict())
    st.dataframe(table, hide_index=True, width="stretch")
    st.download_button("Download CSV report", table.to_csv(index=False), file_name="predictions.csv",
                       mime="text/csv")

    name = st.selectbox("View annotated image", table["image_name"])
    annotated = OUTPUT_DIR / "annotated_images" / f"{name.rsplit('.', 1)[0]}_annotated.jpg"
    if annotated.is_file():
        st.image(str(annotated), caption=name, width="stretch")

st.divider()
st.write(f"**Re-process the validation folder** ({len(val_images)} images in `dataset/val/images`, "
         f"about {max(1, round(len(val_images) * 30 / 60))} minutes).")
if st.button("Process validation folder", type="primary", disabled=not val_images):
    model_info = get_model()
    bar = st.progress(0.0, text="Starting...")
    table = process_images(model_info, val_images, OUTPUT_DIR,
                           progress=lambda i, n, name: bar.progress(i / n, text=f"Processing {name} ({i + 1}/{n})"))
    bar.progress(1.0, text="Done")
    st.session_state["results"] = table
    st.rerun()
