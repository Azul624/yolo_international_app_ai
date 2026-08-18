import io
from collections import Counter

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO


st.set_page_config(
    page_title="YOLO Object Detector",
    page_icon="🔎",
    layout="wide",
)

st.title("🔎 YOLO Object Detection App")
st.caption("Upload an image and detect objects with YOLO. The app calculates total detections and counts each object type.")


@st.cache_resource
def load_model(model_name: str):
    return YOLO(model_name)


def detection_dataframe(result):
    rows = []
    names = result.names

    if result.boxes is None:
        return pd.DataFrame(columns=["Object Type", "Count"])

    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()

    for class_id, confidence in zip(class_ids, confidences):
        rows.append({
            "Object Type": names[class_id],
            "Confidence": round(float(confidence), 4),
        })

    return pd.DataFrame(rows)


with st.sidebar:
    st.header("⚙️ Settings")

    model_name = st.selectbox(
        "YOLO Model",
        [
            "yolo26n.pt",
            "yolo26s.pt",
            "yolo26m.pt",
            "yolo26l.pt",
            "yolo26x.pt",
        ],
        index=0,
        help="The model is downloaded automatically by Ultralytics on first use.",
    )

    confidence = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05,
    )

    iou = st.slider(
        "IoU Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.45,
        step=0.05,
    )

    st.divider()
    st.info(
        "Tip: Increase confidence if you get too many false detections. "
        "Decrease it if the model misses objects."
    )

uploaded_file = st.file_uploader(
    "📤 Upload an image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is None:
    st.warning("Upload an image to start object detection.")
    st.stop()

try:
    image = Image.open(uploaded_file).convert("RGB")
except Exception as exc:
    st.error(f"Could not read the image: {exc}")
    st.stop()

model = load_model(model_name)

with st.spinner("Detecting objects..."):
    results = model.predict(
        source=image,
        conf=confidence,
        iou=iou,
        verbose=False,
    )

result = results[0]
annotated = result.plot()

# Convert BGR -> RGB because OpenCV/YOLO returns BGR arrays.
annotated_rgb = annotated[:, :, ::-1]

details_df = detection_dataframe(result)
total_objects = len(details_df)

if total_objects:
    counts = Counter(details_df["Object Type"])
    unique_types = len(counts)
    most_common_type, most_common_count = counts.most_common(1)[0]
else:
    counts = Counter()
    unique_types = 0
    most_common_type = "-"
    most_common_count = 0

col1, col2 = st.columns(2)

with col1:
    st.subheader("Original Image")
    st.image(image, use_container_width=True)

with col2:
    st.subheader("Detection Result")
    st.image(annotated_rgb, use_container_width=True)

st.divider()

st.subheader("📊 Detection Summary")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Objects", total_objects)
m2.metric("Different Types", unique_types)
m3.metric("Most Common Type", most_common_type)
m4.metric("Most Common Count", most_common_count)

st.divider()

st.subheader("📦 Objects by Type")

if counts:
    summary_df = (
        pd.DataFrame(
            [{"Object Type": name, "Count": count} for name, count in counts.items()]
        )
        .sort_values("Count", ascending=False)
        .reset_index(drop=True)
    )

    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    chart_df = summary_df.set_index("Object Type")
    st.bar_chart(chart_df["Count"])

    st.subheader("🔍 Individual Detections")
    st.dataframe(
        details_df.sort_values("Confidence", ascending=False).reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
    )

    # Download annotated image
    output_image = Image.fromarray(annotated_rgb)
    buffer = io.BytesIO()
    output_image.save(buffer, format="PNG")

    st.download_button(
        label="⬇️ Download Annotated Image",
        data=buffer.getvalue(),
        file_name="yolo_detection_result.png",
        mime="image/png",
    )

    # Download CSV summary
    csv_data = summary_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Object Summary CSV",
        data=csv_data,
        file_name="object_summary.csv",
        mime="text/csv",
    )
else:
    st.warning("No objects were detected with the current confidence threshold.")
    st.write("Try lowering the Confidence Threshold in the sidebar.")
