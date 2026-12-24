import urllib.request
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLOWorld

st.set_page_config(page_title="YOLO-World Live Stream", layout="wide")
st.title("YOLO-World Android IP Webcam Stream")

@st.cache_resource
def load_base_model(model_path: str):
    return YOLOWorld(model_path)

model = load_base_model("yolov8s-worldv2.pt")

# Sidebar settings
st.sidebar.header("Stream & Detection Settings")
base_url = st.sidebar.text_input(
    "IP Webcam Base URL",
    value="https://trycloudflare.com"
).rstrip("/")

custom_classes_input = st.sidebar.text_input(
    "Objects to Detect (comma-separated)",
    value="ceiling fan, fan, electric fan, person, chair"
)

# Update model classes dynamically when text input changes
target_classes = [c.strip() for c in custom_classes_input.split(",") if c.strip()]
if target_classes:
    model.set_classes(target_classes)

conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=1.00,
    value=0.15,
    step=0.05
)

run_stream = st.sidebar.checkbox("Start Live Feed", value=True)
frame_placeholder = st.empty()

if run_stream:
    shot_url = f"{base_url}/shot.jpg"
    try:
        while run_stream:
            req = urllib.request.urlopen(shot_url, timeout=5)
            img_array = np.asarray(bytearray(req.read()), dtype=np.uint8)
            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

            if frame is None:
                st.warning("Received empty frame. Retrying...")
                continue

            results = model(frame, conf=conf_threshold, verbose=False)
            annotated_frame = results[0].plot()

            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_frame, channels="RGB", width="stretch")

    except Exception as e:
        st.error(f"Could not fetch frame from `{shot_url}`.\n\n**Error details:** `{e}`")
else:
    st.info("Check **Start Live Feed** in the sidebar to begin streaming.")
