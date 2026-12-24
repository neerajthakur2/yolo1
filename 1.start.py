import urllib.request
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLOE

st.set_page_config(page_title="YOLOE Live Stream", layout="wide")
st.title("YOLOE Prompt-Free Live Stream")

@st.cache_resource
def load_model(model_path: str):
    return YOLOE(model_path)

# Prompt-free model: detects 4,500+ classes (including fans) without loading 572MB MobileCLIP
model = load_model("yoloe-11s-seg-pf.pt")

st.sidebar.header("Stream & Detection Settings")
base_url = st.sidebar.text_input(
    "IP Webcam Base URL",
    value="https://trycloudflare.com"
).rstrip("/")

conf_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=1.00,
    value=0.25,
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
            annotated_frame = results[0].plot(masks=False)

            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_frame, channels="RGB", width="stretch")

    except Exception as e:
        st.error(f"Could not fetch frame from `{shot_url}`.\n\n**Error details:** `{e}`")
else:
    st.info("Check **Start Live Feed** in the sidebar to begin streaming.")
