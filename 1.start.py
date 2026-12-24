import cv2
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="YOLO11 Live Stream", layout="wide")
st.title("YOLO11 Android IP Webcam Stream")

# Cache the model so it only loads once
@st.cache_resource
def load_model(model_path: str):
    return YOLO(model_path)

model = load_model("yolo11n.pt")

# Sidebar settings
st.sidebar.header("Stream Settings")
stream_url = st.sidebar.text_input(
    "IP Webcam URL", 
    value="https://burns-thunder-girls-panel.trycloudflare.com/video "
)
conf_threshold = st.sidebar.slider(
    "Confidence Threshold", 
    min_value=0.10, 
    max_value=1.00, 
    value=0.25, 
    step=0.05
)

# Start/Stop controls
run_stream = st.sidebar.checkbox("Start Live Feed", value=True)

# Placeholder for video frames
frame_placeholder = st.empty()

if run_stream:
    cap = cv2.VideoCapture(stream_url)
    
    if not cap.isOpened():
        st.error(f"Could not open video stream at `{stream_url}`. Make sure the IP Webcam server and Cloudflare Tunnel are running.")
    else:
        try:
            while run_stream:
                ret, frame = cap.read()
                if not ret:
                    st.warning("Frame grab failed or stream ended.")
                    break

                # Run YOLO inference
                results = model(frame, conf=conf_threshold, verbose=False)
                annotated_frame = results[0].plot()

                # Convert BGR (OpenCV) to RGB (Streamlit)
                rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                
                # Display updated frame
                frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)
        finally:
            cap.release()
else:
    st.info("Check **Start Live Feed** in the sidebar to begin streaming.")
