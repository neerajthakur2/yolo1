import time
import cv2
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="YOLO11 Android Camera Feed", layout="wide")
st.title("YOLO11 Live Android Camera Feed")

TRAFFIC_CLASSES = {
    0: "Person",
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
    9: "Traffic Light",
}


@st.cache_resource
def load_model(model_name: str):
  return YOLO(model_name)


# Sidebar controls
st.sidebar.header("Camera & Model Configuration")
camera_source = st.sidebar.text_input(
    "Android Camera Index (0, 1, 2) or IP URL",
    value="1",
)

rotation_option = st.sidebar.selectbox(
    "Rotate Camera Frame (Fix Sideways Phone Video)",
    ["None", "90° Clockwise", "90° Counter-Clockwise", "180°"],
)

model_size = st.sidebar.selectbox(
    "YOLO11 Model", ["yolo11s.pt", "yolo11m.pt", "yolo11n.pt"]
)
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.05, 1.0, 0.15, 0.05)

selected_classes = st.sidebar.multiselect(
    "Filter Classes (Leave empty for ALL 80 objects)",
    options=list(TRAFFIC_CLASSES.keys()),
    default=[],
    format_func=lambda x: TRAFFIC_CLASSES[x],
)

run_stream = st.sidebar.toggle("Start Feed", value=True)
frame_placeholder = st.empty()
stats_placeholder = st.sidebar.empty()
debug_placeholder = st.sidebar.empty()

if run_stream:
  if camera_source.strip().isdigit():
    cap = cv2.VideoCapture(int(camera_source.strip()), cv2.CAP_DSHOW)
  else:
    cap = cv2.VideoCapture(camera_source.strip())

  cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

  if not cap.isOpened():
    st.error(
        f"Cannot connect to `{camera_source}`. Try index `0`, `1`, or `2`."
    )
  else:
    ret, first_frame = False, None
    for _ in range(30):
      ret, first_frame = cap.read()
      if ret and first_frame is not None and first_frame.mean() > 5:
        break
      time.sleep(0.1)

    if not ret or first_frame is None:
      st.error(
          "Connected to camera, but frames are blank/black. Unlock your"
          " Android phone or try IP Webcam over Wi-Fi."
      )
      cap.release()
      st.stop()

    model = load_model(model_size)
    frame_num = 0

    try:
      while run_stream:
        ret, frame = cap.read()
        if not ret or frame is None:
          time.sleep(0.1)
          continue

        frame_num += 1

        # Apply rotation if Phone Link sends sideways video
        if rotation_option == "90° Clockwise":
          frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rotation_option == "90° Counter-Clockwise":
          frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif rotation_option == "180°":
          frame = cv2.rotate(frame, cv2.ROTATE_180)

        results = model.predict(
            frame,
            conf=conf_threshold,
            imgsz=960,
            classes=selected_classes if selected_classes else None,
            verbose=False,
        )

        annotated_frame = results[0].plot()
        rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

        frame_placeholder.image(
            rgb_frame,
            caption=f"Live Feed ({frame.shape[1]}x{frame.shape[0]})",
            width="stretch",
        )

        boxes = results[0].boxes
        count = len(boxes) if boxes is not None else 0
        detected_names = (
            [model.names[int(c)] for c in boxes.cls] if count > 0 else ["None"]
        )

        stats_placeholder.metric("Objects Detected", count)
        debug_placeholder.caption(
            f"Frame #{frame_num} | Detected: {', '.join(detected_names)}"
        )
    finally:
      cap.release()
