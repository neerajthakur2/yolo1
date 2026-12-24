import threading
import time
import cv2
from flask import Flask, Response, render_template_string
from ultralytics import YOLO

# --- Configuration ---
CAMERA_SOURCE = "1"
ROTATION_OPTION = "None"
MODEL_SIZE = "yolo11s.pt"
CONF_THRESHOLD = 0.15
SELECTED_CLASSES = []
RECONNECT_DELAY = 2.0

app = Flask(__name__)
latest_frame = None
frame_lock = threading.Lock()


def connect_camera(source: str):
  if source.strip().isdigit():
    idx = int(source.strip())
    for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
      cap = cv2.VideoCapture(idx, backend)
      cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
      if cap.isOpened():
        ret, frame = cap.read()
        if ret and frame is not None:
          return cap
      cap.release()
    return None
  else:
    cap = cv2.VideoCapture(source.strip())
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap if cap.isOpened() else None


def yolo_worker():
  global latest_frame
  print(f"Loading model {MODEL_SIZE}...")
  model = YOLO(MODEL_SIZE)
  print("Model loaded! Starting background camera loop...")

  cap = None
  frame_num = 0
  failed_reads = 0

  while True:
    if cap is None or not cap.isOpened():
      cap = connect_camera(CAMERA_SOURCE)
      if cap is None:
        time.sleep(RECONNECT_DELAY)
        continue
      failed_reads = 0

    ret, frame = cap.read()
    if not ret or frame is None:
      failed_reads += 1
      if failed_reads >= 50:
        cap.release()
        cap = None
        failed_reads = 0
      time.sleep(0.02)
      continue

    failed_reads = 0
    frame_num += 1

    if ROTATION_OPTION == "90° Clockwise":
      frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif ROTATION_OPTION == "90° Counter-Clockwise":
      frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif ROTATION_OPTION == "180°":
      frame = cv2.rotate(frame, cv2.ROTATE_180)

    results = model.predict(
        frame,
        conf=CONF_THRESHOLD,
        imgsz=640,
        classes=SELECTED_CLASSES if SELECTED_CLASSES else None,
        verbose=False,
    )

    annotated_frame = results[0].plot()
    boxes = results[0].boxes
    count = len(boxes) if boxes is not None else 0

    cv2.putText(
        annotated_frame,
        f"Frame #{frame_num} | Objects: {count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )

    # Encode frame as JPEG for web streaming
    ret_jpg, buffer = cv2.imencode(
        ".jpg", annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 80]
    )
    if ret_jpg:
      with frame_lock:
        latest_frame = buffer.tobytes()


def generate_mjpeg():
  while True:
    with frame_lock:
      frame_bytes = latest_frame
    if frame_bytes is not None:
      yield (
          b"--frame\r\n"
          b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
      )
    time.sleep(0.03)  # Cap stream around ~30 FPS


@app.route("/")
def index():
  return render_template_string("""
        <html>
        <head><title>YOLO11 Live Stream</title></head>
        <body style="background:#111; color:#fff; text-align:center; font-family:sans-serif;">
            <h2>YOLO11 Live Feed</h2>
            <img src="/video_feed" style="max-width:95%; border:2px solid #00ff00;" />
        </body>
        </html>
    """)


@app.route("/video_feed")
def video_feed():
  return Response(
      generate_mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame"
  )


if __name__ == "__main__":
  threading.Thread(target=yolo_worker, daemon=True).start()
  app.run(host="0.0.0.0", port=5000, threaded=True)
