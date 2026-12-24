from ultralytics import YOLO

model = YOLO("yolo11n.pt")

# Automatically downloads the VisDrone traffic dataset and runs validation/inference
results = model.val(data="VisDrone.yaml")