from ultralytics import YOLO

model = YOLO("yolov8m.pt")

model.train(
    data="data.yaml",
    epochs=60,
    imgsz=640,
    batch=16,
    device=0,      # GPU
    workers=0      # Windows
)
