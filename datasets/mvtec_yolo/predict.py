import os
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = "carpet"   # <-- đổi sang cable nếu cần

DATASET_DIR = os.path.join(BASE_DIR, DATASET)

model_path = os.path.join(
    DATASET_DIR,
    "runs",
    "weights",
    "best.pt"
)

print("Loading model from:", model_path)
model = YOLO(model_path)

results = model.predict(
    source=os.path.join(DATASET_DIR, "images", "val"),
    save=True,
    imgsz=640,
    conf=0.25,
    device="0",   # hoặc "0" nếu GPU
    project= DATASET_DIR,   # ⭐ LƯU VÀO CARPET
    name="predict",   # bên trong carpet/predict/
)

print("Done predict")
