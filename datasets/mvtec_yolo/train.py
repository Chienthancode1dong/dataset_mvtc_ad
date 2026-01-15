import os
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def main():
    model = YOLO("yolov8n-seg.pt")

    data_yaml = os.path.join(BASE_DIR, "mvtec.yaml")

    carpet_dir = os.path.join(BASE_DIR, "carpet")

    model.train(
       
        data=data_yaml,
        epochs=10,
        imgsz=640,
        batch=4,
        optimizer="AdamW",
        lr0=0.001,
        workers=4,
        device="0",
        project=carpet_dir,   # ⭐ LƯU VÀO CARPET
        name="runs",          # bên trong carpet/runs/
       
    )

if __name__ == "__main__":
    main()
