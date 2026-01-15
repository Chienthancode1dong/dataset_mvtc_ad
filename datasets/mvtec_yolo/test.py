from ultralytics import YOLO
import os
import cv2
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET = "cable"   # <-- đổi sang cable nếu cần

DATASET_DIR = os.path.join(BASE_DIR, DATASET)

model_path = os.path.join(
    DATASET_DIR,
    "runs",
    "segment",
    "weights",
    "best.pt"
)

model = YOLO(model_path)
results = model(
    source="D:/study hard/python/dataset_mvtc_ad/mvtech_anomaly_detection/cable/test/cable_swap/009.png",
    conf=0.25,
    save=True,   # ❌ không lưu
         # ✅ hiện ảnh
    project="tests",
    
)

cv2.waitKey(0)
cv2.destroyAllWindows()
