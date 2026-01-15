import os
import cv2
import shutil
import random
from tqdm import tqdm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MVTEC_ROOT = os.path.join(
    BASE_DIR, "..", "..",
    "mvtech_anomaly_detection", "carpet"
)

OUT_ROOT = BASE_DIR

# ===============================
# DEFECT CLASSES
# ===============================
DEFECTS = [
    "color",
    "cut",
    "hole",
    "metal_contamination",
    "thread"
]

DEFECT2ID = {name: idx for idx, name in enumerate(DEFECTS)}

TRAIN_RATIO = 0.8
MIN_AREA = 80
DILATE_KERNEL = 3
EPS_RATIO = 0.01   # polygon smoothing

random.seed(42)

# ===============================
# MASK → YOLO SEG
# ===============================
def mask_to_yolo(mask_path, label_path, class_id):
    mask = cv2.imread(mask_path, 0)
    h, w = mask.shape

    # clean mask
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (DILATE_KERNEL, DILATE_KERNEL)
    )
    mask = cv2.dilate(mask, kernel, 1)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    with open(label_path, "w") as f:
        for cnt in contours:
            if cv2.contourArea(cnt) < MIN_AREA:
                continue

            eps = EPS_RATIO * cv2.arcLength(cnt, True)
            cnt = cv2.approxPolyDP(cnt, eps, True)
            cnt = cnt.reshape(-1, 2)

            polygon = []
            for x, y in cnt:
                polygon.append(f"{x / w:.6f}")
                polygon.append(f"{y / h:.6f}")

            f.write(f"{class_id} " + " ".join(polygon) + "\n")


# ===============================
# LOAD ALL DEFECT IMAGES
# ===============================
def collect_defect_samples():
    samples = []

    for defect in DEFECTS:
        img_dir = os.path.join(MVTEC_ROOT, "test", defect)
        mask_dir = os.path.join(MVTEC_ROOT, "ground_truth", defect)
        class_id = DEFECT2ID[defect]

        for img in os.listdir(img_dir):
            if not img.endswith(".png"):
                continue

            samples.append({
                "img_path": os.path.join(img_dir, img),
                "mask_path": os.path.join(mask_dir, img.replace(".png", "_mask.png")),
                "name": f"{defect}_{img}",
                "class_id": class_id
            })

    return samples


# ===============================
# PROCESS GOOD IMAGES
# ===============================
def collect_good_samples():
    good_dir = os.path.join(MVTEC_ROOT, "train", "good")
    samples = []

    for img in os.listdir(good_dir):
        if img.endswith(".png"):
            samples.append({
                "img_path": os.path.join(good_dir, img),
                "mask_path": None,
                "name": f"good_{img}",
                "class_id": None
            })
    return samples


# ===============================
# MAIN PROCESS
# ===============================
def process_dataset():
    defect_samples = collect_defect_samples()
    good_samples = collect_good_samples()

    all_samples = defect_samples + good_samples
    random.shuffle(all_samples)

    split_idx = int(len(all_samples) * TRAIN_RATIO)
    splits = {
        "train": all_samples[:split_idx],
        "val": all_samples[split_idx:]
    }

    print(f"📦 Total samples: {len(all_samples)} "
          f"(defect={len(defect_samples)}, good={len(good_samples)})")

    for split, samples in splits.items():
        img_out = os.path.join(OUT_ROOT, "images", split)
        lbl_out = os.path.join(OUT_ROOT, "labels", split)

        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        for s in tqdm(samples):
            shutil.copy(s["img_path"], os.path.join(img_out, s["name"]))

            if s["mask_path"] is None:
                continue  # GOOD image → no label

            mask_to_yolo(
                s["mask_path"],
                os.path.join(lbl_out, s["name"].replace(".png", ".txt")),
                s["class_id"]
            )


# ===============================
if __name__ == "__main__":
    print("🚀 Convert MVTec Cable → YOLOv8 Seg (FINAL, GOOD + DEFECT)")
    process_dataset()
    print("✅ DONE")
