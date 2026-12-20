import numpy as np
import cv2
from fiftyone.utils.huggingface import load_from_hub

TRAIN_DAYS = ["2012-09-11", "2012-09-12", "2012-09-13", "2012-09-14", "2012-09-15",
              "2012-09-16", "2012-09-20", "2012-09-21", "2012-09-28", "2012-09-29",
              "2012-10-09", "2012-10-15", "2012-10-17", "2012-11-11"]
VAL_DAYS = ["2012-09-19", "2012-11-20"]
TEST_DAYS = ["2012-09-17", "2012-09-18", "2012-10-27", "2012-10-29", "2012-11-10"]
PER_DAY = 6   # images per training day

dataset = load_from_hub("Voxel51/PKLot", max_samples=2400)
hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)

def feat(img):
    small = cv2.resize(img, (32, 32))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return hog.compute(gray).flatten()

by_day = {}
for s in dataset:
    if s.source == "pucpr" and s.weather.label == "sunny":
        by_day.setdefault(str(s.date), []).append(s)
for d in by_day:
    by_day[d].sort(key=lambda s: str(s.parking_timestamp))

def pick(days, per_day=None):
    chosen = []
    for d in days:
        imgs = by_day[d]
        if per_day:
            idx = [int(len(imgs) * (k + 0.5) / per_day) for k in range(per_day)]
            imgs = [imgs[i] for i in idx]
        chosen += imgs
    return chosen

splits = {"train": pick(TRAIN_DAYS, PER_DAY),
          "val": pick(VAL_DAYS),
          "test": pick(TEST_DAYS)}

out = {}
for name, samples in splits.items():
    X, y, day, ts, img_id, slot = [], [], [], [], [], []
    for s in samples:
        img = cv2.imread(s.filepath)
        h, w = img.shape[:2]
        for i, p in enumerate(s.parking_spaces.polylines):
            if p.occupancy_status not in ("occupied", "not occupied"):
                continue
            pts = np.array(p.points[0]) * [w, h]
            x1, y1 = pts.min(axis=0).astype(int)
            x2, y2 = pts.max(axis=0).astype(int)
            crop = img[max(y1, 0):y2, max(x1, 0):x2]
            if crop.size == 0:
                continue
            X.append(feat(crop))
            y.append(1 if p.occupancy_status == "occupied" else 0)
            day.append(str(s.date))
            ts.append(str(s.parking_timestamp))
            img_id.append(s.filepath.replace("\\", "/").split("/")[-1])
            slot.append(i)
    out[f"X_{name}"] = np.array(X, dtype=np.float32)
    out[f"y_{name}"] = np.array(y)
    out[f"day_{name}"] = np.array(day)
    out[f"ts_{name}"] = np.array(ts)
    out[f"img_{name}"] = np.array(img_id)
    out[f"slot_{name}"] = np.array(slot)
    yy = np.array(y)
    print(name, "images:", len(samples), " slots:", len(yy),
          " occupied share:", round(float(yy.mean()), 3))

np.savez_compressed("features.npz", **out)
print("saved features.npz")