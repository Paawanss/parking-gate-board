import json
import os
import shutil
import numpy as np
import cv2
import joblib
from sklearn.cluster import KMeans
from fiftyone.utils.huggingface import load_from_hub

DEMO_DAY = "2012-10-29"
THRESHOLD = 0.3     # chosen on validation days
BLOCKS = 5

model = joblib.load("model.joblib")
hog = cv2.HOGDescriptor((32, 32), (16, 16), (8, 8), (8, 8), 9)

def feat(img):
    small = cv2.resize(img, (32, 32))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return hog.compute(gray).flatten()

dataset = load_from_hub("Voxel51/PKLot", max_samples=2400)
samples = [s for s in dataset
           if s.source == "pucpr" and s.weather.label == "sunny"
           and str(s.date) == DEMO_DAY]
samples.sort(key=lambda s: str(s.parking_timestamp))
os.makedirs("demo_images", exist_ok=True)

frames = []
for s in samples:
    img = cv2.imread(s.filepath)
    h, w = img.shape[:2]
    slots, feats = [], []
    for p in s.parking_spaces.polylines:
        pts = np.array(p.points[0]) * [w, h]
        x1, y1 = pts.min(axis=0).astype(int)
        x2, y2 = pts.max(axis=0).astype(int)
        crop = img[max(y1, 0):y2, max(x1, 0):x2]
        if crop.size == 0:
            continue
        feats.append(feat(crop))
        slots.append({"pts": pts.round(1).tolist(),
                      "cx": float(pts[:, 0].mean()), "cy": float(pts[:, 1].mean()),
                      "truth": {"occupied": 1, "not occupied": 0}.get(p.occupancy_status)})
    prob = model.predict_proba(np.array(feats, dtype=np.float32))[:, 1]
    for sl, pr in zip(slots, prob):
        sl["p_occ"] = round(float(pr), 3)
        sl["free"] = bool(pr < THRESHOLD)

    # group slots into blocks (rows) and number them left to right
    km = KMeans(n_clusters=BLOCKS, n_init=10, random_state=0).fit(
        np.array([[sl["cy"]] for sl in slots]))
    order = np.argsort(km.cluster_centers_.ravel())
    rank = {int(order[i]): i for i in range(BLOCKS)}
    groups = {}
    for sl, lab in zip(slots, km.labels_):
        sl["block"] = chr(65 + rank[int(lab)])
        groups.setdefault(sl["block"], []).append(sl)
    for lst in groups.values():
        lst.sort(key=lambda t: t["cx"])
        for n, sl in enumerate(lst, start=1):
            sl["num"] = n

    name = os.path.basename(s.filepath)
    shutil.copy(s.filepath, f"demo_images/{name}")
    labelled = [sl for sl in slots if sl["truth"] is not None]
    frames.append({
        "time": str(s.parking_timestamp),
        "image": f"demo_images/{name}",
        "slots": slots,
        "pred_free_all": sum(sl["free"] for sl in slots),
        "pred_free_lab": sum(sl["free"] for sl in labelled),
        "true_free_lab": sum(sl["truth"] == 0 for sl in labelled),
        "n_labelled": len(labelled),
    })

with open("replay.json", "w") as f:
    json.dump(frames, f)

err = [abs(fr["pred_free_lab"] - fr["true_free_lab"]) for fr in frames]
worst = int(np.argmax(err))
print("frames:", len(frames), " first:", frames[0]["time"], " last:", frames[-1]["time"])
print("free count error (labelled slots): mean", round(float(np.mean(err)), 2),
      " max", max(err), " at", frames[worst]["time"])
print("saved replay.json and", len(frames), "images in demo_images")