import json
import cv2
import numpy as np

frames = json.load(open("replay.json"))
err = [abs(f["pred_free_lab"] - f["true_free_lab"]) for f in frames]
worst = list(np.argsort(err)[::-1][:5])

def brightness(img, pts):
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.array(pts, np.int32)], 255)
    return float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[mask > 0].mean())

wrong_b, right_b = [], []
for k in worst:
    f = frames[k]
    img = cv2.imread(f["image"])
    out = img.copy()
    taken_shown_free = free_shown_occ = 0
    for sl in f["slots"]:
        if sl["truth"] is None:
            continue
        pred_occ = not sl["free"]
        truth_occ = sl["truth"] == 1
        b = brightness(img, sl["pts"])
        if pred_occ == truth_occ:
            right_b.append(b)
            continue
        wrong_b.append(b)
        if truth_occ:
            taken_shown_free += 1
            color = (0, 255, 255)    # yellow
        else:
            free_shown_occ += 1
            color = (255, 0, 0)      # blue
        cv2.polylines(out, [np.array(sl["pts"], np.int32)], True, color, 4)
    print(f["time"], "error", err[k],
          "| taken but shown free (yellow):", taken_shown_free,
          "| free but shown occupied (blue):", free_shown_occ)
    cv2.imwrite("worst_" + f["time"][11:16].replace(":", "") + ".jpg", out)

print("average brightness 0-255: wrong slots", round(float(np.mean(wrong_b)), 1),
      "| right slots", round(float(np.mean(right_b)), 1))