import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

d = np.load("features.npz")
model = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)
model.fit(d["X_train"], d["y_train"])
joblib.dump(model, "model.joblib")

for name in ["val", "test"]:
    X, y, days = d[f"X_{name}"], d[f"y_{name}"], d[f"day_{name}"]
    p = model.predict_proba(X)[:, 1]          # chance the slot is occupied
    pred = (p >= 0.5).astype(int)

    print(f"\n=== {name}: {len(y)} slots ===")
    print("always guess the bigger class:", round(max(y.mean(), 1 - y.mean()), 3))
    print("model accuracy:", round((pred == y).mean(), 3))
    print(confusion_matrix(y, pred))

    print("per day:")
    for day in sorted(set(days)):
        m = days == day
        print(" ", day, "slots", int(m.sum()),
              "occupied share", round(float(y[m].mean()), 2),
              "accuracy", round(float((pred[m] == y[m]).mean()), 3))

    print("thresholds (lower = says 'occupied' more often):")
    for t in [0.5, 0.3, 0.2, 0.1]:
        pr = (p >= t).astype(int)
        occ_free = int(((y == 1) & (pr == 0)).sum())
        free_occ = int(((y == 0) & (pr == 1)).sum())
        print(" ", t, "accuracy", round(float((pr == y).mean()), 3),
              "occupied called free:", occ_free,
              "empty called occupied:", free_occ)