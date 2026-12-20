from collections import Counter
from fiftyone.utils.huggingface import load_from_hub

dataset = load_from_hub("Voxel51/PKLot", max_samples=2400)
rows = {}
for s in dataset:
    if s.source != "pucpr" or s.weather.label != "sunny":
        continue
    d = str(s.date)
    r = rows.setdefault(d, {"imgs": 0, "polys": 0, "status": Counter()})
    r["imgs"] += 1
    polys = s.parking_spaces.polylines if s.parking_spaces else []
    r["polys"] += len(polys)
    for p in polys:
        r["status"][str(p.occupancy_status)] += 1

for d in sorted(rows):
    r = rows[d]
    print(d, "images:", r["imgs"], "per image:", round(r["polys"] / r["imgs"], 1), dict(r["status"]))