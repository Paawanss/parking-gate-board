from collections import defaultdict
from fiftyone.utils.huggingface import load_from_hub

dataset = load_from_hub("Voxel51/PKLot", max_samples=2400)
share = defaultdict(list)
paths = {}
for s in dataset:
    if s.source != "pucpr" or s.weather.label != "sunny":
        continue
    d = str(s.date)
    st = [p.occupancy_status for p in s.parking_spaces.polylines]
    occ, free = st.count("occupied"), st.count("not occupied")
    if occ + free > 50:
        share[d].append(occ / (occ + free))
    paths.setdefault(d, s.filepath)

for d in sorted(share):
    v = share[d]
    print(d, "images:", len(v), "occupied share min/max:", round(min(v), 2), round(max(v), 2))

for d in ["2012-10-30", "2012-11-07"]:
    print("OPEN THIS:", d, paths[d])