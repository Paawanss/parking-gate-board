from collections import Counter
from fiftyone.utils.huggingface import load_from_hub

dataset = load_from_hub("Voxel51/PKLot", max_samples=2400)

print(Counter((s.source, s.weather.label) for s in dataset))

days = Counter(str(s.date) for s in dataset
               if s.source == "pucpr" and s.weather.label == "sunny")
for d, n in sorted(days.items()):
    print(d, n)
print("PUCPR sunny days:", len(days), " images:", sum(days.values()))