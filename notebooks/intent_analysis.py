import pandas as pd
import matplotlib.pyplot as plt

ta = pd.read_json("dataset/raw/1.0/data/ta-IN.jsonl", lines=True)
print(ta["partition"].value_counts())

train = ta[ta["partition"] == "train"]
counts = train["intent"].value_counts()
print(counts)

plt.figure(figsize=(14, 6))
plt.bar(counts.index, counts.values)
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig("notebooks/intent_distribution.png")
print("Graph saved!")