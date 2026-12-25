import json

path = "dataset/raw/1.0/data/ta-IN.jsonl"

count = 0

with open(path, "r", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)

        if row["partition"] == "train":
            print("Sentence:", row["utt"])
            print("Intent:", row["intent"])
            print("----------------------")

            count += 1

            if count == 5:
                break