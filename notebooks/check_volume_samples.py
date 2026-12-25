
import pandas as pd

train = pd.read_csv(
    "dataset/combined_train.csv",
    encoding="utf-8-sig"
)

for intent in ["audio_volume_up", "audio_volume_down", "audio_volume_mute"]:
    samples = train[train["intent"] == intent]

    print(f"\n{'=' * 20} {intent} {'=' * 20}")

    tamil_samples = samples[
        samples["sentence"].str.contains(
            "[\u0B80-\u0BFF]", na=False
        )
    ]

    print("Total samples:", len(samples))
    print("Tamil samples:", len(tamil_samples))

    for sentence in tamil_samples["sentence"].head(15):
        print("-", sentence)