
import pandas as pd

errors = pd.read_csv(
    "dataset/char_svm_validation_errors.csv",
    encoding="utf-8-sig"
)

# Focus on general_quirky mistakes
selected = errors[
    (errors["intent"] == "general_quirky") |
    (errors["predicted_intent"] == "general_quirky")
]

print("Total selected errors:", len(selected))

print("\nGENERAL QUIRKY ERROR EXAMPLES:\n")

for _, row in selected.head(40).iterrows():
    print("Sentence:", row["sentence"])
    print("Actual:", row["intent"])
    print("Predicted:", row["predicted_intent"])
    print("-" * 60)
