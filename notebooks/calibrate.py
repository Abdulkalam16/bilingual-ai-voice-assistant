import numpy as np
import pandas as pd
import joblib

vec = joblib.load("models/final_vectorizer.pkl")
model = joblib.load("models/final_model.pkl")

val = pd.read_csv("dataset/combined_validation.csv", encoding="utf-8-sig")
scores = model.decision_function(vec.transform(val["sentence"]))

top2 = np.sort(scores, axis=1)[:, -2:]
val["top_score"] = top2[:, 1]
val["margin"] = top2[:, 1] - top2[:, 0]   # 1st vs 2nd gap
val["predicted"] = model.classes_[scores.argmax(axis=1)]
val["correct"] = val["predicted"] == val["intent"]

print("Average top score  correct:", round(val[val.correct].top_score.mean(), 3),
      " wrong:", round(val[~val.correct].top_score.mean(), 3))
print("Average margin     correct:", round(val[val.correct].margin.mean(), 3),
      " wrong:", round(val[~val.correct].margin.mean(), 3))

print("\nThreshold on top_score:")
print("thr    coverage   accuracy_on_accepted")
for t in [-0.5, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    acc = val[val.top_score >= t]
    print(f"{t:5.1f}  {len(acc)/len(val):8.1%}   {acc.correct.mean():8.1%}")


    print("\nThreshold on margin:")
print("thr    coverage   accuracy_on_accepted")

for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]:
    acc = val[val.margin >= t]

    print(
        f"{t:5.1f}  "
        f"{len(acc)/len(val):8.1%}   "
        f"{acc.correct.mean():8.1%}"
    )