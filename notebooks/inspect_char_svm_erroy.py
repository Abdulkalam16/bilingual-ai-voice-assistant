
import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 1. Load validation dataset
val = pd.read_csv(
    "dataset/combined_validation.csv",
    encoding="utf-8-sig"
)

# 2. Load final saved model and vectorizer
vec = joblib.load("models/final_vectorizer.pkl")
model = joblib.load("models/final_model.pkl")

# 3. Convert validation sentences into TF-IDF features
X_val = vec.transform(val["sentence"])

# 4. Predict intents
pred = model.predict(X_val)

# 5. Create error analysis dataframe
results = val.copy()
results["predicted_intent"] = pred

errors = results[
    results["intent"] != results["predicted_intent"]
].copy()

# 6. Print overall results
print("Total validation samples:", len(val))
print("Correct predictions:", len(val) - len(errors))
print("Wrong predictions:", len(errors))
print("Accuracy:", round(accuracy_score(val["intent"], pred), 4))

# 7. Most common mistakes
print("\nTOP 20 CONFUSIONS:")

confusions = (
    errors.groupby(["intent", "predicted_intent"])
    .size()
    .sort_values(ascending=False)
)

print(confusions.head(20))

# 8. Class-wise performance
print("\nCLASSIFICATION REPORT:")
print(classification_report(val["intent"], pred, zero_division=0))

# 9. Save mistakes separately
errors.to_csv(
    "dataset/char_svm_validation_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nError analysis saved successfully!")
