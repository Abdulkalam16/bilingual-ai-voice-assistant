
import pandas as pd
import joblib

# Load validation dataset
df = pd.read_csv("dataset/combined_validation.csv")

# Load trained SVM model and TF-IDF vectorizer
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")
model = joblib.load("models/intent_classifier_svm.pkl")

# Convert validation sentences into TF-IDF features
X_val = vectorizer.transform(df["sentence"])

# Predict intents
predictions = model.predict(X_val)

# Store predictions
df["predicted_intent"] = predictions

# Select only incorrect predictions
wrong_predictions = df[
    df["intent"] != df["predicted_intent"]
]

print("Total validation samples:", len(df))
print("Total wrong predictions:", len(wrong_predictions))

# Display first 20 errors
print("\nFirst 20 misclassified sentences:\n")

for _, row in wrong_predictions.head(20).iterrows():
    print("Sentence:", row["sentence"])
    print("Actual Intent:", row["intent"])
    print("Predicted Intent:", row["predicted_intent"])
    print("-" * 60)

# Save SVM errors separately
wrong_predictions.to_csv(
    "dataset/svm_validation_errors.csv",
    index=False
)

print("\nSVM errors saved successfully!")