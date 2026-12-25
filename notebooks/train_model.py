import pandas as pd

from scipy.sparse import load_npz
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score

from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Load training labels
train = pd.read_csv("dataset/combined_train.csv")
y_train = train["intent"]

# Load validation labels
val = pd.read_csv("dataset/combined_validation.csv")
y_val = val["intent"]

# Load test labels
test = pd.read_csv("dataset/combined_test.csv")
y_test = test["intent"]

# Load already converted TF-IDF data
X_train_tfidf = load_npz("dataset/X_train_tfidf.npz")
X_val_tfidf = load_npz("dataset/X_val_tfidf.npz")
X_test_tfidf = load_npz("dataset/X_test_tfidf.npz")

print("Training data:", X_train_tfidf.shape, len(y_train))
print("Validation data:", X_val_tfidf.shape, len(y_val))
print("Test data:", X_test_tfidf.shape, len(y_test))



# Create Logistic Regression model
model = LinearSVC(max_iter=1000)

print("Model created successfully!")



# Train the model
model.fit(X_train_tfidf, y_train)

print("Model training completed!")


# Predict validation data
y_val_pred = model.predict(X_val_tfidf)

# Calculate validation accuracy
val_accuracy = accuracy_score(y_val, y_val_pred)

print("Validation Accuracy:", val_accuracy)
print("Validation Accuracy (%):", val_accuracy * 100)

print(classification_report(y_val, y_val_pred))

#confusion matrix

cm = confusion_matrix(y_val, y_val_pred, labels=model.classes_)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)
fig, ax = plt.subplots(figsize=(18, 18))
display.plot(ax=ax,xticks_rotation=90, values_format='d')
plt.title("Confusion Matrix - Validation Data")
plt.tight_layout()
plt.show()


confusions = []

for i in range(len(model.classes_)):
    for j in range(len(model.classes_)):

        if i != j and cm[i, j] > 0:
            confusions.append((
                cm[i, j],
                model.classes_[i],
                model.classes_[j]
            ))

confusions.sort(reverse=True)

print("\nTop 10 Confusions:")

for count, actual, predicted in confusions[:10]:
    print(f"Actual: {actual} | Predicted: {predicted} | Count: {count}")



    results = pd.DataFrame({
    "Actual": y_val,
    "Predicted": y_val_pred,
    "Sentence": val["sentence"]
})

wrong = results[
    (results["Actual"] == "general_quirky") &
    (results["Actual"] != results["Predicted"])
]

wrong.to_csv(
    "dataset/general_quirky_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Wrong predictions saved:", len(wrong))

#modal save............................

import joblib

joblib.dump(model, "models/intent_classifier.pkl")

print("Model saved successfully!")