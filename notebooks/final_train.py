import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

train = pd.read_csv("dataset/combined_train.csv", encoding="utf-8-sig")
val = pd.read_csv("dataset/combined_validation.csv", encoding="utf-8-sig")
test = pd.read_csv("dataset/combined_test.csv", encoding="utf-8-sig")

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
X_train = vec.fit_transform(train["sentence"])

model = LinearSVC(C=1.0)
model.fit(X_train, train["intent"])

# Validation check (84.09% varanum)
pv = model.predict(vec.transform(val["sentence"]))
print("Validation accuracy:", round(accuracy_score(val["intent"], pv), 4))

# Test: idhu final honest score
pt = model.predict(vec.transform(test["sentence"]))
print("TEST accuracy:", round(accuracy_score(test["intent"], pt), 4))
print("TEST macro F1:", round(f1_score(test["intent"], pt, average="macro"), 4))

is_tamil = test["sentence"].str.contains("[\u0B80-\u0BFF]")
print("TEST Tamil:  ", round(accuracy_score(test["intent"][is_tamil], pt[is_tamil]), 4))
print("TEST English:", round(accuracy_score(test["intent"][~is_tamil], pt[~is_tamil]), 4))

joblib.dump(vec, "models/final_vectorizer.pkl")
joblib.dump(model, "models/final_model.pkl")



print("TEST weighted F1:", round(f1_score(test["intent"], pt, average="weighted"), 4))
print("Saved!")