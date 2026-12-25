import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

train = pd.read_csv("dataset/combined_train.csv", encoding="utf-8-sig")
val = pd.read_csv("dataset/combined_validation.csv", encoding="utf-8-sig")

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5))
X_train = vec.fit_transform(train["sentence"])
X_val = vec.transform(val["sentence"])

for C in [1.0, 1.5, 2.0, 3.0]:
    model = LinearSVC(C=C)
    model.fit(X_train, train["intent"])
    pred = model.predict(X_val)
    print(f"C={C}  Accuracy: {accuracy_score(val['intent'], pred):.4f}  "
          f"Macro F1: {f1_score(val['intent'], pred, average='macro'):.4f}")

    is_tamil = val["sentence"].str.contains("[\u0B80-\u0BFF]")
    print("   Tamil:", round(accuracy_score(val["intent"][is_tamil], pred[is_tamil]), 4),
          " English:", round(accuracy_score(val["intent"][~is_tamil], pred[~is_tamil]), 4))