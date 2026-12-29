"""Evaluate the final intent model on the test set and save graphs in reports/."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

OUT = Path("reports")
OUT.mkdir(exist_ok=True)

df = pd.read_csv("dataset/combined_test.csv", encoding="utf-8-sig")
text_col = next((c for c in ("text", "utt", "utterance", "sentence") if c in df.columns), None)
label_col = next((c for c in ("intent", "label") if c in df.columns), None)
if not text_col or not label_col:
    raise SystemExit(f"Unknown column names: {list(df.columns)}")

vec = joblib.load("models/final_vectorizer.pkl")
model = joblib.load("models/final_model.pkl")
y_true = df[label_col].astype(str).to_numpy()
y_pred = model.predict(vec.transform(df[text_col].astype(str))).astype(str)

tamil = df[text_col].astype(str).str.contains("[\u0B80-\u0BFF]").to_numpy()
lines = [
    f"Test samples : {len(df)}",
    f"Correct      : {(y_true == y_pred).sum()}",
    f"Accuracy     : {accuracy_score(y_true, y_pred):.4f}",
    f"Macro F1     : {f1_score(y_true, y_pred, average='macro'):.4f}",
    f"Weighted F1  : {f1_score(y_true, y_pred, average='weighted'):.4f}",
]
for name, mask in (("Tamil", tamil), ("English", ~tamil)):
    if mask.any():
        lines.append(f"{name} accuracy: {accuracy_score(y_true[mask], y_pred[mask]):.4f} ({mask.sum()} samples)")
(OUT / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))

report = pd.DataFrame(classification_report(y_true, y_pred, output_dict=True, zero_division=0)).T
report.to_csv(OUT / "classification_report.csv")

labels = sorted(set(y_true) | set(y_pred))
cm = confusion_matrix(y_true, y_pred, labels=labels)

# 1. Confusion matrix, each row shown as a fraction
norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
plt.figure(figsize=(18, 16))
plt.imshow(norm, cmap="Blues", vmin=0, vmax=1)
plt.colorbar(shrink=0.7)
plt.xticks(range(len(labels)), labels, rotation=90, fontsize=7)
plt.yticks(range(len(labels)), labels, fontsize=7)
plt.xlabel("Predicted intent")
plt.ylabel("Actual intent")
plt.title("Confusion matrix (test set, row normalised)")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=200)
plt.close()

# 2. Most frequent mistakes
pairs = [(cm[i, j], f"{a} → {p}") for i, a in enumerate(labels)
         for j, p in enumerate(labels) if i != j and cm[i, j] > 0]
top = sorted(pairs, reverse=True)[:10]
if top:
    plt.figure(figsize=(10, 6))
    plt.barh([name for _, name in top][::-1], [n for n, _ in top][::-1])
    plt.xlabel("Number of test sentences")
    plt.title("Top confused intents (actual → predicted)")
    plt.tight_layout()
    plt.savefig(OUT / "top_confusions.png", dpi=200)
    plt.close()

# 3. Model comparison (validation accuracy from my earlier experiments)
models = ["LogReg unigram", "LogReg bigram", "Word SVM", "Char SVM C=0.3",
          "Char SVM C=0.5", "Char SVM C=1.0"]
scores = [70.68, 71.08, 75.01, 82.96, 83.52, 84.09]
plt.figure(figsize=(10, 5))
bars = plt.bar(models, scores)
plt.bar_label(bars, fmt="%.2f")
plt.ylim(0, 100)
plt.ylabel("Validation accuracy (%)")
plt.title("Model comparison")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(OUT / "model_comparison.png", dpi=200)
plt.close()

print(f"\nGraphs and tables saved in {OUT}/")