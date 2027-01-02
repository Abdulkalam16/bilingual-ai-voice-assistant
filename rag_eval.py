"""Run 50 questions through the offline RAG and save the results for marking."""
import csv
import time
from pathlib import Path

from src.rag.pipeline import NOT_FOUND, answer, get_rag_data
from src.rag.retriever import search

# (question, expected page). Page 0 means the answer is NOT in the PDF.
QUESTIONS = [
    ("How is machine learning different from writing if-else rules?", 1),
    ("What kind of data does reinforcement learning use?", 1),
    ("Name two unsupervised learning algorithms.", 1),
    ("How should missing numerical values be filled?", 1),
    ("What is the difference between standardization and normalization?", 1),
    ("When should one-hot encoding be used?", 1),
    ("How can data leakage be prevented?", 1),
    ("What does linear regression minimize?", 2),
    ("What happens if the learning rate is too large?", 2),
    ("How is RMSE different from MAE?", 2),
    ("What does an R2 score of 1.0 mean?", 2),
    ("Which function does logistic regression use to give a probability?", 2),
    ("What are support vectors?", 2),
    ("What is the effect of a small C value in SVM?", 3),
    ("Why is LinearSVC good for text classification?", 3),
    ("What is the kernel trick?", 3),
    ("What happens when K is very small in KNN?", 3),
    ("What assumption does Naive Bayes make?", 3),
    ("Does random forest use deep trees or shallow trees?", 3),
    ("How does gradient boosting build its trees?", 3),
    ("How do you choose K in K-Means?", 3),
    ("How is DBSCAN different from K-Means?", 3),
    ("What is PCA used for?", 3),
    ("What is underfitting?", 4),
    ("What is the difference between L1 and L2 regularization?", 4),
    ("How does k-fold cross-validation work?", 4),
    ("Why can accuracy be misleading?", 4),
    ("What is the formula for precision?", 4),
    ("What is recall?", 4),
    ("What is the difference between macro F1 and weighted F1?", 4),
    ("Why are character n-grams useful for Tamil?", 4),
    ("What does cosine similarity measure?", 4),
    ("How do neural networks learn?", 5),
    ("What does self-attention do in transformers?", 5),
    ("What is retrieval-augmented generation?", 5),
    ("What is a generative adversarial network?", 0),
    ("How does an LSTM work?", 0),
    ("What is the Apriori algorithm?", 0),
    ("Explain convolution layers in a CNN.", 0),
    ("What is the Adam optimizer learning rate by default?", 0),
    ("What is the price of a laptop?", 0),
    ("Who invented Python?", 0),
    ("What is the weather today?", 0),
    ("How do I make dosa batter?", 0),
    ("Who is the chief minister of Tamil Nadu?", 0),
    ("What is blockchain?", 0),
    ("How does a car engine work?", 0),
    ("What is the speed of light?", 0),
    ("Which team won the last IPL?", 0),
    ("What is my name?", 0),
]

model, chunks, vectors = get_rag_data()
if not chunks:
    raise SystemExit("Put the study guide PDF inside the 'documents' folder.")

rows = []
for number, (question, page) in enumerate(QUESTIONS, start=1):
    results = search(question, model, chunks, vectors)
    start = time.time()
    reply, _ = answer(question, model, chunks, vectors)
    seconds = time.time() - start
    found = reply != NOT_FOUND
    pages = [c["page"] for _, c in results]
    rows.append({
        "no": number, "question": question, "expected_page": page or "not in PDF",
        "top_score": round(results[0][0], 3), "retrieved_pages": " ".join(map(str, pages)),
        "page_found": ("yes" if page in pages else "no") if page else "",
        "answered": "yes" if found else "no",
        "seconds": round(seconds, 1), "answer": reply,
        "correct (mark y/n)": "",
    })
    print(f"{number:2}/50  {'answered' if found else 'not found':9}  {seconds:5.1f}s  {question}")

Path("reports").mkdir(exist_ok=True)
with open("reports/rag_eval.csv", "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

inside = [r for r in rows if r["expected_page"] != "not in PDF"]
outside = [r for r in rows if r["expected_page"] == "not in PDF"]
answered_times = [r["seconds"] for r in rows if r["answered"] == "yes"]
print(f"\nRight page in top 3 : {sum(r['page_found'] == 'yes' for r in inside)}/{len(inside)}")
print(f"Inside PDF, answered: {sum(r['answered'] == 'yes' for r in inside)}/{len(inside)}")
print(f"Outside PDF, refused: {sum(r['answered'] == 'no' for r in outside)}/{len(outside)}")
if answered_times:
    print(f"Average answer time : {sum(answered_times) / len(answered_times):.1f} s")
print("Saved reports/rag_eval.csv")