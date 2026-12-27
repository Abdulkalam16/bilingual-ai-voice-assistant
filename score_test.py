from src.rag.retriever import build_index, load_model, search

model = load_model()
chunks, vectors = build_index(model)

inside = ["What is overfitting?", "What is TF-IDF?", "What is a confusion matrix?",
          "What is supervised learning?", "How does a random forest work?"]
outside = ["Who won the cricket world cup?", "What is the capital of India?",
           "How to make biryani?", "Who is the Prime Minister?", "india"]

for label, questions in (("IN", inside), ("OUT", outside)):
    for q in questions:
        score, c = search(q, model, chunks, vectors)[0]
        print(f"{label:3} {score:.3f} page {c['page']}  {q}")
