"""Write an answer from the retrieved chunks using a local Ollama model."""
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
LLM_MODEL = "qwen2.5:3b"
NOT_FOUND = "Information not found in uploaded documents."


def build_prompt(question, chunks):
    context = "\n\n".join(c["text"] for c in chunks)
    return (
        "Answer the question using ONLY the context below. "
        "Keep it short, in 2 to 4 sentences. "
        f"If the context does not contain the answer, reply exactly: {NOT_FOUND}\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )


def generate_answer(question, chunks):
    response = requests.post(
        OLLAMA_URL,
        json={"model": LLM_MODEL, "prompt": build_prompt(question, chunks),
              "stream": False, "options": {"temperature": 0, "num_ctx": 4096}},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["response"].strip()