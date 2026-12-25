import joblib

_vec = joblib.load("models/final_vectorizer.pkl")
_model = joblib.load("models/final_model.pkl")

def predict_intent(text):
    # Convert input sentence into TF-IDF features
    X = _vec.transform([text])

    # Get decision scores for all intent classes
    scores = _model.decision_function(X)[0]

    # Find the class with the highest score
    best = scores.argmax()
    top_score = float(scores[best])

    # Rejection threshold
    THRESHOLD = 0.2

        # Reject low-scoring predictions
    if top_score < THRESHOLD:
        return "unknown", top_score

    # Return predicted intent and decision score
    return _model.classes_[best], top_score

# Test the intent classifier
if __name__ == "__main__":

    tests = [
        "Wake me up at nine am on friday",
        "What is the weather today",
        "ஒலியை பெருக்கு",
        "asdf qwerty"
    ]

    for sentence in tests:
        intent, score = predict_intent(sentence)
        print(f"Sentence: {sentence}")
        print(f"Predicted Intent: {intent}")
        print(f"Decision Score: {score:.4f}")
        print("-" * 40)
