import joblib

# Load TF-IDF vectorizer
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Load Linear SVM model
model = joblib.load("models/intent_classifier_svm.pkl")

# Test sentences
sentences = [
    "வெள்ளிக்கிழமை காலை ஒன்பது மணிக்கு என்னை எழுப்புங்கள்",
    "Wake me up at nine am on friday",
    "What is the weather today",
    "asdf qwerty"
]

# Convert sentences into TF-IDF features
X = vectorizer.transform(sentences)

# Predict intents
predictions = model.predict(X)

# Display results
for sentence, prediction in zip(sentences, predictions):
    print("\nSentence:", sentence)
    print("Predicted Intent:", prediction)



scores = model.decision_function(X)

for sentence, score in zip(sentences, scores):
    top3 = score.argsort()[-3:][::-1]

    print("\nSentence:", sentence)

    for i in top3:
        print(model.classes_[i], ":", score[i])    