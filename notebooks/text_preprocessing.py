import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

#load train csv
train=pd.read_csv("dataset/combined_train.csv")

#separate input(sentance) output(intent)
X_train=train["sentence"]
y_train=train["intent"]

# Create TF-IDF vectorizer
vectorizer = TfidfVectorizer(ngram_range=(1, 2))


#convert text into numerical

X_train_tfidf=vectorizer.fit_transform(X_train)

print("Original sentences:", len(X_train))
print("TF-IDF shape:", X_train_tfidf.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))





# Load validation dataset
val = pd.read_csv("dataset/combined_validation.csv")

# Convert validation sentences into TF-IDF
X_val_tfidf = vectorizer.transform(val["sentence"])

# Load test dataset
test = pd.read_csv("dataset/combined_test.csv")

# Convert test sentences into TF-IDF
X_test_tfidf = vectorizer.transform(test["sentence"])

print("Validation TF-IDF shape:", X_val_tfidf.shape)
print("Test TF-IDF shape:", X_test_tfidf.shape)



from scipy.sparse import save_npz
import joblib

# Save TF-IDF datasets
save_npz("dataset/X_train_tfidf.npz", X_train_tfidf)
save_npz("dataset/X_val_tfidf.npz", X_val_tfidf)
save_npz("dataset/X_test_tfidf.npz", X_test_tfidf)

# Save vocabulary and IDF information
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("TF-IDF data saved successfully!")