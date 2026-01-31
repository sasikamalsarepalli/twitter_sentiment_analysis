# -*- coding: utf-8 -*-
"""Twitter Sentiment Analysis (Final Version with Negation Handling + Ngrams)"""

import numpy as np
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle
import os

# -----------------------------------
# 0️⃣ Download NLTK stopwords
# -----------------------------------
nltk.download("stopwords")

# Load stopwords + stemmer
stop_words = set(stopwords.words("english"))
porter_stem = PorterStemmer()

# Build NEGATION word set
negation_words = {
    word for word in stop_words
    if ("n't" in word) or (word in ["no", "not", "nor"])
}

print("Negation words used:", negation_words)

# -----------------------------------
# 1️⃣ Load Dataset
# -----------------------------------
column_names = ["target", "id", "date", "flag", "user", "text"]

twitter_data = pd.read_csv(
    "data/training.1600000.processed.noemoticon.csv",
    names=column_names,
    encoding="ISO-8859-1"
)

print("Dataset loaded:", twitter_data.shape)

# Convert target 4 → 1
twitter_data.replace({"target": {4: 1}}, inplace=True)

print("Label counts:")
print(twitter_data["target"].value_counts())

# -----------------------------------
# 2️⃣ Preprocessing Function
# -----------------------------------
def preprocess_text(content):
    content = re.sub("[^a-zA-Z]", " ", str(content))
    content = content.lower().split()
    content = [
        porter_stem.stem(word)
        for word in content
        if (word not in stop_words) or (word in negation_words)
    ]
    return " ".join(content)

print("Applying preprocessing... (takes time)")
twitter_data["clean_text"] = twitter_data["text"].apply(preprocess_text)

print("Sample cleaned text:")
print(twitter_data[["text", "clean_text"]].head())

# -----------------------------------
# 3️⃣ Split Data
# -----------------------------------
X = twitter_data["clean_text"].values
Y = twitter_data["target"].values

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.20, stratify=Y, random_state=2
)

print("Train samples:", len(X_train))
print("Test samples:", len(X_test))

# -----------------------------------
# 4️⃣ TF-IDF Vectorization (NGRAMS)
# -----------------------------------
vectorizer = TfidfVectorizer(ngram_range=(1, 2))

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# -----------------------------------
# 5️⃣ Train Logistic Regression Model
# -----------------------------------
model = LogisticRegression(max_iter=2000)
model.fit(X_train, Y_train)

# -----------------------------------
# 6️⃣ Evaluate Model
# -----------------------------------
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

train_acc = accuracy_score(Y_train, train_pred)
test_acc = accuracy_score(Y_test, test_pred)

print("\nTraining Accuracy:", round(train_acc * 100, 2), "%")
print("Testing Accuracy: ", round(test_acc * 100, 2), "%\n")

# -----------------------------------
# 7️⃣ Save MODEL & VECTORIZER
# -----------------------------------
os.makedirs("model", exist_ok=True)

with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("Saved: model/model.pkl and model/vectorizer.pkl")

# -----------------------------------
# 8️⃣ Test Prediction Example
# -----------------------------------
example_idx = 200
example = X_test[example_idx]

pred = model.predict(example)[0]
print("Sample Prediction:")
print("Actual:", Y_test[example_idx])
print("Predicted:", pred)
print("Sentiment:", "Positive" if pred == 1 else "Negative")
