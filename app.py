from flask import Flask, render_template, request
import pickle
import re
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

app = Flask(__name__)

# Load model and vectorizer
model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))


# Load stopwords
stop_words = set(stopwords.words("english"))

# Load negation words (same logic as training)
negation_words = {
    word for word in stop_words
    if ("n't" in word) or (word in ["no", "not", "nor"])
}

ps = PorterStemmer()

# Preprocessing function EXACTLY SAME AS TRAINING
def preprocess_text(text):
    text = re.sub('[^a-zA-Z]', ' ', str(text))
    text = text.lower().split()

    text = [
        ps.stem(word)
        for word in text
        if (word not in stop_words) or (word in negation_words)
    ]

    return " ".join(text)

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""
    tweet = ""

    if request.method == "POST":
        tweet = request.form["tweet"]

        cleaned = preprocess_text(tweet)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]

        result = "Positive 😀" if prediction == 1 else "Negative 😞"

    return render_template("index.html", result=result, tweet=tweet)

if __name__ == "__main__":
    app.run(debug=True)
