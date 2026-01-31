# Twitter Sentiment Analysis 🐦📊

A Machine Learning project that predicts whether a tweet expresses **Positive** or **Negative** sentiment using **Natural Language Processing (NLP)** and **Logistic Regression**.  
The trained model is deployed using a **Flask web application**.

---

## 📌 Project Description

This project uses the **Sentiment140 dataset** (1.6 million tweets) to train a sentiment classification model.  
Tweets are preprocessed using NLP techniques, converted into numerical features using **TF-IDF with n-grams**, and classified using **Logistic Regression**.

A simple web interface allows users to enter a tweet and instantly see the predicted sentiment.

---

## 🚀 Features

- Text cleaning & preprocessing  
- Stopword removal with negation handling  
- Stemming using Porter Stemmer  
- TF-IDF Vectorization with unigrams & bigrams  
- Logistic Regression classifier  
- Flask-based web interface  
- Model saving & loading using Pickle  

---

## 🧠 Technologies Used

- Python  
- NumPy, Pandas  
- NLTK  
- Scikit-learn  
- Flask  
- HTML & CSS  

---

## 📂 Project Structure

```
twitter_sentiment_analysis/
│
├── app.py
├── src/
│   └── train.py
│
├── model/
│   ├── model.pkl
│   └── vectorizer.pkl
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 📊 Dataset

- **Sentiment140 Dataset**
- 1.6 million tweets
- Labels:
  - `0` → Negative
  - `1` → Positive

⚠️ Dataset is not included in this repository due to size constraints.
Please download it manually and place the CSV file inside a `data/` folder before training the model.


### 🔗 Dataset Source

The dataset used in this project is **Sentiment140**, available publicly on Kaggle:

👉 https://www.kaggle.com/datasets/kazanova/sentiment140

---

## ⚙️ How to Run the Project

### 1️⃣ Create and activate virtual environment

```
python -m venv venv
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
venv\Scripts\Activate.ps1
```

---

### 2️⃣ Install dependencies

```
pip install -r requirements.txt
```

---

### 3️⃣ Train the model

```
python src/train.py
```

This generates:
- `model/model.pkl`
- `model/vectorizer.pkl`

---

### 4️⃣ Run Flask app

```
python app.py
```

Open in browser:

```
http://127.0.0.1:5000
```

---

## 🧪 Sample Prediction

| Tweet | Prediction |
|------|------------|
| I do not like this product | ❌ Negative |
| This movie is amazing! | ✅ Positive |

---

## 📈 Model Performance

- Training Accuracy: ~85%
- Testing Accuracy: ~80%

---

## 🔒 Notes

- Dataset, virtual environment, and trained models are ignored using `.gitignore`
- Models can be regenerated anytime by running `train.py`

---

## 👤 Author

**Sasikamal Sarepalli**  
Machine Learning Enthusiast  

---

## ⭐ Acknowledgement

- Sentiment140 Dataset  
- NLTK, Scikit-learn, Flask
