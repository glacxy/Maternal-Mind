from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)
CORS(app)

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    review = data.get("review", "")
    cleaned = clean_text(review)
    vec = vectorizer.transform([cleaned])
    pred = int(model.predict(vec)[0])
    label = "Positive" if pred == 1 else "Negative"
    return jsonify({"prediction": pred, "label": label})

if __name__ == "__main__":
    app.run(port=5000)
