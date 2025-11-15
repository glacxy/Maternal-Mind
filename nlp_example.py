import nltk
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Download NLTK data (run once)
nltk.download('stopwords')
nltk.download('wordnet')

# Sample reviews dataset
reviews = [
    "I loved this movie, it was fantastic and emotional",
    "The film was boring and too long",
    "Amazing performance and direction!",
    "Worst movie ever, total waste of time",
    "Absolutely wonderful, I cried at the end",
    "Terrible acting and poor story",
    "It was an enjoyable and fun experience",
    "Not worth watching, very bad",
    "Great visuals and heart-touching story",
    "Disappointing and dull movie"
]

# Labels: 1 = Positive, 0 = Negative
labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]

# --- TEXT PREPROCESSING FUNCTION ---
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

cleaned_reviews = [clean_text(r) for r in reviews]

# Vectorizing text
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(cleaned_reviews)
y = labels

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test accuracy
predictions = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, predictions))

# --- CHATBOT LOOP ---
print("\nMovie Review Chatbot is ready! Type 'bye' to exit.\n")

while True:
    user_review = input("You: ")

    if user_review.lower() == "bye":
        print("Chatbot: Goodbye Galaxy! 💙")
        break

    # Preprocess and predict
    cleaned = clean_text(user_review)
    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]

    if prediction == 1:
        print("Chatbot: 😊 That seems like a *Positive* review!")
    else:
        print("Chatbot: 😕 That seems like a *Negative* review!")
