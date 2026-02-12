import streamlit as st
import pandas as pd
import re
import nltk

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Download NLTK data (only first time)
nltk.download('stopwords')
nltk.download('wordnet')

# ----------------------------
# Load Dataset and Train Model
# ----------------------------
@st.cache_resource
def load_model():

    # If you have Fake.csv and True.csv
    fake = pd.read_csv("Fake.csv")
    real = pd.read_csv("True.csv")

    fake['label'] = 0
    real['label'] = 1

    df = pd.concat([fake, real], axis=0)
    df = df[['text', 'label']]
    df.dropna(inplace=True)

    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    def preprocess_text(text):
        text = text.lower()
        text = re.sub(r'[^a-z\s]', '', text)
        words = text.split()
        words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
        return " ".join(words)

    df['clean_text'] = df['text'].apply(preprocess_text)

    X = df['clean_text']
    y = df['label']

    tfidf = TfidfVectorizer(max_features=5000)
    X_tfidf = tfidf.fit_transform(X)

    model = LogisticRegression()
    model.fit(X_tfidf, y)

    return model, tfidf, preprocess_text


model, tfidf, preprocess_text = load_model()

# ----------------------------
# Streamlit UI
# ----------------------------
st.title("📰 Fake News Detection Prototype")

news_text = st.text_area("Enter news article text:")

if st.button("Predict"):

    if news_text.strip() == "":
        st.warning("Please enter some text.")
    else:
        cleaned = preprocess_text(news_text)
        vector = tfidf.transform([cleaned])

        prediction = model.predict(vector)[0]
        probability = model.predict_proba(vector)[0]

        label = "REAL" if prediction == 1 else "FAKE"
        confidence = max(probability) * 100

        st.success(f"Prediction: {label}")
        st.write(f"Confidence: {confidence:.2f}%")
