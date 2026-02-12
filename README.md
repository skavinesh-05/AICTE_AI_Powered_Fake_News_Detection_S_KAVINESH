📰 Fake News Detection System

An AI-powered Fake News Detection prototype built using Machine Learning and Natural Language Processing (NLP).
This project classifies news articles as Real or Fake and provides a confidence score using TF-IDF and Logistic Regression.

📌 Project Overview

With the rapid growth of digital media, misinformation spreads quickly across online platforms.
This project aims to develop a machine learning model that can automatically detect whether a news article is real or fake based on its textual content.

The system uses classical NLP techniques for feature extraction and a Logistic Regression classifier for binary classification.

🚀 Features

📝 Accepts custom news article input

🔍 Text preprocessing (cleaning, stopword removal, lemmatization)

📊 TF-IDF feature extraction

🤖 Logistic Regression classifier

📈 Confidence score prediction

🌐 Streamlit web interface

🛠️ Tech Stack

Python 3.x

Pandas – Data handling

NumPy – Numerical operations

Scikit-learn – Machine Learning

NLTK – Text preprocessing

Streamlit – Web application

📂 Dataset

Dataset sourced from Kaggle Fake News Dataset:

Fake.csv

True.csv

Each article is labeled:

0 → Fake

1 → Real

🧠 How It Works

Data Preprocessing

Convert text to lowercase

Remove special characters

Remove stopwords

Apply lemmatization

Feature Extraction

Convert cleaned text into numerical vectors using TF-IDF

Model Training

Logistic Regression trained on labeled dataset

Dataset split into training and testing sets (80/20)

Prediction

User inputs a news article

Model predicts:

REAL or FAKE

Confidence percentage

📊 Model Output Example
Prediction: FAKE
Confidence: 87.45%

▶️ How to Run the Project
1️⃣ Clone the repository
git clone https://github.com/your-username/fake-news-detection.git
cd fake-news-detection

2️⃣ Install dependencies
pip install -r requirements.txt


If requirements.txt is not available:

pip install pandas numpy scikit-learn nltk streamlit

3️⃣ Run the application
python -m streamlit run app.py


Open in browser:

http://localhost:8501

📈 Evaluation Metrics

The model performance is evaluated using:

Accuracy

Precision

Recall

F1-Score

Logistic Regression performs effectively for binary text classification tasks.

🔮 Future Improvements

Integrate Deep Learning models (LSTM / BERT)

Deploy on cloud platform (AWS / Azure)

Add browser extension for real-time detection

Multi-language fake news detection

Explainable AI integration

🎯 Conclusion

This project demonstrates the practical application of Machine Learning and NLP techniques in combating misinformation. It highlights how AI can help create a more trustworthy digital information ecosystem.

👨‍💻 Author

Kavinesh S
AI & ML Enthusiast
[Linkedin-id](https://www.linkedin.com/in/kavinesh-s05/)

🔥 If You Want to Impress on GitHub

Add this line at the top:

⭐ If you found this project useful, please consider giving it a star!
