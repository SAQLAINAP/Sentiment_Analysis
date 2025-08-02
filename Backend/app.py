from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import joblib
import os
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
import string
from nltk.corpus import stopwords, wordnet
from nltk.stem import SnowballStemmer
import re
import random
import nltk

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

model_path = 'sentiment_model.joblib'
dataset_path = '../dataset/sentiment_analysis.csv'

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

def load_dataset(path):
    try:
        df = pd.read_csv(path)
        if 'tweet' not in df.columns or 'label' not in df.columns:
            raise ValueError("Dataset must contain 'tweet' and 'label' columns")
        return df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return None

def clean_text(text):
    text = text.lower()
    text = re.sub(r'http\S+', '', text)  # remove URLs
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if w not in stop_words]
    stemmer = SnowballStemmer('english')
    tokens = [stemmer.stem(w) for w in tokens]
    return ' '.join(tokens)

# Augmentation: synonym replacement and random swap

def synonym_replacement(text, n=1):
    words = text.split()
    new_words = words.copy()
    for _ in range(n):
        idx = random.randint(0, len(words)-1)
        synonyms = set()
        for syn in wordnet.synsets(words[idx]):
            for l in syn.lemmas():
                synonym = l.name().replace('_', ' ')
                if synonym != words[idx]:
                    synonyms.add(synonym)
        if synonyms:
            new_words[idx] = random.choice(list(synonyms))
    return ' '.join(new_words)

def random_swap(text, n=1):
    words = text.split()
    for _ in range(n):
        if len(words) < 2:
            break
        idx1, idx2 = random.sample(range(len(words)), 2)
        words[idx1], words[idx2] = words[idx2], words[idx1]
    return ' '.join(words)

def augment_text(text):
    aug_texts = [text]
    aug_texts.append(synonym_replacement(text))
    aug_texts.append(random_swap(text))
    return aug_texts

def train_model(df, n_batches=5, n_epochs=3):
    # Clean and augment text
    df = df.copy()
    df['tweet'] = df['tweet'].astype(str).apply(clean_text)
    # Data augmentation
    aug_tweets = []
    aug_labels = []
    for t, l in zip(df['tweet'], df['label']):
        for aug in augment_text(t):
            aug_tweets.append(aug)
            aug_labels.append(l)
    X = pd.Series(aug_tweets)
    y = pd.Series(aug_labels)
    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    # Split into train/test
    X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42)
    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    # Batch training
    batch_size = int(len(X_train_vec) / n_batches)
    classes = list(set(y_train))
    # SGDClassifier (Logistic Regression)
    sgd = SGDClassifier(loss='log_loss', max_iter=1, warm_start=True)
    nb = MultinomialNB()
    # Initial partial_fit
    sgd.partial_fit(X_train_vec[:batch_size], y_train[:batch_size], classes=classes)
    nb.partial_fit(X_train_vec[:batch_size], y_train[:batch_size], classes=classes)
    for epoch in range(n_epochs):
        for i in range(n_batches):
            start = i * batch_size
            end = (i+1) * batch_size if i < n_batches-1 else len(X_train_vec)
            sgd.partial_fit(X_train_vec[start:end], y_train[start:end])
            nb.partial_fit(X_train_vec[start:end], y_train[start:end])
    # Evaluate
    sgd_pred = sgd.predict(X_test_vec)
    nb_pred = nb.predict(X_test_vec)
    sgd_acc = accuracy_score(y_test, sgd_pred)
    nb_acc = accuracy_score(y_test, nb_pred)
    print(f"SGDClassifier (LogReg) - Accuracy: {sgd_acc:.4f}")
    print(f"MultinomialNB - Accuracy: {nb_acc:.4f}")
    # Save the best
    if sgd_acc >= nb_acc:
        from sklearn.pipeline import Pipeline
        pipeline = Pipeline([
            ('vectorizer', vectorizer),
            ('classifier', sgd)
        ])
        print("Best model: SGDClassifier (Logistic Regression)")
    else:
        from sklearn.pipeline import Pipeline
        pipeline = Pipeline([
            ('vectorizer', vectorizer),
            ('classifier', nb)
        ])
        print("Best model: MultinomialNB")
    pipeline.fit(X_train, y_train)
    joblib.dump(pipeline, model_path)
    return pipeline

def load_model():
    if os.path.exists(model_path):
        return joblib.load(model_path)
    else:
        df = load_dataset(dataset_path)
        if df is None:
            raise RuntimeError("Failed to load dataset. Please check the dataset file and columns.")
        return train_model(df)

# Load model at startup
global model
df = load_dataset(dataset_path)
if df is None:
    raise RuntimeError("Failed to load dataset. Please check the dataset file and columns.")
model = load_model()

@app.route('/')
def home():
    return jsonify({'message': 'Welcome to the Sentiment Analysis API'})

@app.route('/api/data', methods=['GET'])
def get_data():
    if df is not None:
        return jsonify(df.head(10).to_dict(orient='records'))
    else:
        return jsonify({'error': 'Dataset not loaded'}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    try:
        prediction = model.predict([text])[0]
        # Convert prediction to int if possible, else to string
        try:
            prediction_value = int(prediction)
        except:
            prediction_value = str(prediction)
        return jsonify({'prediction': prediction_value})
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/api/train', methods=['POST'])
def retrain():
    global model
    df = load_dataset(dataset_path)
    if df is None:
        return jsonify({'error': 'Dataset not loaded'}), 500
    try:
        model = train_model(df)
        return jsonify({'message': 'Model retrained successfully'})
    except Exception as e:
        return jsonify({'error': f'Training failed: {str(e)}'}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
