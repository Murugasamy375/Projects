import os
import pandas as pd
import nltk
import emoji
import pickle
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# Download NLTK resources if not already downloaded
nltk.download("punkt")
nltk.download("stopwords")

# Text preprocessing function
def preprocess(text):
    text = emoji.demojize(text.lower())  # convert emojis to text (😊 → :smile:)
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words("english"))
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(t) for t in tokens if t.isalnum() and t not in stop_words]
    return " ".join(tokens)

# Step 1: Load IMDB Dataset
print("📦 Loading dataset...")
df = pd.read_csv("IMDB Dataset.csv")  # Make sure this file exists in the same folder
df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

# Step 2: Preprocess reviews
print("🧼 Preprocessing text...")
df['clean_review'] = df['review'].apply(preprocess)

# Step 3: Split the data
X = df['clean_review']
y = df['label']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)

# Step 4: TF-IDF Vectorization
print("📊 Vectorizing...")
vectorizer = TfidfVectorizer(max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)

# Step 5: Train Naive Bayes Model
print("🧠 Training model...")
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Step 6: Evaluate model
X_test_tfidf = vectorizer.transform(X_test)
accuracy = model.score(X_test_tfidf, y_test)
print(f"✅ Model Accuracy: {accuracy * 100:.2f}%")

# Step 7: Save the model and vectorizer
os.makedirs("model", exist_ok=True)

with open("model/model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("🎉 model/model.pkl and model/vectorizer.pkl have been saved successfully.")
