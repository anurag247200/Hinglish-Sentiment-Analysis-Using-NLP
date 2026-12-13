
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

from src.preprocess import preprocess_text

# Load dataset
data = pd.read_csv("data/hinglish_dataset.csv")

# Remove missing values
data = data.dropna(subset=["text", "sentiment"])

# Preprocess text
data["clean_text"] = data["text"].apply(preprocess_text)

X = data["clean_text"]
y = data["sentiment"].str.lower().str.strip()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
print("Training model...")

model.fit(X_train, y_train)

# Evaluate on test data
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Training Completed!")
print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/sentiment_model.pkl")

print("\nModel saved successfully!")
