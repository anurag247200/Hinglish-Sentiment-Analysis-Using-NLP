
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from src.preprocess import preprocess_text

# Load dataset
data = pd.read_csv("data/hinglish_dataset.csv")

data = data.dropna(subset=["text", "sentiment"])

# Preprocess text
data["clean_text"] = data["text"].apply(preprocess_text)

X = data["clean_text"]
y = data["sentiment"].str.lower().str.strip()

# Split dataset (same split as training)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained model
model = joblib.load("models/sentiment_model.pkl")

# Predictions
predictions = model.predict(X_test)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, average="weighted", zero_division=0
)

recall = recall_score(
    y_test, predictions, average="weighted", zero_division=0
)

f1 = f1_score(
    y_test, predictions, average="weighted", zero_division=0
)

print("Model Evaluation Results")
print("------------------------")

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(y_test, predictions, zero_division=0))

# Confusion Matrix
labels = sorted(y.unique())

cm = confusion_matrix(y_test, predictions, labels=labels)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted Sentiment")
plt.ylabel("Actual Sentiment")
plt.title("Hinglish Sentiment Analysis - Confusion Matrix")

plt.tight_layout()

plt.savefig("confusion_matrix.png")

plt.show()
