
import argparse
import joblib

from src.preprocess import preprocess_text

# Load trained model
model = joblib.load("models/sentiment_model.pkl")

def predict_sentiment(text):

    # Preprocess input
    cleaned_text = preprocess_text(text)

    # Predict sentiment
    prediction = model.predict([cleaned_text])[0]

    # Get prediction probabilities
    probabilities = model.predict_proba([cleaned_text])[0]

    confidence = max(probabilities)

    return prediction, confidence


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Hinglish Sentiment Analysis"
    )

    parser.add_argument(
        "--text",
        required=True,
        help="Enter a Hinglish sentence"
    )

    args = parser.parse_args()

    sentiment, confidence = predict_sentiment(args.text)

    print("\nInput Text:", args.text)

    print("Predicted Sentiment:", sentiment.capitalize())

    print("Model Confidence:", round(confidence * 100, 2), "%")
