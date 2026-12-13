
# Hinglish Sentiment Analysis Using NLP

## Overview
Hinglish Sentiment Analysis is an NLP-based machine learning project designed to classify sentiments in Hinglish (Hindi-English) and code-mixed text.

The system identifies three types of sentiment:
- Positive
- Negative
- Neutral

## Features
- Hinglish text preprocessing and cleaning
- Text normalization and tokenization
- TF-IDF feature extraction
- Sentiment classification using Logistic Regression
- Model evaluation using Accuracy, Precision, Recall and F1-score
- Prediction on custom Hinglish sentences

## Technologies Used
- Python
- Pandas
- NLTK
- Scikit-learn
- Hugging Face Transformers
- Matplotlib

## Project Structure

```text
Hinglish-Sentiment-Analysis/
│
├── data/
│   └── hinglish_dataset.csv
│
├── models/
│
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/Hinglish-Sentiment-Analysis.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Model Training

```bash
python -m src.train
```

## Model Evaluation

```bash
python -m src.evaluate
```

## Sentiment Prediction

```bash
python -m src.predict --text "Yeh movie bahut acchi thi"
```

## Methodology

1. Data Collection
2. Text Preprocessing
3. Tokenization
4. TF-IDF Feature Extraction
5. Sentiment Classification
6. Model Evaluation

## Future Improvements
- Integration of multilingual transformer models
- Larger Hinglish datasets
- Improved handling of slang and spelling variations
- Web-based sentiment analysis interface

## Author
Anurag Kumar Singh
