# Amazon Review Sentiment Analysis

A machine learning application that predicts whether an Amazon product review expresses positive or negative sentiment.

## Features
- Natural Language Processing using NLTK
- Text cleaning, stopword removal and lemmatization
- TF-IDF feature extraction
- Logistic Regression classification
- Flask REST API
- Streamlit web interface
- Separate frontend and backend deployment on Render

## Technology Stack
- Python 3.13
- Flask
- Streamlit
- Scikit-learn 1.6.1
- NLTK
- NumPy
- SciPy
- Joblib

## Main Project Files
- app.py — Flask API
- streamlit_app.py — Streamlit interface
- preprocess.py — Text preprocessing
- model.joblib — Production classification model
- vectorizer.joblib — TF-IDF vectorizer
- requirements-render.txt — Deployment dependencies
- render_build.sh — NLTK resource installation

## Local Installation

Create a virtual environment:

    python3.13 -m venv .venv
    source .venv/bin/activate

Install dependencies:

    pip install -r requirements-render.txt
    bash render_build.sh

Start Flask:

    python -m flask --app app run --host 127.0.0.1 --port 5000

Start Streamlit in another terminal:

    streamlit run streamlit_app.py

Open http://localhost:8501

## API Endpoints

Health check: GET /health

Prediction: POST /predict

Example JSON request:

    {"review": "This product is excellent. I love it!"}

Prediction labels:
- 1 = Positive
- 0 = Negative

## Render Deployment

Deploy two separate Web Services using the same GitHub repository.

### Flask API

Build command:

    pip install -r requirements-render.txt && bash render_build.sh

Start command:

    gunicorn app:app --bind 0.0.0.0:$PORT

Health check path:

    /health

### Streamlit Interface

Build command:

    pip install -r requirements-render.txt && bash render_build.sh

Start command:

    streamlit run streamlit_app.py --server.address 0.0.0.0 --server.port $PORT

Set this environment variable on the Streamlit service:

    FLASK_API_URL=https://YOUR-FLASK-SERVICE.onrender.com

Replace the example URL with your actual Flask service URL.

## Model Compatibility

The original production model and vectorizer were created using scikit-learn 1.6.1. The deployment requirements pin this version for compatibility.

## Dataset

The original dataset is excluded from this repository pending review of its licensing and redistribution terms.

## Disclaimer

This project is intended for educational and demonstration purposes. Predictions are model-based estimates and are not definitive assessments of customer opinions.
