
from flask import Flask, request, jsonify
import joblib

from preprocess import process_review

# Initialize Flask application
app = Flask(__name__)

# Load trained model
model = joblib.load("model.joblib")

# Load TF-IDF vectorizer
vectorizer = joblib.load("vectorizer.joblib")


# Home route
@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "message": "Amazon Review Sentiment Analysis API",
        "status": "Running"
    })


# Prediction route
@app.route("/predict", methods=["POST"])
def predict():

    # Receive JSON data
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "Send a valid JSON object"}), 400

    review = data.get("review")

    if not isinstance(review, str) or not review.strip():
        return jsonify({"error": "Please provide a valid review"}), 400

    # Preprocess review
    processed_review = process_review(review)

    # Convert text into TF-IDF features
    review_vector = vectorizer.transform([processed_review])

    # Predict sentiment
    prediction = str(model.predict(review_vector)[0])

    sentiment = "Positive" if prediction == "1" else "Negative"

    # Return prediction
    return jsonify({
        "original_review": review,
        "processed_review": processed_review,
        "prediction": prediction,
        "sentiment": sentiment
    })


# Health check route
@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "ok"
    })


# Run Flask application
if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
