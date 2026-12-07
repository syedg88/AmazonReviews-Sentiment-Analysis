import joblib

from preprocess import process_review

# Load trained model
model = joblib.load("model.joblib")

# Load TF-IDF vectorizer
vectorizer = joblib.load("vectorizer.joblib")

print("Model loaded successfully!")
print("Vectorizer loaded successfully!")

# Test reviews
reviews = [
    "This product is excellent. I absolutely love it!",
    "This product is terrible. Very poor quality.",
    "Amazing product. Worth every penny.",
    "I am disappointed. It stopped working."
]

# Process reviews
processed_reviews = [
    process_review(review)
    for review in reviews
]

# Convert processed text into TF-IDF features
review_vectors = vectorizer.transform(processed_reviews)

# Predict sentiment
predictions = model.predict(review_vectors)

# Display results
for review, processed, prediction in zip(
    reviews,
    processed_reviews,
    predictions
):

    sentiment = "Positive" if prediction == "1" else "Negative"

    print("\nOriginal Review:", review)
    print("Processed Review:", processed)
    print("Predicted Sentiment:", sentiment)