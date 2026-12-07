
import re
import joblib
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# 1. DOWNLOAD NLTK RESOURCES
# ==========================================

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

# ==========================================
# 2. LOAD DATASET
# ==========================================

reviews = []
labels = []

with open("amazon_cells_labelled.txt", "r", encoding="utf-8") as file:

    for line_number, line in enumerate(file, start=1):

        line = line.strip()

        if not line:
            continue

        parts = line.rsplit("\t", 1)

        if len(parts) != 2:
            raise ValueError(
                f"Invalid dataset row at line {line_number}"
            )

        review, label = parts

        if label not in {"0", "1"}:
            raise ValueError(
                f"Invalid label at line {line_number}: {label}"
            )

        reviews.append(review)
        labels.append(int(label))

print("\n===== DATASET INFORMATION =====")
print("Total reviews:", len(reviews))
print("Positive reviews:", labels.count(1))
print("Negative reviews:", labels.count(0))

# ==========================================
# 3. TEXT PREPROCESSING
# ==========================================

all_stopwords = set(stopwords.words("english"))

# Preserve important sentiment-related words.
preserved_words = {
    "no", "nor", "not", "never",
    "neither", "nobody", "nothing",
    "nowhere", "cannot",
    "but", "however", "although",
    "though", "yet", "without"
}

stop_words = all_stopwords - preserved_words

lemmatizer = WordNetLemmatizer()


def process_review_v2(review):

    review = review.lower()

    # Expand common contractions before punctuation removal.
    review = re.sub(r"won't", "will not", review)
    review = re.sub(r"can't", "can not", review)
    review = re.sub(r"n't", " not", review)
    review = re.sub(r"'re", " are", review)
    review = re.sub(r"'ve", " have", review)
    review = re.sub(r"'ll", " will", review)
    review = re.sub(r"'m", " am", review)
    review = re.sub(r"'d", " would", review)

    # Remove punctuation and numbers, as in the original approach.
    review = re.sub(r"[^a-z\s]", " ", review)

    tokens = word_tokenize(review)

    tokens = [
        token for token in tokens
        if token not in stop_words
    ]

    tokens = [
        lemmatizer.lemmatize(token, pos="n")
        for token in tokens
    ]

    return " ".join(tokens)


# ==========================================
# 4. PREPROCESS REVIEWS
# ==========================================

print("\n===== PREPROCESSING REVIEWS =====")

processed_reviews = [
    process_review_v2(review)
    for review in reviews
]

print("Preprocessing completed.")

# ==========================================
# 5. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    processed_reviews,
    labels,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

print("\n===== DATA SPLIT =====")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==========================================
# 6. EXPERIMENT 1: UNIGRAM BASELINE
# ==========================================

print("\n===== EXPERIMENT 1: UNIGRAM BASELINE =====")

baseline_vectorizer = TfidfVectorizer(
    ngram_range=(1, 1)
)

X_train_baseline = baseline_vectorizer.fit_transform(X_train)
X_test_baseline = baseline_vectorizer.transform(X_test)

baseline_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

baseline_model.fit(X_train_baseline, y_train)

baseline_predictions = baseline_model.predict(X_test_baseline)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions
)

print("Baseline Accuracy:", baseline_accuracy)

print("\nBaseline Classification Report:")
print(
    classification_report(
        y_test,
        baseline_predictions,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)

print("Baseline Confusion Matrix:")
print(confusion_matrix(y_test, baseline_predictions))

# ==========================================
# 7. EXPERIMENT 2: UNIGRAM + BIGRAM
# ==========================================

print("\n===== EXPERIMENT 2: IMPROVED MODEL =====")

improved_vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=1,
    max_df=0.95,
    sublinear_tf=True
)

X_train_improved = improved_vectorizer.fit_transform(X_train)
X_test_improved = improved_vectorizer.transform(X_test)

improved_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

improved_model.fit(X_train_improved, y_train)

improved_predictions = improved_model.predict(X_test_improved)

improved_accuracy = accuracy_score(
    y_test,
    improved_predictions
)

print("Improved Accuracy:", improved_accuracy)

print("\nImproved Classification Report:")
print(
    classification_report(
        y_test,
        improved_predictions,
        target_names=["Negative", "Positive"],
        zero_division=0
    )
)

print("Improved Confusion Matrix:")
print(confusion_matrix(y_test, improved_predictions))

# ==========================================
# 8. COMPARE MODELS
# ==========================================

print("\n===== MODEL COMPARISON =====")

print(f"Baseline Accuracy : {baseline_accuracy:.4f}")
print(f"Improved Accuracy : {improved_accuracy:.4f}")

print(
    "Accuracy Difference:",
    f"{improved_accuracy - baseline_accuracy:+.4f}"
)

# ==========================================
# 9. SAVE IMPROVED MODEL
# ==========================================

joblib.dump(
    improved_model,
    "model_v2.joblib"
)

joblib.dump(
    improved_vectorizer,
    "vectorizer_v2.joblib"
)

print("\n===== MODEL SAVED =====")
print("model_v2.joblib")
print("vectorizer_v2.joblib")

# ==========================================
# 10. TEST CUSTOM REVIEWS
# ==========================================

test_reviews = [
    "This product is excellent and works perfectly.",
    "This product is not good.",
    "The product looks good but the quality is poor.",
    "I would never recommend this product.",
    "The product is good and I am happy with it.",
    "The product is not bad and works well."
]

print("\n===== CUSTOM REVIEW TESTING =====")

processed_test_reviews = [
    process_review_v2(review)
    for review in test_reviews
]

test_vectors = improved_vectorizer.transform(
    processed_test_reviews
)

test_predictions = improved_model.predict(test_vectors)

for review, processed, prediction in zip(
    test_reviews,
    processed_test_reviews,
    test_predictions
):

    sentiment = (
        "Positive" if prediction == 1 else "Negative"
    )

    print("\nOriginal:", review)
    print("Processed:", processed)
    print("Prediction:", sentiment)

print("\n===== TRAINING COMPLETED =====")
