
import re
import nltk
import numpy as np

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix


# ==========================================
# 1. DOWNLOAD NLTK RESOURCES
# ==========================================

for resource in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(resource, quiet=True)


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
            raise ValueError(f"Invalid row: {line_number}")

        review, label = parts

        if label not in {"0", "1"}:
            raise ValueError(f"Invalid label: {line_number}")

        reviews.append(review)
        labels.append(int(label))


# ==========================================
# 3. FULL V2 PREPROCESSING
# ==========================================

all_stopwords = set(stopwords.words("english"))

preserved_words = {
    "no", "nor", "not", "never",
    "neither", "nobody", "nothing",
    "nowhere", "cannot",
    "but", "however", "although",
    "though", "yet", "without"
}

stop_words = all_stopwords - preserved_words

lemmatizer = WordNetLemmatizer()


def process_review(review):

    review = review.lower()

    # Expand common contractions.
    review = re.sub(r"won't", "will not", review)
    review = re.sub(r"can't", "can not", review)
    review = re.sub(r"n't", " not", review)
    review = re.sub(r"'re", " are", review)
    review = re.sub(r"'ve", " have", review)
    review = re.sub(r"'ll", " will", review)
    review = re.sub(r"'m", " am", review)
    review = re.sub(r"'d", " would", review)

    # Remove punctuation and numbers.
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

processed_reviews = [
    process_review(review)
    for review in reviews
]


# ==========================================
# 5. TRAIN-TEST SPLIT
# ==========================================

indices = list(range(len(reviews)))

train_indices, test_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

X_train = [processed_reviews[i] for i in train_indices]
X_test = [processed_reviews[i] for i in test_indices]

y_train = [labels[i] for i in train_indices]
y_test = [labels[i] for i in test_indices]

raw_test_reviews = [reviews[i] for i in test_indices]


# ==========================================
# 6. TF-IDF VECTORIZATION
# ==========================================

vectorizer = TfidfVectorizer(
    ngram_range=(1, 1)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# ==========================================
# 7. TRAIN LOGISTIC REGRESSION
# ==========================================

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)


# ==========================================
# 8. PREDICTIONS
# ==========================================

predictions = model.predict(X_test_tfidf)
probabilities = model.predict_proba(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)

print("\n===== MODEL PERFORMANCE =====")
print(f"Accuracy: {accuracy:.4f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))


# ==========================================
# 9. IDENTIFY MISCLASSIFIED REVIEWS
# ==========================================

errors = []

for i in range(len(y_test)):

    actual = y_test[i]
    predicted = int(predictions[i])

    if actual != predicted:

        confidence = float(
            probabilities[i][predicted]
        )

        errors.append({
            "review": raw_test_reviews[i],
            "processed": X_test[i],
            "actual": actual,
            "predicted": predicted,
            "confidence": confidence
        })


# ==========================================
# 10. DISPLAY ERROR ANALYSIS
# ==========================================

print("\n===== ERROR ANALYSIS =====")
print("Total test reviews:", len(y_test))
print("Misclassified reviews:", len(errors))
print("Correctly classified reviews:", len(y_test) - len(errors))


errors.sort(
    key=lambda item: item["confidence"],
    reverse=True
)

for number, error in enumerate(errors, start=1):

    actual_label = (
        "Positive" if error["actual"] == 1 else "Negative"
    )

    predicted_label = (
        "Positive" if error["predicted"] == 1 else "Negative"
    )

    print(f"\n----- ERROR {number} -----")

    print("Original Review:")
    print(error["review"])

    print("\nProcessed Review:")
    print(error["processed"])

    print("\nActual Sentiment:", actual_label)
    print("Predicted Sentiment:", predicted_label)

    print(
        "Predicted-class confidence:",
        f"{error['confidence']:.4f}"
    )


# ==========================================
# 11. CONFIDENCE ANALYSIS
# ==========================================

if errors:

    average_error_confidence = np.mean([
        error["confidence"]
        for error in errors
    ])

    print("\n===== CONFIDENCE ANALYSIS =====")
    print(
        "Average confidence on misclassified reviews:",
        f"{average_error_confidence:.4f}"
    )

print("\n===== ERROR ANALYSIS COMPLETED =====")
